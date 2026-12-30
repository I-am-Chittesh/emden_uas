'''
optical camera vision and hud
'''

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mujoco

import worldconfig as cfg
from percept.radars import TrackEstimate
from control.controller import TurretState
from control.ballistics import BallisticSolution, FireControlState


@dataclass
class OpticalResult:
    cam_name: str
    locked: bool
    gate_visible: bool
    gate_uv: Optional[Tuple[int, int]]
    det_uv: Optional[Tuple[int, int]]
    bbox: Optional[Tuple[int, int, int, int]]
    err_px: Tuple[float, float]
    d_yaw_rad: float
    d_pitch_rad: float
    cue_d_yaw_rad: float
    cue_d_pitch_rad: float
    area_px: float


def _draw_brackets(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int], t: int = 2) -> None:
    """MIL-SPEC corner-bracket target designation box."""
    L = max(6, min(14, (x1 - x0) // 3, (y1 - y0) // 3))
    cv2.line(img, (x0, y0), (x0 + L, y0), col, t)
    cv2.line(img, (x0, y0), (x0, y0 + L), col, t)
    cv2.line(img, (x1, y0), (x1 - L, y0), col, t)
    cv2.line(img, (x1, y0), (x1, y0 + L), col, t)
    cv2.line(img, (x0, y1), (x0 + L, y1), col, t)
    cv2.line(img, (x0, y1), (x0, y1 - L), col, t)
    cv2.line(img, (x1, y1), (x1 - L, y1), col, t)
    cv2.line(img, (x1, y1), (x1, y1 - L), col, t)


class OpticalTracker:
    """Stage 2 narrow-FOV optical tracker + MIL-SPEC Fire-Control Console HUD."""

    def __init__(self, model: mujoco.MjModel, width: int = cfg.RENDER_W, height: int = cfg.RENDER_H):
        self.model = model
        self.w = width
        self.h = height
        self.cx = width * 0.5
        self.cy = height * 0.5

        self.cam_ids = {
            cfg.CAM_WING1: model.camera(cfg.CAM_WING1).id,
            cfg.CAM_WING2: model.camera(cfg.CAM_WING2).id,
        }
        self.focal_px = {
            name: (height * 0.5) / math.tan(math.radians(float(model.cam_fovy[cid]) * 0.5))
            for name, cid in self.cam_ids.items()
        }

    def project_point(
        self,
        data: mujoco.MjData,
        cam_name: str,
        world_pos: np.ndarray,
    ) -> Optional[Tuple[float, float, float]]:
        cid = self.cam_ids[cam_name]
        cam_pos = data.cam_xpos[cid]
        cam_R = data.cam_xmat[cid].reshape(3, 3)

        p_cam = cam_R.T @ (world_pos - cam_pos)
        depth = -float(p_cam[2])
        if depth <= 0.35:
            return None

        f = self.focal_px[cam_name]
        u = self.cx + f * (float(p_cam[0]) / depth)
        v = self.cy - f * (float(p_cam[1]) / depth)
        return u, v, depth

    def track_camera(
        self,
        data: mujoco.MjData,
        cam_name: str,
        frame_bgr: np.ndarray,
        radar_track: Optional[TrackEstimate],
    ) -> OpticalResult:
        if radar_track is None:
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        proj = self.project_point(data, cam_name, radar_track.pos)
        if proj is None:
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        u_gate, v_gate, _ = proj
        if not (-16.0 <= u_gate <= self.w + 16.0 and -16.0 <= v_gate <= self.h + 16.0):
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        gu = int(np.clip(round(u_gate), 0, self.w - 1))
        gv = int(np.clip(round(v_gate), 0, self.h - 1))

        gate_r = 62
        x0 = max(0, gu - gate_r)
        y0 = max(0, gv - gate_r)
        x1 = min(self.w, gu + gate_r)
        y1 = min(self.h, gv + gate_r)

        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return OpticalResult(
                cam_name, False, True, (gu, gv), None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bg = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(gray, bg)
        _, mask = cv2.threshold(diff, 11, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = -1e9
        roi_w = x1 - x0

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 4.0 or area > 8000.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw > int(0.8 * roi_w) and bh < 14:
                continue

            cx_det = x0 + bx + bw * 0.5
            cy_det = y0 + by + bh * 0.5
            dist_gate = math.hypot(cx_det - u_gate, cy_det - v_gate)
            if dist_gate > gate_r * 0.95:
                continue

            peak_contrast = float(diff[by : by + bh, bx : bx + bw].mean())
            score = peak_contrast * 2.2 + math.sqrt(area) * 1.4 - 1.1 * dist_gate
            if score > best_score:
                best_score = score
                best = (cx_det, cy_det, (x0 + bx, y0 + by, bw, bh), area)

        if best is None:
            return OpticalResult(
                cam_name, False, True, (gu, gv), None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        cx_det, cy_det, bbox, area = best
        err_u = cx_det - self.cx
        err_v = cy_det - self.cy
        f = self.focal_px[cam_name]

        d_yaw = -math.atan2(err_u, f)
        d_pitch = -math.atan2(err_v, f)
        cue_d_yaw = -math.atan2(cx_det - u_gate, f)
        cue_d_pitch = -math.atan2(cy_det - v_gate, f)
        locked = math.hypot(err_u, err_v) <= cfg.OPTICAL_LOCK_PX_THRESH

        return OpticalResult(
            cam_name=cam_name,
            locked=locked,
            gate_visible=True,
            gate_uv=(gu, gv),
            det_uv=(int(round(cx_det)), int(round(cy_det))),
            bbox=bbox,
            err_px=(err_u, err_v),
            d_yaw_rad=d_yaw,
            d_pitch_rad=d_pitch,
            cue_d_yaw_rad=cue_d_yaw,
            cue_d_pitch_rad=cue_d_pitch,
            area_px=area,
        )

    def _draw_6x6_matrix(
        self,
        img: np.ndarray,
        tubes: np.ndarray,
        last_fired: Tuple[int, float],
        sim_time: float,
        reload_prog: Optional[float],
    ) -> None:
        """Draws a crisp 6x6 (36-tube) live salvo matrix in the bottom-right corner."""
        cell = 7
        pad = 2
        grid_w = cfg.POD_COLS * cell + (cfg.POD_COLS - 1) * pad
        grid_h = cfg.POD_ROWS * cell + (cfg.POD_ROWS - 1) * pad
        ox = self.w - grid_w - 10
        oy = self.h - grid_h - 36

        bg = img.copy()
        cv2.rectangle(bg, (ox - 5, oy - 16), (ox + grid_w + 5, oy + grid_h + 5), (12, 16, 18), -1)
        cv2.addWeighted(bg, 0.72, img, 0.28, 0, img)
        cv2.rectangle(img, (ox - 5, oy - 16), (ox + grid_w + 5, oy + grid_h + 5), (55, 85, 75), 1)
        cv2.putText(img, "6x6 POD", (ox - 2, oy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 210, 185), 1)

        last_idx, last_t = last_fired
        filled_during_reload = int((reload_prog or 0.0) * cfg.POD_MAG_CAPACITY)

        for r in range(cfg.POD_ROWS):
            for c in range(cfg.POD_COLS):
                idx = r * cfg.POD_COLS + c
                x = ox + c * (cell + pad)
                y = oy + r * (cell + pad)
                if reload_prog is not None:
                    col = (0, 195, 255) if idx < filled_during_reload else (38, 44, 48)
                elif idx == last_idx and (sim_time - last_t) < 0.14:
                    col = (40, 80, 255)  # hot muzzle flash highlight
                elif tubes[r, c]:
                    col = (60, 235, 110)
                else:
                    col = (38, 44, 48)
                cv2.rectangle(img, (x, y), (x + cell, y + cell), col, -1)

    def draw_pod_hud(
        self,
        frame_bgr: np.ndarray,
        pod_num: int,
        is_primary: bool,
        opt: OpticalResult,
        track: Optional[TrackEstimate],
        turret: TurretState,
        fsm_state: Optional[FireControlState] = None,
        solution: Optional[BallisticSolution] = None,
        ammo: Optional[int] = None,
        tubes: Optional[np.ndarray] = None,
        last_fired: Tuple[int, float] = (-1, -1e9),
        reload_prog: Optional[float] = None,
        sim_time: float = 0.0,
        splash_text: Optional[str] = None,
        data: Optional[mujoco.MjData] = None,
    ) -> np.ndarray:
        img = frame_bgr.copy()
        cx, cy = int(self.cx), int(self.cy)
        cam_name = cfg.CAM_WING1 if pod_num == 1 else cfg.CAM_WING2

        # MIL-SPEC stadiametric crosshair
        if reload_prog is not None:
            ret_col = (0, 190, 255)
        elif is_primary and fsm_state == FireControlState.FIRING:
            ret_col = (50, 70, 255)
        elif is_primary and (fsm_state == FireControlState.LEAD_CONVERGED or opt.locked):
            ret_col = (60, 255, 120)
        else:
            ret_col = (165, 200, 195)

        cv2.line(img, (cx - 28, cy), (cx - 7, cy), ret_col, 1)
        cv2.line(img, (cx + 7, cy), (cx + 28, cy), ret_col, 1)
        cv2.line(img, (cx, cy - 24), (cx, cy - 7), ret_col, 1)
        cv2.line(img, (cx, cy + 7), (cx, cy + 24), ret_col, 1)
        for tick in (-18, 18):
            cv2.line(img, (cx + tick, cy - 3), (cx + tick, cy + 3), ret_col, 1)
            cv2.line(img, (cx - 3, cy + tick), (cx + 3, cy + tick), ret_col, 1)
        cv2.circle(img, (cx, cy), 1, ret_col, -1)

        # Subtle radar cue gate corners
        if opt.gate_visible and opt.gate_uv is not None:
            gu, gv = opt.gate_uv
            _draw_brackets(img, gu - 18, gv - 18, gu + 18, gv + 18, (0, 200, 240), 1)

        # Optical lock corner brackets
        if opt.bbox is not None and opt.det_uv is not None:
            bx, by, bw, bh = opt.bbox
            bcol = (60, 255, 110) if is_primary else (0, 200, 240)
            _draw_brackets(img, bx - 6, by - 6, bx + bw + 6, by + bh + 6, bcol, 2)
            if track is not None:
                cv2.putText(img, f"T{track.track_id}", (bx - 4, max(44, by - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, bcol, 1)

        # Ballistic Lead Pipper (cyan diamond + dashed lead vector)
        if is_primary and solution is not None and solution.valid and data is not None:
            aim_proj = self.project_point(data, cam_name, solution.aim_pos)
            if aim_proj is not None:
                au, av = int(round(aim_proj[0])), int(round(aim_proj[1]))
                if 0 <= au < self.w and 0 <= av < self.h:
                    if opt.det_uv is not None:
                        cv2.line(img, opt.det_uv, (au, av), (255, 225, 40), 1)
                    pts = np.array([[au, av - 8], [au + 8, av], [au, av + 8], [au - 8, av]], dtype=np.int32)
                    cv2.polylines(img, [pts], True, (255, 235, 60), 2)
                    cv2.putText(img, "LEAD", (au + 10, av + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 235, 60), 1)

        # 6x6 salvo matrix overlay
        if tubes is not None:
            self._draw_6x6_matrix(img, tubes, last_fired, sim_time, reload_prog)

        # Reload progress bar right in the pod viewport
        if reload_prog is not None:
            bw_bar = 180
            bx0 = cx - bw_bar // 2
            by0 = cy + 36
            cv2.rectangle(img, (bx0 - 2, by0 - 2), (bx0 + bw_bar + 2, by0 + 18), (18, 22, 26), -1)
            cv2.rectangle(img, (bx0, by0), (bx0 + int(bw_bar * reload_prog), by0 + 16), (0, 195, 255), -1)
            cv2.rectangle(img, (bx0 - 2, by0 - 2), (bx0 + bw_bar + 2, by0 + 18), (0, 220, 255), 1)
            cv2.putText(
                img,
                f"RELOADING {int(reload_prog * 100):3d}%",
                (bx0 + 30, by0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
            )

        # Status badge
        if reload_prog is not None:
            mode_txt, mode_col = "RELOADING", (0, 200, 255)
        elif not is_primary:
            mode_txt, mode_col = "STANDBY", (165, 175, 180)
        elif fsm_state is not None:
            mode_txt = fsm_state.value
            color_map = {
                FireControlState.SEARCH: (0, 200, 255),
                FireControlState.RADAR_TRACK: (0, 165, 255),
                FireControlState.OPTICAL_LOCK: (0, 235, 255),
                FireControlState.LEAD_CONVERGED: (60, 255, 110),
                FireControlState.FIRING: (50, 75, 255),
                FireControlState.RELOADING: (0, 200, 255),
                FireControlState.OUT_OF_ENVELOPE: (0, 120, 255),
                FireControlState.WINCHESTER: (80, 90, 255),
            }
            mode_col = color_map.get(fsm_state, (220, 220, 220))
        else:
            mode_txt, mode_col = "TRACK", (0, 255, 100)

        # Top & bottom translucent console strips
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, 30), (10, 14, 18), -1)
        cv2.rectangle(overlay, (0, self.h - 28), (self.w, self.h), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        ammo_str = f" {ammo:02d}/{cfg.POD_MAG_CAPACITY}" if ammo is not None else ""
        pod_label = f"W{pod_num} {'PRI' if is_primary else 'SEC'} |{ammo_str}"
        cv2.putText(img, pod_label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 238, 235), 1)
        cv2.putText(img, mode_txt, (self.w - 132, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, mode_col, 2)

        pitch_deg = math.degrees(turret.p1_rad if pod_num == 1 else turret.p2_rad)
        elev_deg = pitch_deg + math.degrees(
            cfg.WING1_ZERO_ELEV_RAD if pod_num == 1 else cfg.WING2_ZERO_ELEV_RAD
        )
        if track is not None and is_primary and solution is not None and solution.valid:
            footer = (
                f"T{track.track_id} R:{track.range_m:4.1f}m TOF:{solution.tof_s:.2f}s "
                f"LD:{solution.lead_angle_deg:4.1f}d ERR:{turret.boresight_err_deg:3.1f}d"
            )
        else:
            footer = f"AZ:{math.degrees(turret.yaw_rad):+6.1f}d  EL:{elev_deg:+5.1f}d"

        cv2.putText(img, footer, (8, self.h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 230, 210), 1)

        if is_primary and splash_text:
            cv2.rectangle(img, (cx - 115, 38), (cx + 115, 66), (18, 125, 35), -1)
            cv2.rectangle(img, (cx - 115, 38), (cx + 115, 66), (100, 255, 130), 1)
            cv2.putText(img, splash_text, (cx - 104, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        return img

    def draw_radar_ppi(
        self,
        tracks: List[TrackEstimate],
        primary_id: Optional[int],
        turret: TurretState,
        size: int = 315,
        sim_time: float = 0.0,
        wave_num: Optional[int] = None,
        kills: Optional[int] = None,
        breaches: Optional[int] = None,
        shots_fired: Optional[int] = None,
        weapons_free: Optional[bool] = None,
        projectile_positions: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        panel = np.full((size, size, 3), (10, 16, 14), dtype=np.uint8)
        c = size // 2
        max_r_px = (size // 2) - 22
        scale = max_r_px / cfg.ARENA_RADIUS_M

        for ring_m in (5, 10, 15, 20):
            r_px = int(ring_m * scale)
            cv2.circle(panel, (c, c), r_px, (28, 62, 46), 1)
            if ring_m in (10, 20):
                cv2.putText(panel, f"{ring_m}m", (c + 3, c - r_px + 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (65, 135, 95), 1)

        perim_px = max(4, int(cfg.DEFENSE_PERIMETER_M * scale))
        cv2.circle(panel, (c, c), perim_px, (45, 55, 185), 1)

        cv2.line(panel, (c, 16), (c, size - 16), (22, 46, 36), 1)
        cv2.line(panel, (16, c), (size - 16, c), (22, 46, 36), 1)

        # Rotating 360 deg search radar sweep arm
        sweep_ang = (sim_time * 3.8) % (2.0 * math.pi)
        sx = int(c + max_r_px * math.cos(sweep_ang))
        sy = int(c - max_r_px * math.sin(sweep_ang))
        cv2.line(panel, (c, c), (sx, sy), (45, 195, 100), 1)

        # Active pod boresight & FOV cone
        active_az = turret.yaw_rad if turret.active_pod == 1 else (turret.yaw_rad + math.pi)
        half_fov = math.radians(cfg.OPTICAL_FOV_DEG * 0.5)
        for ang, col, thick in (
            (active_az, (60, 255, 130), 2),
            (active_az - half_fov, (25, 120, 65), 1),
            (active_az + half_fov, (25, 120, 65), 1),
        ):
            ex = int(c + max_r_px * math.cos(ang))
            ey = int(c - max_r_px * math.sin(ang))
            cv2.line(panel, (c, c), (ex, ey), col, thick)

        if projectile_positions:
            for p in projectile_positions:
                px = int(c + float(p[0]) * scale)
                py = int(c - float(p[1]) * scale)
                if 0 <= px < size and 0 <= py < size:
                    cv2.circle(panel, (px, py), 2, (40, 220, 255), -1)

        for tr in tracks:
            px = int(c + float(tr.pos[0]) * scale)
            py = int(c - float(tr.pos[1]) * scale)
            is_pri = (tr.track_id == primary_id)
            col = (50, 255, 90) if is_pri else (0, 200, 255)
            cv2.circle(panel, (px, py), 5 if is_pri else 4, col, -1)

            vx_end = int(px + float(tr.vel[0]) * 0.9 * scale)
            vy_end = int(py - float(tr.vel[1]) * 0.9 * scale)
            cv2.line(panel, (px, py), (vx_end, vy_end), col, 1)
            cv2.putText(panel, f"T{tr.track_id}", (px + 6, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)

        cv2.circle(panel, (c, c), 4, (240, 245, 245), -1)

        if wave_num is not None:
            w_txt = "WPN:FREE" if weapons_free else "WPN:HOLD"
            w_col = (70, 255, 115) if weapons_free else (70, 185, 255)
            cv2.putText(panel, f"WAVE {wave_num}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 235, 170), 1)
            cv2.putText(panel, w_txt, (size - 90, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, w_col, 1)
            cv2.putText(
                panel,
                f"KILLS:{kills or 0}  RDS:{shots_fired or 0}  BRCH:{breaches or 0}",
                (8, size - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (170, 225, 195),
                1,
            )
        return panel