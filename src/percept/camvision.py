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


@dataclass
class OpticalResult:
    cam_name: str
    locked: bool
    gate_visible: bool
    gate_uv: Optional[Tuple[int, int]]
    det_uv: Optional[Tuple[int, int]]
    bbox: Optional[Tuple[int, int, int, int]]  # x, y, w, h
    err_px: Tuple[float, float]                # (du, dv) from crosshair center
    d_yaw_rad: float
    d_pitch_rad: float
    area_px: float


class OpticalTracker:
    """Stage 2 narrow-FOV optical tracker + tactical HUD and 2D radar PPI scope."""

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
        """Project a 3D world point (e.g. radar Kalman cue) into camera pixel coordinates."""
        cid = self.cam_ids[cam_name]
        cam_pos = data.cam_xpos[cid]
        cam_R = data.cam_xmat[cid].reshape(3, 3)

        p_cam = cam_R.T @ (world_pos - cam_pos)
        depth = -float(p_cam[2])  # MuJoCo cameras look along local -Z
        if depth <= 0.35:
            return None

        f = self.focal_px[cam_name]
        u = self.cx + f * (float(p_cam[0]) / depth)
        v = self.cy - f * (float(p_cam[1]) / depth)  # +Y_cam is image UP
        return u, v, depth

    def track_camera(
        self,
        data: mujoco.MjData,
        cam_name: str,
        frame_bgr: np.ndarray,
        radar_track: Optional[TrackEstimate],
    ) -> OpticalResult:
        """Detect target pixels inside the radar-cued optical gate and compute boresight error."""
        if radar_track is None:
            return OpticalResult(cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0)

        proj = self.project_point(data, cam_name, radar_track.pos)
        if proj is None:
            return OpticalResult(cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0)

        u_gate, v_gate, _ = proj
        if not (-20.0 <= u_gate <= self.w + 20.0 and -20.0 <= v_gate <= self.h + 20.0):
            return OpticalResult(cam_name, False, False, None, None, None, (0.0, 0.0), 0.0, 0.0, 0.0)

        gu = int(np.clip(round(u_gate), 0, self.w - 1))
        gv = int(np.clip(round(v_gate), 0, self.h - 1))

        # Open a radar-cued tracking gate around the Kalman prediction
        gate_r = 68
        x0 = max(0, gu - gate_r)
        y0 = max(0, gv - gate_r)
        x1 = min(self.w, gu + gate_r)
        y1 = min(self.h, gv + gate_r)

        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return OpticalResult(cam_name, False, True, (gu, gv), None, None, (0.0, 0.0), 0.0, 0.0, 0.0)

        # Local high-pass contrast isolates the drone cleanly against sky or horizon
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bg = cv2.GaussianBlur(gray, (25, 25), 0)
        diff = cv2.absdiff(gray, bg)
        _, mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = -1e9
        roi_w = x1 - x0

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 10.0 or area > 7500.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Reject full-width horizon edges
            if bw > int(0.8 * roi_w) and bh < 14:
                continue

            cx_det = x0 + bx + bw * 0.5
            cy_det = y0 + by + bh * 0.5
            dist_gate = math.hypot(cx_det - u_gate, cy_det - v_gate)
            if dist_gate > gate_r * 0.95:
                continue

            # Prefer high-contrast compact blobs close to the radar cue
            peak_contrast = float(diff[by : by + bh, bx : bx + bw].mean())
            score = peak_contrast * 2.0 + math.sqrt(area) - 1.2 * dist_gate
            if score > best_score:
                best_score = score
                best = (cx_det, cy_det, (x0 + bx, y0 + by, bw, bh), area)

        if best is None:
            return OpticalResult(cam_name, False, True, (gu, gv), None, None, (0.0, 0.0), 0.0, 0.0, 0.0)

        cx_det, cy_det, bbox, area = best
        err_u = cx_det - self.cx
        err_v = cy_det - self.cy
        f = self.focal_px[cam_name]

        # Right of center (err_u > 0) -> negative yaw; above center (err_v < 0) -> positive pitch
        d_yaw = -math.atan2(err_u, f)
        d_pitch = -math.atan2(err_v, f)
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
            area_px=area,
        )

    def draw_pod_hud(
        self,
        frame_bgr: np.ndarray,
        pod_num: int,
        is_primary: bool,
        opt: OpticalResult,
        track: Optional[TrackEstimate],
        turret: TurretState,
    ) -> np.ndarray:
        img = frame_bgr.copy()
        cx, cy = int(self.cx), int(self.cy)

        # Center boresight reticle
        ret_color = (0, 255, 100) if (is_primary and opt.locked) else (180, 210, 220)
        cv2.line(img, (cx - 18, cy), (cx - 6, cy), ret_color, 1)
        cv2.line(img, (cx + 6, cy), (cx + 18, cy), ret_color, 1)
        cv2.line(img, (cx, cy - 18), (cx, cy - 6), ret_color, 1)
        cv2.line(img, (cx, cy + 6), (cx, cy + 18), ret_color, 1)
        cv2.circle(img, (cx, cy), int(cfg.OPTICAL_LOCK_PX_THRESH), (70, 90, 90), 1)

        # Radar cue gate marker (yellow)
        if opt.gate_visible and opt.gate_uv is not None:
            gu, gv = opt.gate_uv
            cv2.rectangle(img, (gu - 22, gv - 22), (gu + 22, gv + 22), (0, 220, 255), 1)

        # Optical detection bounding box
        if opt.bbox is not None and opt.det_uv is not None:
            bx, by, bw, bh = opt.bbox
            box_color = (0, 255, 0) if opt.locked else (0, 200, 255)
            pad = 4
            cv2.rectangle(img, (bx - pad, by - pad), (bx + bw + pad, by + bh + pad), box_color, 2)
            cv2.line(img, (cx, cy), opt.det_uv, box_color, 1)

        # Mode status banner
        if not is_primary:
            mode_txt, mode_col = "STANDBY", (180, 180, 180)
        elif track is None:
            mode_txt, mode_col = "SEARCH", (0, 200, 255)
        elif opt.locked:
            mode_txt, mode_col = "OPTICAL LOCK", (0, 255, 0)
        elif opt.det_uv is not None:
            mode_txt, mode_col = "OPTICAL ACQ", (0, 230, 255)
        else:
            mode_txt, mode_col = "RADAR TRACK", (0, 165, 255)

        # Top translucent bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, 34), (15, 18, 22), -1)
        cv2.rectangle(overlay, (0, self.h - 32), (self.w, self.h), (15, 18, 22), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

        pod_label = f"WING {pod_num} {'[PRI]' if is_primary else '[SEC]'}"
        cv2.putText(img, pod_label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 2)
        cv2.putText(img, mode_txt, (self.w - 155, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, mode_col, 2)

        pitch_deg = math.degrees(turret.p1_rad if pod_num == 1 else turret.p2_rad)
        elev_deg = pitch_deg + math.degrees(
            cfg.WING1_ZERO_ELEV_RAD if pod_num == 1 else cfg.WING2_ZERO_ELEV_RAD
        )
        if track is not None and is_primary:
            spd = float(np.linalg.norm(track.vel))
            err_mag = math.hypot(opt.err_px[0], opt.err_px[1]) if opt.det_uv else -1.0
            err_str = f"ERR:{err_mag:.0f}px" if err_mag >= 0 else "ERR:--"
            footer = f"T{track.track_id} R:{track.range_m:.1f}m V:{spd:.1f}m/s EL:{elev_deg:+.1f} {err_str}"
        else:
            footer = f"YAW:{math.degrees(turret.yaw_rad):+.1f} EL:{elev_deg:+.1f}"

        cv2.putText(img, footer, (10, self.h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 235, 215), 1)
        return img

    def draw_radar_ppi(
        self,
        tracks: List[TrackEstimate],
        primary_id: Optional[int],
        turret: TurretState,
        size: int = 360,
    ) -> np.ndarray:
        """Top-down 2D PPI radar display showing turret heading, active FOV, and Kalman tracks."""
        panel = np.full((size, size, 3), (14, 20, 18), dtype=np.uint8)
        c = size // 2
        max_r_px = (size // 2) - 24
        scale = max_r_px / cfg.ARENA_RADIUS_M

        # Range rings (10m, 20m, 30m)
        for ring_m in (10, 20, 30):
            r_px = int(ring_m * scale)
            cv2.circle(panel, (c, c), r_px, (35, 70, 50), 1)
            cv2.putText(panel, f"{ring_m}m", (c + 3, c - r_px + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 130, 90), 1)

        cv2.line(panel, (c, 16), (c, size - 16), (25, 50, 38), 1)
        cv2.line(panel, (16, c), (size - 16, c), (25, 50, 38), 1)

        # Active pod boresight & narrow-FOV cone
        active_az = turret.yaw_rad if turret.active_pod == 1 else (turret.yaw_rad + math.pi)
        half_fov = math.radians(cfg.OPTICAL_FOV_DEG * 0.5)
        for ang, col, thick in (
            (active_az, (0, 255, 120), 2),
            (active_az - half_fov, (0, 140, 70), 1),
            (active_az + half_fov, (0, 140, 70), 1),
        ):
            ex = int(c + max_r_px * math.cos(ang))
            ey = int(c - max_r_px * math.sin(ang))
            cv2.line(panel, (c, c), (ex, ey), col, thick)

        # Plot Kalman tracks & velocity vectors
        for tr in tracks:
            px = int(c + float(tr.pos[0]) * scale)
            py = int(c - float(tr.pos[1]) * scale)
            is_pri = (tr.track_id == primary_id)
            col = (0, 255, 0) if is_pri else (0, 200, 255)
            cv2.circle(panel, (px, py), 5 if is_pri else 4, col, -1)

            vx_end = int(px + float(tr.vel[0]) * 1.2 * scale)
            vy_end = int(py - float(tr.vel[1]) * 1.2 * scale)
            cv2.line(panel, (px, py), (vx_end, vy_end), col, 1)
            cv2.putText(panel, f"T{tr.track_id}", (px + 7, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

        cv2.circle(panel, (c, c), 4, (240, 240, 240), -1)
        cv2.putText(panel, "RADAR PPI (KF)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 230, 150), 1)
        cv2.putText(
            panel,
            f"TRACKS:{len(tracks)}  POD:W{turret.active_pod}",
            (10, size - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (160, 210, 180),
            1,
        )
        return panel