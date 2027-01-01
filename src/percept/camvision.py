'''
optical cam vision for emden
'''
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mujoco

import worldconfig as cfg
from percept.radars import TrackEstimate
from percept.yolodetector import YOLOUASDetector, YOLODetection
from control.controller import TurretState
from control.ballistics import BallisticSolution, EngagementDoctrine, FireControlState
from sim_world.swarm import FPVTelemetry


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
    conf: float = 0.0
    source: str = "CV-BLOB"
    all_yolo_dets: Optional[List[YOLODetection]] = None


def _draw_brackets(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int], t: int = 2) -> None:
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
    """Stage 2 optical tracker (Wing YOLO26n/CV + Overhead Zenith EO Dome) + MIL-SPEC C2 HUD."""

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int = cfg.RENDER_W,
        height: int = cfg.RENDER_H,
        enable_yolo: bool = False,
    ):
        self.model = model
        self.w = width
        self.h = height
        self.cx = width * 0.5
        self.cy = height * 0.5

        self.cam_ids = {
            cfg.CAM_WING1: model.camera(cfg.CAM_WING1).id,
            cfg.CAM_WING2: model.camera(cfg.CAM_WING2).id,
        }
        zid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cfg.CAM_ZENITH)
        if zid >= 0:
            self.cam_ids[cfg.CAM_ZENITH] = int(zid)

        self.focal_px = {
            name: (height * 0.5) / math.tan(math.radians(float(model.cam_fovy[cid]) * 0.5))
            for name, cid in self.cam_ids.items()
        }

        self.yolo: Optional[YOLOUASDetector] = YOLOUASDetector(cfg.YOLO_ONNX_PATH) if enable_yolo else None
        self.use_yolo: bool = bool(self.yolo is not None and self.yolo.available)

    def toggle_detector(self) -> str:
        if self.yolo is None or not self.yolo.available:
            self.use_yolo = False
            return "CV-BLOB (YOLO ONNX not found)"
        self.use_yolo = not self.use_yolo
        return "YOLO26n" if self.use_yolo else "CV-BLOB"

    def detector_status_text(self) -> str:
        if self.use_yolo and self.yolo is not None:
            return f"YOLO26n {self.yolo.last_ms:4.1f}ms"
        return "CV-BLOB"

    def project_point(
        self,
        data: mujoco.MjData,
        cam_name: str,
        world_pos: np.ndarray,
        img_w: Optional[int] = None,
        img_h: Optional[int] = None,
    ) -> Optional[Tuple[float, float, float]]:
        if cam_name not in self.cam_ids:
            return None
        cid = self.cam_ids[cam_name]
        cam_pos = data.cam_xpos[cid]
        cam_R = data.cam_xmat[cid].reshape(3, 3)

        p_cam = cam_R.T @ (world_pos - cam_pos)
        depth = -float(p_cam[2])
        if depth <= 0.35:
            return None

        w = self.w if img_w is None else img_w
        h = self.h if img_h is None else img_h
        f = (h * 0.5) / math.tan(math.radians(float(self.model.cam_fovy[cid]) * 0.5))
        u = (w * 0.5) + f * (float(p_cam[0]) / depth)
        v = (h * 0.5) - f * (float(p_cam[1]) / depth)
        return u, v, depth

    def _track_with_yolo(
        self,
        data: mujoco.MjData,
        cam_name: str,
        frame_bgr: np.ndarray,
        radar_track: Optional[TrackEstimate],
    ) -> OpticalResult:
        dets = self.yolo.detect(frame_bgr) if self.yolo is not None else []
        if radar_track is None:
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "YOLO26n", dets,
            )

        proj = self.project_point(data, cam_name, radar_track.pos)
        if proj is None:
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "YOLO26n", dets,
            )

        u_gate, v_gate, _ = proj
        if not (-16.0 <= u_gate <= self.w + 16.0 and -16.0 <= v_gate <= self.h + 16.0):
            return OpticalResult(
                cam_name, False, False, None, None, None, (0.0, 0.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "YOLO26n", dets,
            )

        gu = int(np.clip(round(u_gate), 0, self.w - 1))
        gv = int(np.clip(round(v_gate), 0, self.h - 1))

        best_det: Optional[YOLODetection] = None
        best_score = -1e9
        for d in dets:
            dist = math.hypot(d.center_uv[0] - u_gate, d.center_uv[1] - v_gate)
            if dist <= 85.0:
                score = d.conf * 100.0 - 0.85 * dist
                if score > best_score:
                    best_score = score
                    best_det = d

        if best_det is None:
            return OpticalResult(
                cam_name, False, True, (gu, gv), None, None, (0.0, 0.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "YOLO26n", dets,
            )

        cx_det, cy_det = best_det.center_uv
        bx, by, bw, bh = best_det.bbox
        err_u = cx_det - self.cx
        err_v = cy_det - self.cy
        f = self.focal_px[cam_name]

        return OpticalResult(
            cam_name=cam_name,
            locked=(math.hypot(err_u, err_v) <= cfg.OPTICAL_LOCK_PX_THRESH),
            gate_visible=True,
            gate_uv=(gu, gv),
            det_uv=(int(round(cx_det)), int(round(cy_det))),
            bbox=(bx, by, bw, bh),
            err_px=(err_u, err_v),
            d_yaw_rad=-math.atan2(err_u, f),
            d_pitch_rad=-math.atan2(err_v, f),
            cue_d_yaw_rad=-math.atan2(cx_det - u_gate, f),
            cue_d_pitch_rad=-math.atan2(cy_det - v_gate, f),
            area_px=float(bw * bh),
            conf=best_det.conf,
            source="YOLO26n",
            all_yolo_dets=dets,
        )

    def track_camera(
        self,
        data: mujoco.MjData,
        cam_name: str,
        frame_bgr: np.ndarray,
        radar_track: Optional[TrackEstimate],
        allow_yolo: bool = True,
    ) -> OpticalResult:
        if self.use_yolo and allow_yolo and self.yolo is not None and self.yolo.available:
            return self._track_with_yolo(data, cam_name, frame_bgr, radar_track)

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
        x0, y0 = max(0, gu - gate_r), max(0, gv - gate_r)
        x1, y1 = min(self.w, gu + gate_r), min(self.h, gv + gate_r)

        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return OpticalResult(
                cam_name, False, True, (gu, gv), None, None, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0
            )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bg = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(gray, bg)
        _, mask = cv2.threshold(diff, 11, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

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

        return OpticalResult(
            cam_name=cam_name,
            locked=(math.hypot(err_u, err_v) <= cfg.OPTICAL_LOCK_PX_THRESH),
            gate_visible=True,
            gate_uv=(gu, gv),
            det_uv=(int(round(cx_det)), int(round(cy_det))),
            bbox=bbox,
            err_px=(err_u, err_v),
            d_yaw_rad=-math.atan2(err_u, f),
            d_pitch_rad=-math.atan2(err_v, f),
            cue_d_yaw_rad=-math.atan2(cx_det - u_gate, f),
            cue_d_pitch_rad=-math.atan2(cy_det - v_gate, f),
            area_px=area,
            conf=0.0,
            source="CV-BLOB",
            all_yolo_dets=None,
        )

    def _draw_6x6_matrix(
        self,
        img: np.ndarray,
        tubes: np.ndarray,
        last_fired: Tuple[int, float],
        sim_time: float,
        reload_prog: Optional[float],
    ) -> None:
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
                    col = (40, 80, 255)
                elif tubes[r, c]:
                    col = (60, 235, 110)
                else:
                    col = (38, 44, 48)
                cv2.rectangle(img, (x, y), (x + cell, y + cell), col, -1)

    def draw_zenith_hud(
        self,
        frame_bgr: np.ndarray,
        data: mujoco.MjData,
        tracks: List[TrackEstimate],
        aps_ammo: int,
        aps_target_id: Optional[int],
        aps_firing: bool,
        sim_time: float,
        size: int = 270,
        emden_hp: int = cfg.EMDEN_MAX_HP,
    ) -> np.ndarray:
        """Overhead 110 deg Zenith EO Dome view with 30/60 deg elevation rings & Roof APS status."""
        # Center-crop 4:3 frame into square dome view and resize cleanly
        fh, fw = frame_bgr.shape[:2]
        if fw > fh:
            x0 = (fw - fh) // 2
            sq = frame_bgr[:, x0 : x0 + fh]
        else:
            sq = frame_bgr
        img = cv2.resize(sq, (size, size), interpolation=cv2.INTER_LINEAR)
        c = size // 2

        # Subtle hemispherical dome aperture vignette + 30 deg / 60 deg elevation rings
        cv2.circle(img, (c, c), c - 14, (45, 95, 80), 1)
        cv2.circle(img, (c, c), int((c - 14) * 0.56), (40, 75, 115), 1)  # ~60 deg inner top-attack ring
        cv2.line(img, (c - 14, c), (c + 14, c), (70, 200, 170), 1)
        cv2.line(img, (c, c - 14), (c, c + 14), (70, 200, 170), 1)

        if emden_hp <= 0:
            tint = img.copy()
            cv2.rectangle(tint, (0, 0), (size, size), (18, 12, 75), -1)
            cv2.addWeighted(tint, 0.55, img, 0.45, 0, img)

        top_threats = 0
        for tr in tracks:
            rel = tr.pos - cfg.APS_ORIGIN
            elev_deg = math.degrees(math.atan2(float(rel[2]), max(math.hypot(float(rel[0]), float(rel[1])), 1e-4)))
            if elev_deg < 20.0:
                continue
            proj = self.project_point(data, cfg.CAM_ZENITH, tr.pos, img_w=size, img_h=size)
            if proj is None:
                continue
            u, v, _ = proj
            if not (8 <= u < size - 8 and 26 <= v < size - 24):
                continue

            is_aps_tgt = (aps_target_id is not None and tr.track_id == aps_target_id)
            in_cone = (elev_deg >= cfg.APS_MIN_ELEV_DEG and tr.range_m <= cfg.APS_MAX_RANGE_M)
            if in_cone:
                top_threats += 1

            col = (45, 65, 255) if is_aps_tgt else ((0, 190, 255) if in_cone else (70, 235, 130))
            iu, iv = int(round(u)), int(round(v))
            _draw_brackets(img, iu - 14, iv - 14, iu + 14, iv + 14, col, 2 if is_aps_tgt else 1)
            cv2.putText(
                img,
                f"T{tr.track_id} {elev_deg:.0f}d",
                (max(4, iu - 18), max(38, iv - 17)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                col,
                1,
            )

        if aps_firing and (int(sim_time * 12.0) % 2 == 0):
            cv2.rectangle(img, (2, 2), (size - 3, size - 3), (45, 85, 255), 3)

        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (size, 24), (10, 14, 18), -1)
        cv2.rectangle(overlay, (0, size - 22), (size, size), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        if emden_hp <= 0:
            st_txt, st_col = "OFFLINE", (60, 75, 255)
        elif aps_firing:
            st_txt, st_col = "APS FIRE", (45, 75, 255)
        elif top_threats > 0:
            st_txt, st_col = "TOP-ATK!", (0, 195, 255)
        else:
            st_txt, st_col = "CLEAR", (70, 235, 120)

        cv2.putText(img, "ZENITH DOME", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 235, 225), 1)
        cv2.putText(img, st_txt, (size - 82, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, st_col, 2)
        cv2.putText(
            img,
            f"ROOF APS: {aps_ammo}/{cfg.APS_MAG_CAPACITY}  (EL>28d)",
            (6, size - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (180, 225, 210),
            1,
        )
        return img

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
        fpv_id: Optional[int] = None,
        rl_boss_id: Optional[int] = None,
        wind_comp_on: Optional[bool] = None,
        emden_hp: int = cfg.EMDEN_MAX_HP,
        damage_flash: float = 0.0,
        sec_firing: bool = False,
    ) -> np.ndarray:
        img = frame_bgr.copy()
        cx, cy = int(self.cx), int(self.cy)
        cam_name = cfg.CAM_WING1 if pod_num == 1 else cfg.CAM_WING2

        if emden_hp <= 0:
            tint = img.copy()
            cv2.rectangle(tint, (0, 0), (self.w, self.h), (18, 12, 75), -1)
            cv2.addWeighted(tint, 0.55, img, 0.45, 0, img)
        elif damage_flash > 0.0:
            tint = img.copy()
            cv2.rectangle(tint, (0, 0), (self.w, self.h), (25, 25, 225), -1)
            cv2.addWeighted(tint, min(0.45, damage_flash), img, 1.0 - min(0.45, damage_flash), 0, img)

        if emden_hp <= 0:
            ret_col = (60, 60, 180)
        elif reload_prog is not None:
            ret_col = (0, 190, 255)
        elif (is_primary and fsm_state in (FireControlState.FIRING, FireControlState.CIWS_TERMINAL)) or sec_firing:
            ret_col = (40, 75, 255)
        elif is_primary and fsm_state == FireControlState.AMBUSH_SWAP:
            ret_col = (255, 190, 40)
        elif is_primary and fsm_state in (FireControlState.AUTH_REQ, FireControlState.BURST_PAUSE):
            ret_col = (0, 200, 255)
        elif is_primary and (fsm_state == FireControlState.LEAD_CONVERGED or opt.locked):
            ret_col = (60, 255, 120)
        elif is_primary and fsm_state == FireControlState.MANUAL_RWS:
            ret_col = (80, 240, 255)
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

        if emden_hp > 0:
            if opt.all_yolo_dets:
                for d in opt.all_yolo_dets:
                    if opt.bbox is not None and d.bbox == opt.bbox:
                        continue
                    dx, dy, dw, dh = d.bbox
                    cv2.rectangle(img, (dx, dy), (dx + dw, dy + dh), (180, 210, 60), 1)
                    cv2.putText(
                        img, f"UAS {d.conf:.2f}", (dx, max(42, dy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 220, 80), 1,
                    )

            if opt.gate_visible and opt.gate_uv is not None:
                gu, gv = opt.gate_uv
                _draw_brackets(img, gu - 18, gv - 18, gu + 18, gv + 18, (0, 200, 240), 1)

            if opt.bbox is not None and opt.det_uv is not None:
                bx, by, bw, bh = opt.bbox
                is_fpv_target = (track is not None and fpv_id is not None and track.track_id == fpv_id)
                is_rl_target = (track is not None and rl_boss_id is not None and track.track_id == rl_boss_id)
                if is_rl_target:
                    bcol = (40, 115, 255)
                elif is_fpv_target:
                    bcol = (210, 60, 255)
                else:
                    bcol = (60, 255, 110) if is_primary else (0, 200, 240)
                _draw_brackets(img, bx - 6, by - 6, bx + bw + 6, by + bh + 6, bcol, 2)
                if track is not None:
                    if is_rl_target:
                        base_lbl = f"RL-T{track.track_id}"
                    elif is_fpv_target:
                        base_lbl = f"FPV-T{track.track_id}"
                    else:
                        base_lbl = f"T{track.track_id}"
                    lbl = f"{base_lbl} {opt.conf:.2f}" if (opt.source == "YOLO26n" and opt.conf > 0.0) else base_lbl
                    cv2.putText(img, lbl, (bx - 4, max(44, by - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bcol, 1)

            if (is_primary or sec_firing) and solution is not None and solution.valid and data is not None:
                aim_proj = self.project_point(data, cam_name, solution.aim_pos)
                if aim_proj is not None:
                    au, av = int(round(aim_proj[0])), int(round(aim_proj[1]))
                    if 0 <= au < self.w and 0 <= av < self.h:
                        if opt.det_uv is not None:
                            cv2.line(img, opt.det_uv, (au, av), (255, 225, 40), 1)
                        pts = np.array([[au, av - 8], [au + 8, av], [au, av + 8], [au - 8, av]], dtype=np.int32)
                        cv2.polylines(img, [pts], True, (255, 235, 60), 2)
                        lead_tag = "LEAD+W" if solution.wind_comp_active else "LEAD"
                        cv2.putText(img, lead_tag, (au + 10, av + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 235, 60), 1)

        if tubes is not None:
            self._draw_6x6_matrix(img, tubes, last_fired, sim_time, reload_prog)

        if reload_prog is not None and emden_hp > 0:
            bw_bar = 180
            bx0, by0 = cx - bw_bar // 2, cy + 36
            cv2.rectangle(img, (bx0 - 2, by0 - 2), (bx0 + bw_bar + 2, by0 + 18), (18, 22, 26), -1)
            cv2.rectangle(img, (bx0, by0), (bx0 + int(bw_bar * reload_prog), by0 + 16), (0, 195, 255), -1)
            cv2.rectangle(img, (bx0 - 2, by0 - 2), (bx0 + bw_bar + 2, by0 + 18), (0, 220, 255), 1)
            cv2.putText(img, f"RELOADING {int(reload_prog * 100):3d}%", (bx0 + 30, by0 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        if emden_hp <= 0:
            cv2.rectangle(img, (cx - 155, cy - 28), (cx + 155, cy + 28), (20, 16, 110), -1)
            cv2.rectangle(img, (cx - 155, cy - 28), (cx + 155, cy + 28), (60, 75, 255), 2)
            cv2.putText(img, "EMDEN DESTROYED", (cx - 102, cy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (90, 110, 255), 2)
            cv2.putText(img, "Press [N] to Repair & Restart", (cx - 108, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 240), 1)
        elif is_primary and fsm_state == FireControlState.AUTH_REQ:
            blink = (int(sim_time * 5.0) % 2) == 0
            bg_c = (15, 110, 190) if blink else (15, 65, 110)
            cv2.rectangle(img, (cx - 142, 38), (cx + 142, 68), bg_c, -1)
            cv2.rectangle(img, (cx - 142, 38), (cx + 142, 68), (40, 220, 255), 2)
            tid_s = f"T{track.track_id}" if track is not None else "TGT"
            cv2.putText(img, f"AUTH REQ ({tid_s}) - PRESS [ENTER]", (cx - 130, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)

        if emden_hp <= 0:
            mode_txt, mode_col = "OFFLINE", (60, 75, 255)
        elif reload_prog is not None:
            mode_txt, mode_col = "RELOADING", (0, 200, 255)
        elif not is_primary:
            if sec_firing:
                mode_txt, mode_col = "DUAL FIRE", (45, 90, 255)
            elif track is not None:
                mode_txt, mode_col = "REAR TRK", (0, 205, 255)
            else:
                mode_txt, mode_col = "STANDBY", (165, 175, 180)
        elif fsm_state is not None:
            mode_txt = fsm_state.value
            color_map = {
                FireControlState.SEARCH: (0, 200, 255),
                FireControlState.RADAR_TRACK: (0, 165, 255),
                FireControlState.OPTICAL_LOCK: (0, 235, 255),
                FireControlState.LEAD_CONVERGED: (60, 255, 110),
                FireControlState.AUTH_REQ: (0, 215, 255),
                FireControlState.FIRING: (50, 75, 255),
                FireControlState.CIWS_TERMINAL: (35, 100, 255),
                FireControlState.BURST_PAUSE: (0, 210, 245),
                FireControlState.AMBUSH_SWAP: (255, 195, 50),
                FireControlState.MANUAL_RWS: (80, 240, 255),
                FireControlState.RELOADING: (0, 200, 255),
                FireControlState.OUT_OF_ENVELOPE: (0, 120, 255),
                FireControlState.WINCHESTER: (80, 90, 255),
                FireControlState.SYS_OFFLINE: (60, 75, 255),
            }
            mode_col = color_map.get(fsm_state, (220, 220, 220))
        else:
            mode_txt, mode_col = "TRACK", (0, 255, 100)

        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, 30), (10, 14, 18), -1)
        cv2.rectangle(overlay, (0, self.h - 28), (self.w, self.h), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        ammo_str = f" {ammo:02d}/{cfg.POD_MAG_CAPACITY}" if ammo is not None else ""
        pod_role = "PRI" if is_primary else ("DUAL" if sec_firing else "SEC")
        pod_label = f"W{pod_num} {pod_role} |{ammo_str}"
        cv2.putText(img, pod_label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 238, 235), 1)
        cv2.putText(img, mode_txt, (self.w - 134, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, mode_col, 2)

        if is_primary and emden_hp > 0:
            det_col = (80, 255, 140) if opt.source == "YOLO26n" else (120, 200, 235)
            imm_s = f" | IMM-M:{int(track.maneuver_prob * 100):02d}%" if track is not None else ""
            cv2.putText(img, f"OPT:{opt.source}{imm_s}", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.35, det_col, 1)

        pitch_deg = math.degrees(turret.p1_rad if pod_num == 1 else turret.p2_rad)
        elev_deg = pitch_deg + math.degrees(
            cfg.WING1_ZERO_ELEV_RAD if pod_num == 1 else cfg.WING2_ZERO_ELEV_RAD
        )
        if track is not None and (is_primary or sec_firing) and solution is not None and solution.valid and emden_hp > 0:
            err_show = turret.boresight_err_deg if is_primary else turret.sec_boresight_err_deg
            w_tag = (
                f"W:{solution.wind_drift_m:.1f}m"
                if solution.wind_comp_active
                else ("W:OFF" if wind_comp_on is False else f"LD:{solution.lead_angle_deg:3.1f}d")
            )
            footer = (
                f"T{track.track_id} R:{track.range_m:4.1f}m TOF:{solution.tof_s:.2f}s "
                f"{w_tag} ERR:{err_show:3.1f}d"
            )
        else:
            footer = f"AZ:{math.degrees(turret.yaw_rad):+6.1f}d  EL:{elev_deg:+5.1f}d"

        cv2.putText(img, footer, (8, self.h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (195, 230, 210), 1)

        if is_primary and splash_text and emden_hp > 0 and fsm_state != FireControlState.AUTH_REQ:
            is_hit_alert = splash_text.startswith("IMPACT")
            bg_s = (20, 25, 165) if is_hit_alert else (18, 125, 35)
            bd_s = (80, 95, 255) if is_hit_alert else (100, 255, 130)
            cv2.rectangle(img, (cx - 125, 38), (cx + 125, 66), bg_s, -1)
            cv2.rectangle(img, (cx - 125, 38), (cx + 125, 66), bd_s, 1)
            cv2.putText(img, splash_text, (cx - 114, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 2)

        return img

    def draw_radar_ppi(
        self,
        tracks: List[TrackEstimate],
        primary_id: Optional[int],
        turret: TurretState,
        size: int = 270,
        sim_time: float = 0.0,
        wave_num: Optional[int] = None,
        kills: Optional[int] = None,
        breaches: Optional[int] = None,
        shots_fired: Optional[int] = None,
        weapons_free: Optional[bool] = None,
        projectile_positions: Optional[List[np.ndarray]] = None,
        wind_vec: Optional[np.ndarray] = None,
        wind_comp_on: Optional[bool] = None,
        fpv_id: Optional[int] = None,
        rl_boss_id: Optional[int] = None,
        click_ripples: Optional[List[Tuple[float, float, float]]] = None,
    ) -> np.ndarray:
        panel = np.full((size, size, 3), (10, 16, 14), dtype=np.uint8)
        c = size // 2
        max_r_px = (size // 2) - 20
        scale = max_r_px / cfg.ARENA_RADIUS_M

        for ring_m in (5, 10, 15, 20):
            r_px = int(ring_m * scale)
            cv2.circle(panel, (c, c), r_px, (28, 62, 46), 1)
            if ring_m in (10, 20):
                cv2.putText(panel, f"{ring_m}m", (c + 3, c - r_px + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (65, 135, 95), 1)

        perim_px = max(4, int(cfg.DEFENSE_PERIMETER_M * scale))
        cv2.circle(panel, (c, c), perim_px, (45, 55, 185), 1)

        cv2.line(panel, (c, 14), (c, size - 14), (22, 46, 36), 1)
        cv2.line(panel, (14, c), (size - 14, c), (22, 46, 36), 1)

        sweep_ang = (sim_time * 3.8) % (2.0 * math.pi)
        sx = int(c + max_r_px * math.cos(sweep_ang))
        sy = int(c - max_r_px * math.sin(sweep_ang))
        cv2.line(panel, (c, c), (sx, sy), (45, 195, 100), 1)

        if click_ripples:
            for rx, ry, t_click in click_ripples:
                u = (sim_time - t_click) / 0.65
                if 0.0 <= u <= 1.0:
                    px = int(c + rx * scale)
                    py = int(c - ry * scale)
                    cv2.circle(panel, (px, py), int(4 + 16 * u), (80, 220, 255), 1)

        active_az = turret.yaw_rad if turret.active_pod == 1 else (turret.yaw_rad + math.pi)
        rear_az = active_az + math.pi
        half_fov = math.radians(cfg.OPTICAL_FOV_DEG * 0.5)
        for ang, col, thick in (
            (active_az, (60, 255, 130), 2),
            (active_az - half_fov, (25, 120, 65), 1),
            (active_az + half_fov, (25, 120, 65), 1),
            (rear_az, (45, 125, 145), 1),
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
            is_fpv = (fpv_id is not None and tr.track_id == fpv_id)
            is_rl = (rl_boss_id is not None and tr.track_id == rl_boss_id)

            if is_rl:
                col = (40, 115, 255)
                pts = np.array([[px, py - 6], [px + 5, py + 5], [px - 5, py + 5]], dtype=np.int32)
                cv2.fillPoly(panel, [pts], col)
                if is_pri:
                    cv2.circle(panel, (px, py), 9, (60, 255, 100), 1)
                tag = "RL"
            elif is_fpv:
                col = (210, 65, 255)
                pts = np.array([[px, py - 5], [px + 5, py], [px, py + 5], [px - 5, py]], dtype=np.int32)
                cv2.fillPoly(panel, [pts], col)
                if is_pri:
                    cv2.circle(panel, (px, py), 8, (60, 255, 100), 1)
                tag = "FPV"
            else:
                col = (50, 255, 90) if is_pri else (0, 200, 255)
                cv2.circle(panel, (px, py), 4 if is_pri else 3, col, -1)
                tag = f"T{tr.track_id}"

            vx_end = int(px + float(tr.vel[0]) * 0.9 * scale)
            vy_end = int(py - float(tr.vel[1]) * 0.9 * scale)
            cv2.line(panel, (px, py), (vx_end, vy_end), col, 1)
            cv2.putText(panel, tag, (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

        if wind_vec is not None:
            wspd = math.hypot(float(wind_vec[0]), float(wind_vec[1]))
            wc_x, wc_y = size - 32, size - 40
            cv2.circle(panel, (wc_x, wc_y), 15, (40, 75, 85), 1)
            wcol = (80, 240, 255) if (wind_comp_on is not False) else (60, 90, 255)
            if wspd > 0.3:
                ang = math.atan2(float(wind_vec[1]), float(wind_vec[0]))
                L = min(14.0, 4.0 + 0.4 * wspd)
                p_from = (int(wc_x - 0.5 * L * math.cos(ang)), int(wc_y + 0.5 * L * math.sin(ang)))
                p_to = (int(wc_x + 0.7 * L * math.cos(ang)), int(wc_y - 0.7 * L * math.sin(ang)))
                cv2.arrowedLine(panel, p_from, p_to, wcol, 2, tipLength=0.38)
            cv2.putText(panel, f"{wspd:2.0f}m/s", (wc_x - 16, wc_y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, wcol, 1)

        cv2.circle(panel, (c, c), 3, (240, 245, 245), -1)

        if wave_num is not None:
            w_txt = "WPN:FREE" if weapons_free else "WPN:HOLD"
            w_col = (70, 255, 115) if weapons_free else (70, 185, 255)
            cv2.putText(panel, f"WAVE {wave_num}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 235, 170), 1)
            cv2.putText(panel, w_txt, (size - 82, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, w_col, 1)
            cv2.putText(
                panel,
                f"K:{kills or 0}  RDS:{shots_fired or 0}  HITS:{breaches or 0}",
                (6, size - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (170, 225, 195),
                1,
            )
        return panel

    @staticmethod
    def draw_c2_header(
        total_width: int,
        doctrine: EngagementDoctrine,
        wind_label: str,
        wind_comp_on: bool,
        spawn_type: str,
        fpv_active: bool,
        auto_waves: bool,
        detector_txt: str = "CV-BLOB",
        rl_boss_active: bool = False,
        emden_hp: int = cfg.EMDEN_MAX_HP,
    ) -> np.ndarray:
        bar = np.full((38, total_width, 3), (12, 16, 20), dtype=np.uint8)
        cv2.line(bar, (0, 37), (total_width, 37), (45, 85, 70), 1)

        hp_frac = float(np.clip(emden_hp / float(cfg.EMDEN_MAX_HP), 0.0, 1.0))
        hp_col = (60, 245, 115) if hp_frac > 0.6 else ((0, 195, 255) if hp_frac > 0.25 else (55, 65, 255))
        cv2.putText(bar, "HP", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hp_col, 2)
        bx0, by0, bw_max = 32, 11, 86
        cv2.rectangle(bar, (bx0, by0), (bx0 + bw_max, by0 + 16), (30, 36, 40), -1)
        cv2.rectangle(bar, (bx0, by0), (bx0 + int(bw_max * hp_frac), by0 + 16), hp_col, -1)
        cv2.rectangle(bar, (bx0, by0), (bx0 + bw_max, by0 + 16), (95, 115, 110), 1)
        cv2.putText(bar, f"{max(0, emden_hp):3d}%", (bx0 + 22, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

        doc_colors = {
            EngagementDoctrine.AUTO: (60, 255, 120),
            EngagementDoctrine.HOTL: (0, 215, 255),
            EngagementDoctrine.RWS: (80, 240, 255),
        }
        dcol = doc_colors.get(doctrine, (220, 220, 220))
        cv2.putText(bar, f"| {doctrine.value}", (128, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, dcol, 2)

        det_col = (70, 255, 140) if detector_txt.startswith("YOLO") else (100, 205, 240)
        cv2.putText(bar, f"| {detector_txt}", (300, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, det_col, 1)

        comp_txt = "W:ON" if wind_comp_on else "W:OFF"
        comp_col = (70, 245, 160) if wind_comp_on else (60, 85, 255)
        cv2.putText(bar, f"| {wind_label}", (485, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 220, 235), 1)
        cv2.putText(bar, comp_txt, (720, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, comp_col, 2)

        cv2.putText(
            bar,
            f"| LMB:{spawn_type} WV:{'ON' if auto_waves else 'OFF'}",
            (795, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 215, 200),
            1,
        )

        if rl_boss_active:
            adv_txt, adv_col = "RL-BOSS: LIVE", (40, 125, 255)
        elif fpv_active:
            adv_txt, adv_col = "FPV: LIVE", (210, 80, 255)
        else:
            adv_txt, adv_col = "[X]RL  [P]FPV", (145, 165, 170)
        cv2.putText(bar, adv_txt, (total_width - 142, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, adv_col, 2)
        return bar

    @staticmethod
    def draw_c2_footer(total_width: int, doctrine: EngagementDoctrine, fpv_active: bool) -> np.ndarray:
        bar = np.full((26, total_width, 3), (10, 13, 16), dtype=np.uint8)
        cv2.line(bar, (0, 0), (total_width, 0), (35, 65, 55), 1)
        if fpv_active:
            txt = (
                "FPV: [WASD] Fly [ARROWS] Alt/Yaw [SHIFT] Boost [P] Respawn [O] Exit | "
                "SLAM EMDEN (<0.85m) TO DESTROY IT!  [Y] YOLO/CV  [X] RL-Boss  [C] Clear"
            )
        elif doctrine == EngagementDoctrine.RWS:
            txt = (
                "RWS: [ARROWS] Slew [SHIFT] Fast [SPACE] Fire [TAB] Pod | "
                "[Y] YOLO/CV  [X] RL-Boss  [1/2/3] Doc  [K] WindComp  [N] Repair/Next"
            )
        else:
            txt = (
                "[1]AUTO [2]HOTL([ENTER]) [3]RWS | [Y]YOLO26n/CV [X]RL-Boss [P]FPV | "
                "[K]WindComp [B/[/]]Wind | [LMB PPI]Spawn([T]) [R]Reload [N]Repair/Wave [C]Clear"
            )
        cv2.putText(bar, txt, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 195, 185), 1)
        return bar

    @staticmethod
    def draw_fpv_hud(
        frame_bgr: np.ndarray,
        telem: FPVTelemetry,
        rwr_level: str,
        wind_label: str,
        sim_time: float,
        out_size: Tuple[int, int] = (520, 390),
    ) -> np.ndarray:
        img = cv2.resize(frame_bgr, out_size, interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2

        col_main = (230, 130, 255) if telem.active else (120, 120, 130)
        cv2.line(img, (cx - 22, cy), (cx - 8, cy), col_main, 1)
        cv2.line(img, (cx + 8, cy), (cx + 22, cy), col_main, 1)
        cv2.line(img, (cx, cy - 16), (cx, cy - 6), col_main, 1)
        cv2.circle(img, (cx, cy), 2, col_main, -1)

        rwr_styles = {
            "CLEAR": ("RWR: CLEAR", (70, 235, 110), None),
            "TRACKED": ("RWR: RADAR TRACKED", (0, 220, 255), None),
            "LOCKED": ("RWR: OPTICAL LOCK!", (0, 145, 255), (0, 145, 255)),
            "INCOMING": ("!! INCOMING FIRE !!", (45, 55, 255), (45, 55, 255)),
        }
        rwr_txt, rwr_col, border_col = rwr_styles.get(rwr_level, rwr_styles["CLEAR"])

        if border_col is not None and (rwr_level != "INCOMING" or int(sim_time * 10.0) % 2 == 0):
            cv2.rectangle(img, (2, 2), (w - 3, h - 3), border_col, 4)

        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (14, 12, 18), -1)
        cv2.rectangle(overlay, (0, h - 34), (w, h), (14, 12, 18), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        cv2.putText(img, "RED-TEAM KAMIKAZE FPV [T5]", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 110, 255), 2)
        cv2.putText(img, rwr_txt, (w - 215, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, rwr_col, 2)

        boost_tag = " [BOOST]" if telem.boosting else ""
        cv2.putText(
            img,
            f"SPD:{telem.speed_mps:4.1f}m/s{boost_tag}",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (80, 240, 255) if telem.boosting else (210, 230, 220),
            1,
        )
        cv2.putText(
            img,
            f"ALT:{telem.alt_m:3.1f}m  RNG:{telem.dist_to_turret_m:4.1f}m  HDG:{telem.heading_deg:03.0f}d",
            (w - 295, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (210, 230, 220),
            1,
        )

        if telem.neutralized:
            tint = img.copy()
            cv2.rectangle(tint, (0, 34), (w, h - 34), (20, 15, 95), -1)
            cv2.addWeighted(tint, 0.45, img, 0.55, 0, img)
            cv2.putText(img, "SIGNAL LOST - INTERCEPTED", (cx - 175, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 110, 255), 2)
            cv2.putText(img, "Press [P] to Respawn FPV  |  [O] Close", (cx - 150, cy + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1)
        elif telem.breached:
            tint = img.copy()
            cv2.rectangle(tint, (0, 34), (w, h - 34), (15, 85, 25), -1)
            cv2.addWeighted(tint, 0.45, img, 0.55, 0, img)
            cv2.putText(img, "DIRECT HIT ON EMDEN!", (cx - 155, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (110, 255, 130), 2)
            cv2.putText(img, "Turret damaged! Press [P] to Strike Again", (cx - 158, cy + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 235), 1)
        else:
            cv2.putText(img, f"OBJ: DIVE INTO EMDEN (<0.85m) | {wind_label}", (10, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 210, 220), 1)

        return img