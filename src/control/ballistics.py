'''
ballistics gen for emden
'''
import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

import worldconfig as cfg


class EngagementDoctrine(Enum):
    AUTO = "AUTO (C-RAM)"
    HOTL = "HOTL (AUTH)"
    RWS = "RWS MANUAL"


class FireControlState(Enum):
    SEARCH = "SEARCH"
    RADAR_TRACK = "RADAR TRACK"
    OPTICAL_LOCK = "OPTICAL LOCK"
    LEAD_CONVERGED = "LEAD LOCKED"
    AUTH_REQ = "AUTH REQ"
    FIRING = "ENGAGING"
    CIWS_TERMINAL = "CIWS TERM"
    BURST_PAUSE = "BURST WAIT"
    AMBUSH_SWAP = "AMBUSH SWAP"
    MANUAL_RWS = "RWS MANUAL"
    RELOADING = "RELOADING"
    OUT_OF_ENVELOPE = "OUT OF ENV"
    WINCHESTER = "NO AMMO"
    SYS_OFFLINE = "SYS OFFLINE"


@dataclass
class BallisticSolution:
    valid: bool
    in_envelope: bool
    tof_s: float
    intercept_pos: np.ndarray
    aim_pos: np.ndarray
    launch_dir: np.ndarray
    lead_angle_deg: float
    gravity_drop_m: float
    aim_elev_deg: float
    wind_comp_active: bool = False
    wind_drift_m: float = 0.0
    reason: str = "OK"


def _predict_target_singer(
    pt: np.ndarray,
    vt: np.ndarray,
    at: Optional[np.ndarray],
    t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if at is None:
        return pt + vt * t, vt
    tau = cfg.KF_ACC_TAU_S
    decay = math.exp(-t / tau)
    c_p = (tau * tau) * (decay + (t / tau) - 1.0)
    c_v = tau * (1.0 - decay)
    return pt + vt * t + at * c_p, vt + at * c_v


def _rollout_rk2(
    p0x: float, p0y: float, p0z: float,
    ux: float, uy: float, uz: float,
    v0: float, t: float,
    wx: float, wy: float, wz: float,
    gz: float, drag_k: float,
    n_steps: int = 12,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    px, py, pz = p0x, p0y, p0z
    vx, vy, vz = v0 * ux, v0 * uy, v0 * uz
    h = t / n_steps
    half_h = 0.5 * h

    for _ in range(n_steps):
        rx, ry, rz = vx - wx, vy - wy, vz - wz
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        c1 = -drag_k * sp
        ax1, ay1, az1 = c1 * rx, c1 * ry, gz + c1 * rz

        vxm = vx + half_h * ax1
        vym = vy + half_h * ay1
        vzm = vz + half_h * az1

        rxm, rym, rzm = vxm - wx, vym - wy, vzm - wz
        spm = math.sqrt(rxm * rxm + rym * rym + rzm * rzm)
        c2 = -drag_k * spm
        ax2, ay2, az2 = c2 * rxm, c2 * rym, gz + c2 * rzm

        px += h * vxm
        py += h * vym
        pz += h * vzm
        vx += h * ax2
        vy += h * ay2
        vz += h * az2

    return (px, py, pz), (vx, vy, vz)


class BallisticSolver:
    """Gravity-, crosswind/drag-, and IMM-acceleration-compensated 3D ballistic lead solver."""

    def __init__(
        self,
        muzzle_speed: float = cfg.MUZZLE_SPEED_MPS,
        gravity_z: float = cfg.GRAVITY_Z,
    ):
        self.v0 = float(muzzle_speed)
        self.gz = float(gravity_z)
        self.g = np.array([0.0, 0.0, self.gz], dtype=np.float64)
        self.min_elev_deg = cfg.POD_MIN_ELEV_DEG
        self.max_elev_deg = cfg.POD_MAX_ELEV_DEG

    def solve(
        self,
        muzzle_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        wind_vel: Optional[np.ndarray] = None,
        drag_k: float = 0.0,
        compensate_wind: bool = True,
        target_acc: Optional[np.ndarray] = None,
        ciws_margin_deg: float = 0.0,
    ) -> BallisticSolution:
        p0 = np.asarray(muzzle_pos, dtype=np.float64)
        pt = np.asarray(target_pos, dtype=np.float64)
        vt = np.asarray(target_vel, dtype=np.float64)
        at = None
        if target_acc is not None:
            at = np.asarray(target_acc, dtype=np.float64).copy()
            an = float(np.linalg.norm(at))
            if an > cfg.KF_MAX_ACCEL_MPS2:
                at *= cfg.KF_MAX_ACCEL_MPS2 / an

        r = pt - p0
        a = -0.5 * self.g

        dist = float(np.linalg.norm(r))
        if dist < 0.45 or dist > cfg.MAX_INTERCEPT_RANGE_M:
            return BallisticSolution(
                valid=False,
                in_envelope=False,
                tof_s=0.0,
                intercept_pos=pt.copy(),
                aim_pos=pt.copy(),
                launch_dir=r / max(dist, 1e-6),
                lead_angle_deg=0.0,
                gravity_drop_m=0.0,
                aim_elev_deg=0.0,
                reason="RANGE",
            )

        c4 = float(np.dot(a, a))
        c3 = 2.0 * float(np.dot(vt, a))
        c2 = float(np.dot(vt, vt)) + 2.0 * float(np.dot(r, a)) - (self.v0 * self.v0)
        c1 = 2.0 * float(np.dot(r, vt))
        c0 = float(np.dot(r, r))

        roots = np.roots([c4, c3, c2, c1, c0])
        real_pos = [
            float(rt.real)
            for rt in roots
            if abs(rt.imag) < 1e-4 and 1e-3 < rt.real <= cfg.MAX_TOF_S
        ]
        if not real_pos:
            return BallisticSolution(
                valid=False,
                in_envelope=False,
                tof_s=0.0,
                intercept_pos=pt.copy(),
                aim_pos=pt.copy(),
                launch_dir=r / max(dist, 1e-6),
                lead_angle_deg=0.0,
                gravity_drop_m=0.0,
                aim_elev_deg=0.0,
                reason="NO_ROOT",
            )

        t = min(real_pos)
        for _ in range(3):
            p_pred, v_pred = _predict_target_singer(pt, vt, at, t)
            d = (p_pred - p0) + a * (t * t)
            dp = v_pred + 2.0 * a * t
            f_val = float(np.dot(d, d)) - (self.v0 * t) ** 2
            f_der = 2.0 * float(np.dot(d, dp)) - 2.0 * (self.v0 * self.v0) * t
            if abs(f_der) > 1e-9:
                t_next = t - f_val / f_der
                if 1e-3 < t_next <= cfg.MAX_TOF_S:
                    t = t_next

        intercept_vac, _ = _predict_target_singer(pt, vt, at, t)
        drop_vac = -0.5 * self.g * (t * t)
        aim_vac = intercept_vac + drop_vac
        vac_vec = aim_vac - p0
        vac_dir = vac_vec / max(float(np.linalg.norm(vac_vec)), 1e-6)

        max_el = self.max_elev_deg + (ciws_margin_deg if dist < 8.0 else 0.0)
        min_z = 0.12 if dist < 4.5 else 0.25

        if drag_k <= 1e-9:
            los_dir = r / max(dist, 1e-6)
            lead_deg = math.degrees(math.acos(float(np.clip(np.dot(los_dir, vac_dir), -1.0, 1.0))))
            horiz = math.hypot(float(vac_dir[0]), float(vac_dir[1]))
            aim_elev_deg = math.degrees(math.atan2(float(vac_dir[2]), max(horiz, 1e-6)))
            in_env = (self.min_elev_deg <= aim_elev_deg <= max_el) and (intercept_vac[2] > min_z)
            return BallisticSolution(
                valid=True,
                in_envelope=in_env,
                tof_s=t,
                intercept_pos=intercept_vac,
                aim_pos=aim_vac,
                launch_dir=vac_dir,
                lead_angle_deg=lead_deg,
                gravity_drop_m=float(drop_vac[2]),
                aim_elev_deg=aim_elev_deg,
                wind_comp_active=False,
                wind_drift_m=0.0,
                reason="OK" if in_env else "ELEV_LIMIT",
            )

        use_wind = bool(compensate_wind and wind_vel is not None)
        wx = float(wind_vel[0]) if use_wind else 0.0
        wy = float(wind_vel[1]) if use_wind else 0.0
        wz = float(wind_vel[2]) if use_wind else 0.0

        p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
        ux, uy, uz = float(vac_dir[0]), float(vac_dir[1]), float(vac_dir[2])
        t = min(cfg.MAX_TOF_S, t * (1.0 + 0.45 * drag_k * dist))

        for _ in range(7):
            (ex, ey, ez), (evx, evy, evz) = _rollout_rk2(
                p0x, p0y, p0z, ux, uy, uz, self.v0, t, wx, wy, wz, self.gz, drag_k, n_steps=12
            )
            p_pred, v_pred = _predict_target_singer(pt, vt, at, t)
            tx, ty, tz = float(p_pred[0]), float(p_pred[1]), float(p_pred[2])
            vtx, vty, vtz = float(v_pred[0]), float(v_pred[1]), float(v_pred[2])

            errx, erry, errz = tx - ex, ty - ey, tz - ez
            if (errx * errx + erry * erry + errz * errz) < 1e-8:
                break

            vrx, vry, vrz = evx - vtx, evy - vty, evz - vtz
            vr_sq = vrx * vrx + vry * vry + vrz * vrz
            dt_corr = (errx * vrx + erry * vry + errz * vrz) / max(vr_sq, 1.0)
            t = max(0.008, min(cfg.MAX_TOF_S, t + dt_corr))

            epx = errx - vrx * dt_corr
            epy = erry - vry * dt_corr
            epz = errz - vrz * dt_corr
            traveled = math.sqrt((ex - p0x) ** 2 + (ey - p0y) ** 2 + (ez - p0z) ** 2)
            inv_l = 1.0 / max(traveled, 0.35)

            ux += epx * inv_l
            uy += epy * inv_l
            uz += epz * inv_l
            unorm = math.sqrt(ux * ux + uy * uy + uz * uz)
            if unorm > 1e-9:
                ux /= unorm
                uy /= unorm
                uz /= unorm

        launch_dir = np.array([ux, uy, uz], dtype=np.float64)
        intercept_pos, _ = _predict_target_singer(pt, vt, at, t)
        dist_int = max(float(np.linalg.norm(intercept_pos - p0)), 0.35)
        aim_pos = p0 + launch_dir * dist_int

        wind_drift_m = 0.0
        if use_wind:
            (nx, ny, nz), _ = _rollout_rk2(
                p0x, p0y, p0z, ux, uy, uz, self.v0, t, 0.0, 0.0, 0.0, self.gz, drag_k, n_steps=10
            )
            wind_drift_m = math.sqrt(
                (nx - float(intercept_pos[0])) ** 2
                + (ny - float(intercept_pos[1])) ** 2
                + (nz - float(intercept_pos[2])) ** 2
            )

        los_dir = r / max(dist, 1e-6)
        lead_deg = math.degrees(math.acos(float(np.clip(np.dot(los_dir, launch_dir), -1.0, 1.0))))
        horiz = math.hypot(ux, uy)
        aim_elev_deg = math.degrees(math.atan2(uz, max(horiz, 1e-6)))
        in_env = (self.min_elev_deg <= aim_elev_deg <= max_el) and (intercept_pos[2] > min_z)

        return BallisticSolution(
            valid=True,
            in_envelope=in_env,
            tof_s=t,
            intercept_pos=intercept_pos,
            aim_pos=aim_pos,
            launch_dir=launch_dir,
            lead_angle_deg=lead_deg,
            gravity_drop_m=0.5 * abs(self.gz) * (t * t),
            aim_elev_deg=aim_elev_deg,
            wind_comp_active=use_wind,
            wind_drift_m=wind_drift_m,
            reason="OK" if in_env else "ELEV_LIMIT",
        )

    def predict_trajectory(
        self,
        muzzle_pos: np.ndarray,
        launch_dir: np.ndarray,
        tof_s: float,
        wind_vel: Optional[np.ndarray] = None,
        drag_k: float = cfg.PROJ_DRAG_K,
        n_segments: int = 8,
    ) -> List[np.ndarray]:
        pts = [np.asarray(muzzle_pos, dtype=np.float64).copy()]
        px, py, pz = float(muzzle_pos[0]), float(muzzle_pos[1]), float(muzzle_pos[2])
        vx = float(launch_dir[0]) * self.v0
        vy = float(launch_dir[1]) * self.v0
        vz = float(launch_dir[2]) * self.v0
        wx = float(wind_vel[0]) if wind_vel is not None else 0.0
        wy = float(wind_vel[1]) if wind_vel is not None else 0.0
        wz = float(wind_vel[2]) if wind_vel is not None else 0.0

        h = max(tof_s, 0.02) / n_segments
        half_h = 0.5 * h
        for _ in range(n_segments):
            rx, ry, rz = vx - wx, vy - wy, vz - wz
            c1 = -drag_k * math.sqrt(rx * rx + ry * ry + rz * rz)
            ax1, ay1, az1 = c1 * rx, c1 * ry, self.gz + c1 * rz

            vxm, vym, vzm = vx + half_h * ax1, vy + half_h * ay1, vz + half_h * az1
            rxm, rym, rzm = vxm - wx, vym - wy, vzm - wz
            c2 = -drag_k * math.sqrt(rxm * rxm + rym * rym + rzm * rzm)
            ax2, ay2, az2 = c2 * rxm, c2 * rym, self.gz + c2 * rzm

            px += h * vxm
            py += h * vym
            pz += h * vzm
            vx += h * ax2
            vy += h * ay2
            vz += h * az2
            pts.append(np.array([px, py, pz], dtype=np.float64))
        return pts


class FireControlFSM:
    """State machine with AUTO/HOTL/RWS doctrines, 4-round bursts, and dynamic-cone CIWS Terminal fire."""

    def __init__(self, doctrine: EngagementDoctrine = EngagementDoctrine.AUTO):
        self.doctrine = doctrine
        self.state = FireControlState.SEARCH
        self.converged_since: Optional[float] = None
        self.weapons_free: bool = True
        self.hotl_auth_target: Optional[int] = None
        self.hotl_auth_until: float = -1.0

        self.burst_rounds_fired: int = 0
        self.burst_cooldown_until: float = -1.0
        self.consec_bursts_on_target: int = 0
        self._burst_target_id: Optional[int] = None

    def reset(self) -> None:
        self.state = FireControlState.SEARCH
        self.converged_since = None
        self.hotl_auth_target = None
        self.hotl_auth_until = -1.0
        self.reset_bursts()

    def reset_bursts(self) -> None:
        self.burst_rounds_fired = 0
        self.burst_cooldown_until = -1.0
        self.consec_bursts_on_target = 0
        self._burst_target_id = None

    def notify_round_fired(self, sim_time: float, target_id: Optional[int] = None) -> bool:
        if target_id != self._burst_target_id:
            self._burst_target_id = target_id
            self.burst_rounds_fired = 0
            self.consec_bursts_on_target = 0

        self.burst_rounds_fired += 1
        if self.burst_rounds_fired >= cfg.BURST_MAX_ROUNDS:
            self.burst_rounds_fired = 0
            self.burst_cooldown_until = sim_time + cfg.BURST_COOLDOWN_S
            self.consec_bursts_on_target += 1
            return True
        return False

    def set_doctrine(self, doctrine: EngagementDoctrine) -> None:
        self.doctrine = doctrine
        self.converged_since = None
        self.hotl_auth_target = None
        self.hotl_auth_until = -1.0
        self.reset_bursts()

    def cycle_doctrine(self) -> EngagementDoctrine:
        order = (EngagementDoctrine.AUTO, EngagementDoctrine.HOTL, EngagementDoctrine.RWS)
        nxt = order[(order.index(self.doctrine) + 1) % len(order)]
        self.set_doctrine(nxt)
        return nxt

    def authorize_hotl(self, target_id: Optional[int], sim_time: float) -> None:
        if target_id is not None:
            self.hotl_auth_target = target_id
            self.hotl_auth_until = sim_time + cfg.HOTL_AUTH_WINDOW_S

    def update(
        self,
        sim_time: float,
        has_track: bool,
        kf_hits: int,
        optical_confirmed: bool,
        solution: Optional[BallisticSolution],
        boresight_err_deg: float,
        ammo_remaining: int,
        is_reloading: bool = False,
        target_id: Optional[int] = None,
        is_swapping_pod: bool = False,
        system_offline: bool = False,
        ciws_active: bool = False,
        target_range_m: float = 20.0,
    ) -> Tuple[FireControlState, bool]:
        if system_offline:
            self.state = FireControlState.SYS_OFFLINE
            self.converged_since = None
            return self.state, False

        if is_reloading:
            self.state = FireControlState.RELOADING
            self.converged_since = None
            return self.state, False

        if self.doctrine == EngagementDoctrine.RWS:
            self.state = FireControlState.MANUAL_RWS if ammo_remaining > 0 else FireControlState.WINCHESTER
            self.converged_since = None
            return self.state, False

        if is_swapping_pod:
            self.state = FireControlState.AMBUSH_SWAP
            self.converged_since = None
            return self.state, False

        if not has_track:
            self.state = FireControlState.SEARCH
            self.converged_since = None
            return self.state, False

        if ammo_remaining <= 0:
            self.state = FireControlState.WINCHESTER
            self.converged_since = None
            return self.state, False

        if solution is None or not solution.valid or not solution.in_envelope:
            self.state = FireControlState.OUT_OF_ENVELOPE
            self.converged_since = None
            return self.state, False

        if not optical_confirmed:
            self.state = FireControlState.RADAR_TRACK
            self.converged_since = None
            return self.state, False

        # Dynamic geometric aim tolerance: inside close range, the 0.58m proximity sphere covers a wider cone
        if ciws_active:
            prox_cone_deg = math.degrees(math.atan2(cfg.PROX_FUZE_RADIUS_M * 0.72, max(target_range_m, 1.0)))
            aim_tol = min(cfg.CIWS_MAX_AIM_TOL_DEG, max(cfg.CIWS_AIM_TOL_DEG, prox_cone_deg))
        else:
            aim_tol = cfg.FIRE_AIM_TOL_DEG

        if kf_hits < cfg.FIRE_MIN_KF_HITS or boresight_err_deg > aim_tol:
            self.state = FireControlState.OPTICAL_LOCK
            self.converged_since = None
            return self.state, False

        if self.converged_since is None:
            self.converged_since = sim_time

        hold_req = 0.0 if ciws_active else cfg.FIRE_HOLD_TIME_S
        if (sim_time - self.converged_since) < hold_req:
            self.state = FireControlState.LEAD_CONVERGED
            return self.state, False

        if not self.weapons_free:
            self.state = FireControlState.LEAD_CONVERGED
            return self.state, False

        if self.doctrine == EngagementDoctrine.HOTL:
            cleared = (
                target_id is not None
                and self.hotl_auth_target == target_id
                and sim_time <= self.hotl_auth_until
            )
            if not cleared:
                self.state = FireControlState.AUTH_REQ
                return self.state, False

        if ciws_active:
            self.state = FireControlState.CIWS_TERMINAL
            return self.state, True

        if target_id is not None and self._burst_target_id is not None and target_id != self._burst_target_id:
            self.reset_bursts()

        if sim_time < self.burst_cooldown_until:
            self.state = FireControlState.BURST_PAUSE
            return self.state, False

        self.state = FireControlState.FIRING
        return self.state, True