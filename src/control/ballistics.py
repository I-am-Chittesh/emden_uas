'''
ballistics gen for emden
'''
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

import worldconfig as cfg


class FireControlState(Enum):
    SEARCH = "SEARCH"
    RADAR_TRACK = "RADAR TRACK"
    OPTICAL_LOCK = "OPTICAL LOCK"
    LEAD_CONVERGED = "LEAD CONVERGED"
    FIRING = "FIRING"
    OUT_OF_ENVELOPE = "OUT OF ENVELOPE"
    WINCHESTER = "NO AMMO"


@dataclass
class BallisticSolution:
    valid: bool
    in_envelope: bool
    tof_s: float
    intercept_pos: np.ndarray     # 3D point where projectile & drone meet
    aim_pos: np.ndarray           # 3D point barrel aims at (elevated for gravity drop)
    launch_dir: np.ndarray        # unit launch vector
    lead_angle_deg: float
    gravity_drop_m: float
    aim_elev_deg: float
    reason: str = "OK"


class BallisticSolver:
    """Exact gravity-compensated 3D ballistic lead-angle solver."""

    def __init__(
        self,
        muzzle_speed: float = cfg.MUZZLE_SPEED_MPS,
        gravity_z: float = cfg.GRAVITY_Z,
    ):
        self.v0 = float(muzzle_speed)
        self.g = np.array([0.0, 0.0, float(gravity_z)], dtype=np.float64)
        self.min_elev_deg = cfg.POD_MIN_ELEV_DEG
        self.max_elev_deg = cfg.POD_MAX_ELEV_DEG

    def solve(
        self,
        muzzle_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
    ) -> BallisticSolution:
        """Solve ||(r + v*t - 0.5*g*t^2)|| = v0 * t for minimum positive time-of-flight."""
        r = np.asarray(target_pos, dtype=np.float64) - np.asarray(muzzle_pos, dtype=np.float64)
        v = np.asarray(target_vel, dtype=np.float64)
        a = -0.5 * self.g  # +4.905 m/s^2 upward compensation

        dist = float(np.linalg.norm(r))
        if dist < 0.8 or dist > cfg.MAX_INTERCEPT_RANGE_M:
            return BallisticSolution(
                valid=False,
                in_envelope=False,
                tof_s=0.0,
                intercept_pos=target_pos.copy(),
                aim_pos=target_pos.copy(),
                launch_dir=r / max(dist, 1e-6),
                lead_angle_deg=0.0,
                gravity_drop_m=0.0,
                aim_elev_deg=0.0,
                reason="RANGE",
            )

        # Quartic polynomial: ||r + v*t + a*t^2||^2 - (v0*t)^2 = 0
        c4 = float(np.dot(a, a))
        c3 = 2.0 * float(np.dot(v, a))
        c2 = float(np.dot(v, v)) + 2.0 * float(np.dot(r, a)) - (self.v0 * self.v0)
        c1 = 2.0 * float(np.dot(r, v))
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
                intercept_pos=target_pos.copy(),
                aim_pos=target_pos.copy(),
                launch_dir=r / max(dist, 1e-6),
                lead_angle_deg=0.0,
                gravity_drop_m=0.0,
                aim_elev_deg=0.0,
                reason="NO_ROOT",
            )

        t = min(real_pos)

        # Two Newton-Raphson polish iterations for machine precision
        for _ in range(2):
            d = r + v * t + a * (t * t)
            dp = v + 2.0 * a * t
            f_val = float(np.dot(d, d)) - (self.v0 * t) ** 2
            f_der = 2.0 * float(np.dot(d, dp)) - 2.0 * (self.v0 * self.v0) * t
            if abs(f_der) > 1e-9:
                t_next = t - f_val / f_der
                if 1e-3 < t_next <= cfg.MAX_TOF_S:
                    t = t_next

        intercept_pos = np.asarray(target_pos, dtype=np.float64) + v * t
        drop_vec = -0.5 * self.g * (t * t)  # upward vector compensating gravity drop
        aim_pos = intercept_pos + drop_vec
        aim_rel = aim_pos - np.asarray(muzzle_pos, dtype=np.float64)
        aim_norm = float(np.linalg.norm(aim_rel))
        launch_dir = aim_rel / max(aim_norm, 1e-6)

        # Lead angle between raw LOS and ballistic aim vector
        los_dir = r / max(dist, 1e-6)
        cos_lead = float(np.clip(np.dot(los_dir, launch_dir), -1.0, 1.0))
        lead_deg = math.degrees(math.acos(cos_lead))

        horiz = math.hypot(float(launch_dir[0]), float(launch_dir[1]))
        aim_elev_deg = math.degrees(math.atan2(float(launch_dir[2]), max(horiz, 1e-6)))
        in_env = (self.min_elev_deg <= aim_elev_deg <= self.max_elev_deg) and (intercept_pos[2] > 0.35)

        return BallisticSolution(
            valid=True,
            in_envelope=in_env,
            tof_s=t,
            intercept_pos=intercept_pos,
            aim_pos=aim_pos,
            launch_dir=launch_dir,
            lead_angle_deg=lead_deg,
            gravity_drop_m=float(drop_vec[2]),
            aim_elev_deg=aim_elev_deg,
            reason="OK" if in_env else "ELEV_LIMIT",
        )


class FireControlFSM:
    """State machine gating autonomous kinetic engagement."""

    def __init__(self):
        self.state = FireControlState.SEARCH
        self.converged_since: Optional[float] = None
        self.weapons_free: bool = True

    def reset(self) -> None:
        self.state = FireControlState.SEARCH
        self.converged_since = None

    def update(
        self,
        sim_time: float,
        has_track: bool,
        kf_hits: int,
        optical_confirmed: bool,
        solution: Optional[BallisticSolution],
        boresight_err_deg: float,
        ammo_remaining: int,
    ) -> tuple[FireControlState, bool]:
        """Returns (current_state, should_fire_now)."""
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

        if kf_hits < cfg.FIRE_MIN_KF_HITS or boresight_err_deg > cfg.FIRE_AIM_TOL_DEG:
            self.state = FireControlState.OPTICAL_LOCK
            self.converged_since = None
            return self.state, False

        if self.converged_since is None:
            self.converged_since = sim_time

        if (sim_time - self.converged_since) < cfg.FIRE_HOLD_TIME_S:
            self.state = FireControlState.LEAD_CONVERGED
            return self.state, False

        if not self.weapons_free:
            self.state = FireControlState.LEAD_CONVERGED
            return self.state, False

        self.state = FireControlState.FIRING
        return self.state, True