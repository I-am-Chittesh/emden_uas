'''
emden controller
'''
import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import mujoco

import worldconfig as cfg


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class TurretState:
    active_pod: int
    yaw_rad: float
    p1_rad: float
    p2_rad: float
    yaw_err_deg: float
    pitch_err_deg: float
    boresight_err_deg: float
    on_target: bool
    ambush_active: bool = False


class TurretController:
    """3-DOF C-UAS turret controller with velocity feedforward & front-intercept opposite-pod ambush."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        self.j_yaw = model.joint(cfg.YAW_JOINT).id
        self.j_p1 = model.joint(cfg.PITCH1_JOINT).id
        self.j_p2 = model.joint(cfg.PITCH2_JOINT).id

        self.q_yaw, self.v_yaw = int(model.jnt_qposadr[self.j_yaw]), int(model.jnt_dofadr[self.j_yaw])
        self.q_p1, self.v_p1 = int(model.jnt_qposadr[self.j_p1]), int(model.jnt_dofadr[self.j_p1])
        self.q_p2, self.v_p2 = int(model.jnt_qposadr[self.j_p2]), int(model.jnt_dofadr[self.j_p2])

        self.a_yaw = model.actuator(cfg.YAW_ACTUATOR).id
        self.a_p1 = model.actuator(cfg.PITCH1_ACTUATOR).id
        self.a_p2 = model.actuator(cfg.PITCH2_ACTUATOR).id

        self.site_m1 = model.site(cfg.MUZZLE_WING1).id
        self.site_m2 = model.site(cfg.MUZZLE_WING2).id

        m = cfg.LIMIT_MARGIN_RAD
        self.p1_min = float(model.jnt_range[self.j_p1, 0]) + m
        self.p1_max = float(model.jnt_range[self.j_p1, 1]) - m
        self.p2_min = float(model.jnt_range[self.j_p2, 0]) + m
        self.p2_max = float(model.jnt_range[self.j_p2, 1]) - m

        self.ready_elev_rad = math.radians(15.0)
        self.active_pod = 1
        self._initialized = False
        self._cmd_yaw = 0.0
        self._cmd_p1 = 0.0
        self._cmd_p2 = 0.0

        # Front-intercept opposite-pod ambush state
        self.ambush_active = False
        self.ambush_rot_sign = 0.0   # +1 CCW or -1 CW forced head-on sweep
        self.ambush_until = -1.0
        self.last_ambush_t = -1e9

    def reset(self) -> None:
        self._initialized = False
        self.active_pod = 1
        self.ambush_active = False
        self.ambush_rot_sign = 0.0
        self.ambush_until = -1.0
        self.last_ambush_t = -1e9

    def swap_active_pod(self) -> int:
        self.active_pod = 2 if self.active_pod == 1 else 1
        return self.active_pod

    def apply_recoil(self, pod: int) -> None:
        if pod == 1:
            self.data.qvel[self.v_p1] += cfg.RECOIL_PITCH_KICK_RADS
        else:
            self.data.qvel[self.v_p2] += cfg.RECOIL_PITCH_KICK_RADS

    def apply_impact_shock(self, impact_vel: np.ndarray) -> None:
        """Applies a physical recoil jolt to Emden's yaw & pitch pods on direct kamikaze hit."""
        spd = max(float(np.linalg.norm(impact_vel)), 2.0)
        sign = 1.0 if (float(impact_vel[0]) + float(impact_vel[1])) >= 0.0 else -1.0
        self.data.qvel[self.v_yaw] += sign * min(3.8, 0.35 * spd)
        self.data.qvel[self.v_p1] -= 1.6
        self.data.qvel[self.v_p2] -= 1.6

    def get_muzzle_pose(self, pod: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        p = self.active_pod if pod is None else pod
        sid = self.site_m1 if p == 1 else self.site_m2
        pos = self.data.site_xpos[sid].copy()
        R = self.data.site_xmat[sid].reshape(3, 3)
        fwd = R[:, 2].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        return pos, fwd

    def _compute_boresight_err(self, aim_pos: Optional[np.ndarray], pod: int) -> float:
        if aim_pos is None:
            return 180.0
        m_pos, m_fwd = self.get_muzzle_pose(pod)
        aim_vec = aim_pos - m_pos
        aim_norm = float(np.linalg.norm(aim_vec))
        if aim_norm <= 1e-4:
            return 180.0
        cos_err = float(np.clip(np.dot(m_fwd, aim_vec / aim_norm), -1.0, 1.0))
        return math.degrees(math.acos(cos_err))

    def _apply_pd_torques(
        self,
        cur_yaw: float,
        cur_p1: float,
        cur_p2: float,
        ff_yaw_vel: float = 0.0,
    ) -> None:
        u_yaw = (
            cfg.KP_YAW * (self._cmd_yaw - cur_yaw)
            - cfg.KD_YAW * (float(self.data.qvel[self.v_yaw]) - ff_yaw_vel)
            + float(self.data.qfrc_bias[self.v_yaw])
        )
        u_p1 = (
            cfg.KP_PITCH * (self._cmd_p1 - cur_p1)
            - cfg.KD_PITCH * float(self.data.qvel[self.v_p1])
            + float(self.data.qfrc_bias[self.v_p1])
        )
        u_p2 = (
            cfg.KP_PITCH * (self._cmd_p2 - cur_p2)
            - cfg.KD_PITCH * float(self.data.qvel[self.v_p2])
            + float(self.data.qfrc_bias[self.v_p2])
        )
        self.data.ctrl[self.a_yaw] = float(np.clip(u_yaw, -cfg.YAW_TORQUE_LIMIT, cfg.YAW_TORQUE_LIMIT))
        self.data.ctrl[self.a_p1] = float(np.clip(u_p1, -cfg.PITCH_TORQUE_LIMIT, cfg.PITCH_TORQUE_LIMIT))
        self.data.ctrl[self.a_p2] = float(np.clip(u_p2, -cfg.PITCH_TORQUE_LIMIT, cfg.PITCH_TORQUE_LIMIT))

    def _pod_intercept_time(self, pod_az: float, target_az: float, target_omega: float) -> float:
        """Computes exact fastest time-to-intercept (s) accounting for head-on vs tail-chase motion."""
        w_max = cfg.MAX_YAW_RATE
        d_ccw = (target_az - pod_az) % (2.0 * math.pi)
        d_cw = (pod_az - target_az) % (2.0 * math.pi)

        v_ccw = w_max - target_omega
        v_cw = w_max + target_omega
        t_ccw = (d_ccw / v_ccw) if v_ccw > 0.6 else 99.0
        t_cw = (d_cw / v_cw) if v_cw > 0.6 else 99.0
        return min(t_ccw, t_cw)

    def request_ambush_swap(
        self,
        sim_time: float,
        target_omega: float,
        pod_ready: Optional[Dict[int, bool]] = None,
    ) -> bool:
        """
        Triggers an immediate opposite-pod front-intercept ambush sweep against a crossing target.
        Rotates opposite the target's angular velocity so the opposite pod meets it head-on.
        """
        if self.ambush_active or (sim_time - self.last_ambush_t) < cfg.AMBUSH_SWAP_COOLDOWN_S:
            return False
        other = 3 - self.active_pod
        if pod_ready is not None and not pod_ready.get(other, True):
            return False

        self.active_pod = other
        self.ambush_active = True
        # Sweep opposite to target angular motion so the opposite launcher ambushes from the front
        if abs(target_omega) > 0.08:
            self.ambush_rot_sign = -1.0 if target_omega > 0.0 else 1.0
        else:
            self.ambush_rot_sign = 0.0
        self.ambush_until = sim_time + 0.65
        self.last_ambush_t = sim_time
        return True

    def _select_pod(
        self,
        target_az: float,
        cur_yaw: float,
        target_omega: float = 0.0,
        pod_ready: Optional[Dict[int, bool]] = None,
    ) -> int:
        if pod_ready is not None:
            r1 = pod_ready.get(1, True)
            r2 = pod_ready.get(2, True)
            if (not r1) and r2:
                self.active_pod = 2
                self.ambush_active = False
                return 2
            if (not r2) and r1:
                self.active_pod = 1
                self.ambush_active = False
                return 1

        # Hold active pod during an active front-ambush sweep
        if self.ambush_active:
            return self.active_pod

        # Evaluate time-to-intercept (head-on vs tail-chase) for both pods
        tti1 = self._pod_intercept_time(cur_yaw, target_az, target_omega)
        tti2 = self._pod_intercept_time(cur_yaw + math.pi, target_az, target_omega)

        # Penalize tail-chasing behind a fast crossing target so opposite pod grabs front intercept
        d1 = wrap_angle(target_az - cur_yaw)
        d2 = wrap_angle(target_az - (cur_yaw + math.pi))
        if abs(target_omega) >= cfg.AMBUSH_CROSSING_RATE_RADS:
            if d1 * target_omega > 0.0 and abs(d1) > math.radians(28.0):
                tti1 += 0.14
            if d2 * target_omega > 0.0 and abs(d2) > math.radians(28.0):
                tti2 += 0.14

        hyst_s = 0.07
        if self.active_pod == 1:
            if tti2 + hyst_s < tti1:
                self.active_pod = 2
        else:
            if tti1 + hyst_s < tti2:
                self.active_pod = 1
        return self.active_pod

    def _solve_pod_pitch(self, target_pos: np.ndarray, pod: int) -> float:
        origin = self.data.site_xpos[self.site_m1 if pod == 1 else self.site_m2]
        rel = target_pos - origin
        horiz = math.hypot(float(rel[0]), float(rel[1]))
        elev_des = math.atan2(float(rel[2]), max(horiz, 0.25))

        if pod == 1:
            q_des = elev_des - cfg.WING1_ZERO_ELEV_RAD
            return float(np.clip(q_des, self.p1_min, self.p1_max))
        q_des = elev_des - cfg.WING2_ZERO_ELEV_RAD
        return float(np.clip(q_des, self.p2_min, self.p2_max))

    def step_offline(self) -> TurretState:
        """Cuts all servo torques when Emden is destroyed (0% HP)."""
        self.data.ctrl[self.a_yaw] = 0.0
        self.data.ctrl[self.a_p1] = 0.0
        self.data.ctrl[self.a_p2] = 0.0
        self.ambush_active = False
        return TurretState(
            active_pod=self.active_pod,
            yaw_rad=float(self.data.qpos[self.q_yaw]),
            p1_rad=float(self.data.qpos[self.q_p1]),
            p2_rad=float(self.data.qpos[self.q_p2]),
            yaw_err_deg=180.0,
            pitch_err_deg=180.0,
            boresight_err_deg=180.0,
            on_target=False,
            ambush_active=False,
        )

    def step_manual(
        self,
        yaw_cmd: float,
        pitch_cmd: float,
        fast: bool = False,
        dt: float = cfg.SIM_DT,
        pod_ready: Optional[Dict[int, bool]] = None,
        pod_reloading: Optional[Dict[int, bool]] = None,
        ref_aim_pos: Optional[np.ndarray] = None,
    ) -> TurretState:
        self.ambush_active = False
        cur_yaw = float(self.data.qpos[self.q_yaw])
        cur_p1 = float(self.data.qpos[self.q_p1])
        cur_p2 = float(self.data.qpos[self.q_p2])

        if not self._initialized:
            self._cmd_yaw = cur_yaw
            self._cmd_p1 = cur_p1
            self._cmd_p2 = cur_p2
            self._initialized = True

        if pod_ready is not None:
            if (not pod_ready.get(self.active_pod, True)) and pod_ready.get(3 - self.active_pod, False):
                self.active_pod = 3 - self.active_pod

        mult = 1.8 if fast else 1.0
        self._cmd_yaw += yaw_cmd * cfg.RWS_YAW_SPEED_RADS * mult * dt

        p1_reload_q = float(np.clip(math.radians(-12.0) - cfg.WING1_ZERO_ELEV_RAD, self.p1_min, self.p1_max))
        p2_reload_q = float(np.clip(math.radians(-12.0) - cfg.WING2_ZERO_ELEV_RAD, self.p2_min, self.p2_max))
        r1_busy = bool(pod_reloading and pod_reloading.get(1, False))
        r2_busy = bool(pod_reloading and pod_reloading.get(2, False))

        dp = pitch_cmd * cfg.RWS_PITCH_SPEED_RADS * mult * dt
        if self.active_pod == 1:
            if r1_busy:
                self._cmd_p1 += float(np.clip(p1_reload_q - self._cmd_p1, -cfg.MAX_PITCH_RATE * dt, cfg.MAX_PITCH_RATE * dt))
            else:
                self._cmd_p1 = float(np.clip(self._cmd_p1 + dp, self.p1_min, self.p1_max))
            if r2_busy:
                self._cmd_p2 += float(np.clip(p2_reload_q - self._cmd_p2, -cfg.MAX_PITCH_RATE * dt, cfg.MAX_PITCH_RATE * dt))
        else:
            if r2_busy:
                self._cmd_p2 += float(np.clip(p2_reload_q - self._cmd_p2, -cfg.MAX_PITCH_RATE * dt, cfg.MAX_PITCH_RATE * dt))
            else:
                self._cmd_p2 = float(np.clip(self._cmd_p2 + dp, self.p2_min, self.p2_max))
            if r1_busy:
                self._cmd_p1 += float(np.clip(p1_reload_q - self._cmd_p1, -cfg.MAX_PITCH_RATE * dt, cfg.MAX_PITCH_RATE * dt))

        self._apply_pd_torques(cur_yaw, cur_p1, cur_p2, ff_yaw_vel=0.0)

        bs_err = self._compute_boresight_err(ref_aim_pos, self.active_pod)
        return TurretState(
            active_pod=self.active_pod,
            yaw_rad=cur_yaw,
            p1_rad=cur_p1,
            p2_rad=cur_p2,
            yaw_err_deg=0.0,
            pitch_err_deg=0.0,
            boresight_err_deg=bs_err,
            on_target=(bs_err <= cfg.FIRE_AIM_TOL_DEG),
            ambush_active=False,
        )

    def step(
        self,
        primary_pos: Optional[np.ndarray],
        secondary_pos: Optional[np.ndarray] = None,
        optical_trim_yaw: float = 0.0,
        optical_trim_pitch: float = 0.0,
        dt: float = cfg.SIM_DT,
        pod_ready: Optional[Dict[int, bool]] = None,
        pod_reloading: Optional[Dict[int, bool]] = None,
        primary_vel: Optional[np.ndarray] = None,
        sim_time: float = 0.0,
    ) -> TurretState:
        cur_yaw = float(self.data.qpos[self.q_yaw])
        cur_p1 = float(self.data.qpos[self.q_p1])
        cur_p2 = float(self.data.qpos[self.q_p2])

        if not self._initialized:
            self._cmd_yaw = cur_yaw
            self._cmd_p1 = cur_p1
            self._cmd_p2 = cur_p2
            self._initialized = True

        p1_ready_q = float(np.clip(self.ready_elev_rad - cfg.WING1_ZERO_ELEV_RAD, self.p1_min, self.p1_max))
        p2_ready_q = float(np.clip(self.ready_elev_rad - cfg.WING2_ZERO_ELEV_RAD, self.p2_min, self.p2_max))
        p1_reload_q = float(np.clip(math.radians(-12.0) - cfg.WING1_ZERO_ELEV_RAD, self.p1_min, self.p1_max))
        p2_reload_q = float(np.clip(math.radians(-12.0) - cfg.WING2_ZERO_ELEV_RAD, self.p2_min, self.p2_max))

        r1_busy = bool(pod_reloading and pod_reloading.get(1, False))
        r2_busy = bool(pod_reloading and pod_reloading.get(2, False))
        ff_yaw_vel = 0.0

        if primary_pos is None:
            self.ambush_active = False
            des_yaw = self._cmd_yaw + 0.85 * dt
            des_p1 = p1_reload_q if r1_busy else p1_ready_q
            des_p2 = p2_reload_q if r2_busy else p2_ready_q
            yaw_err = 0.0
            pitch_err = 0.0
            boresight_err_deg = 180.0
            on_target = False
        else:
            px, py = float(primary_pos[0]), float(primary_pos[1])
            target_az = math.atan2(py, px)
            target_omega = 0.0
            if primary_vel is not None:
                r2_xy = max(px * px + py * py, 0.5)
                target_omega = float((px * float(primary_vel[1]) - py * float(primary_vel[0])) / r2_xy)

            pod = self._select_pod(target_az, cur_yaw, target_omega=target_omega, pod_ready=pod_ready)

            base_yaw = target_az if pod == 1 else (target_az - math.pi)
            trim_yaw = float(np.clip(optical_trim_yaw, -0.04, 0.04))
            trim_pitch = float(np.clip(optical_trim_pitch, -0.04, 0.04))

            yaw_delta = wrap_angle(base_yaw - cur_yaw) + trim_yaw

            # During front-ambush sweep, guarantee rotation goes head-on against target motion
            if self.ambush_active:
                if abs(yaw_delta) < math.radians(12.0) or sim_time >= self.ambush_until:
                    self.ambush_active = False
                elif self.ambush_rot_sign != 0.0 and abs(yaw_delta) > math.radians(40.0):
                    if self.ambush_rot_sign > 0.0 and yaw_delta < 0.0:
                        yaw_delta += 2.0 * math.pi
                    elif self.ambush_rot_sign < 0.0 and yaw_delta > 0.0:
                        yaw_delta -= 2.0 * math.pi

            des_yaw = cur_yaw + yaw_delta

            if pod == 1:
                des_p1 = (
                    p1_reload_q
                    if r1_busy
                    else float(np.clip(self._solve_pod_pitch(primary_pos, 1) + trim_pitch, self.p1_min, self.p1_max))
                )
                des_p2 = p2_reload_q if r2_busy else p2_ready_q
                if (not r2_busy) and secondary_pos is not None:
                    az2 = math.atan2(float(secondary_pos[1]), float(secondary_pos[0]))
                    if abs(wrap_angle(az2 - (cur_yaw + math.pi))) < math.radians(24.0):
                        des_p2 = self._solve_pod_pitch(secondary_pos, 2)
                pitch_err = des_p1 - cur_p1
            else:
                des_p2 = (
                    p2_reload_q
                    if r2_busy
                    else float(np.clip(self._solve_pod_pitch(primary_pos, 2) + trim_pitch, self.p2_min, self.p2_max))
                )
                des_p1 = p1_reload_q if r1_busy else p1_ready_q
                if (not r1_busy) and secondary_pos is not None:
                    az2 = math.atan2(float(secondary_pos[1]), float(secondary_pos[0]))
                    if abs(wrap_angle(az2 - cur_yaw)) < math.radians(24.0):
                        des_p1 = self._solve_pod_pitch(secondary_pos, 1)
                pitch_err = des_p2 - cur_p2

            yaw_err = yaw_delta
            boresight_err_deg = self._compute_boresight_err(primary_pos, pod)
            on_target = (boresight_err_deg <= cfg.FIRE_AIM_TOL_DEG) and (not self.ambush_active)

            # Velocity feedforward eliminates steady-state lag on orbiting/curving drones
            if (not self.ambush_active) and boresight_err_deg < 22.0:
                ff_yaw_vel = float(np.clip(target_omega, -cfg.MAX_YAW_RATE * 0.85, cfg.MAX_YAW_RATE * 0.85))

        max_dy = cfg.MAX_YAW_RATE * dt
        max_dp = cfg.MAX_PITCH_RATE * dt
        self._cmd_yaw += float(np.clip(des_yaw - self._cmd_yaw, -max_dy, max_dy))
        self._cmd_p1 += float(np.clip(des_p1 - self._cmd_p1, -max_dp, max_dp))
        self._cmd_p2 += float(np.clip(des_p2 - self._cmd_p2, -max_dp, max_dp))

        self._apply_pd_torques(cur_yaw, cur_p1, cur_p2, ff_yaw_vel=ff_yaw_vel)

        return TurretState(
            active_pod=self.active_pod,
            yaw_rad=cur_yaw,
            p1_rad=cur_p1,
            p2_rad=cur_p2,
            yaw_err_deg=math.degrees(yaw_err),
            pitch_err_deg=math.degrees(pitch_err),
            boresight_err_deg=boresight_err_deg,
            on_target=on_target,
            ambush_active=self.ambush_active,
        )