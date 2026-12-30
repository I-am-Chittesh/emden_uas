'''
emden controller
'''

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import mujoco

import worldconfig as cfg


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class TurretState:
    active_pod: int          # 1 (+X wing) or 2 (-X wing)
    yaw_rad: float
    p1_rad: float
    p2_rad: float
    yaw_err_deg: float
    pitch_err_deg: float
    boresight_err_deg: float
    on_target: bool


class TurretController:
    """3-DOF turret IK, shortest-arc pod selection, slew-rate limiting, and PD+gravity control."""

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

        # Software pitch limits safely inside STL-verified mechanical stops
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

    def reset(self) -> None:
        self._initialized = False
        self.active_pod = 1

    def get_muzzle_pose(self, pod: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (world_position, unit_boresight_dir) for the given or active pod."""
        p = self.active_pod if pod is None else pod
        sid = self.site_m1 if p == 1 else self.site_m2
        pos = self.data.site_xpos[sid].copy()
        R = self.data.site_xmat[sid].reshape(3, 3)
        fwd = R[:, 2].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        return pos, fwd

    def _select_pod(self, target_az: float, cur_yaw: float, pod_ammo: Optional[dict] = None) -> int:
        """Pick Wing 1 or Wing 2 for shortest yaw slew (respecting remaining ammo and 20 deg hysteresis)."""
        if pod_ammo is not None:
            a1 = pod_ammo.get(1, 0)
            a2 = pod_ammo.get(2, 0)
            if a1 <= 0 and a2 > 0:
                self.active_pod = 2
                return 2
            if a2 <= 0 and a1 > 0:
                self.active_pod = 1
                return 1

        err1 = abs(wrap_angle(target_az - cur_yaw))
        err2 = abs(wrap_angle((target_az - math.pi) - cur_yaw))
        hyst = math.radians(20.0)
        if self.active_pod == 1:
            if err2 + hyst < err1:
                self.active_pod = 2
        else:
            if err1 + hyst < err2:
                self.active_pod = 1
        return self.active_pod

    def _solve_pod_pitch(self, target_pos: np.ndarray, pod: int) -> float:
        """Compute joint pitch angle for pod 1 or pod 2 to point at target_pos."""
        origin = self.data.site_xpos[self.site_m1 if pod == 1 else self.site_m2]
        rel = target_pos - origin
        horiz = math.hypot(float(rel[0]), float(rel[1]))
        elev_des = math.atan2(float(rel[2]), max(horiz, 0.25))

        if pod == 1:
            q_des = elev_des - cfg.WING1_ZERO_ELEV_RAD
            return float(np.clip(q_des, self.p1_min, self.p1_max))
        q_des = elev_des - cfg.WING2_ZERO_ELEV_RAD
        return float(np.clip(q_des, self.p2_min, self.p2_max))

    def step(
        self,
        primary_pos: Optional[np.ndarray],
        secondary_pos: Optional[np.ndarray] = None,
        optical_trim_yaw: float = 0.0,
        optical_trim_pitch: float = 0.0,
        dt: float = cfg.SIM_DT,
        pod_ammo: Optional[dict] = None,
    ) -> TurretState:
        cur_yaw = float(self.data.qpos[self.q_yaw])
        cur_p1 = float(self.data.qpos[self.q_p1])
        cur_p2 = float(self.data.qpos[self.q_p2])

        if not self._initialized:
            self._cmd_yaw = cur_yaw
            self._cmd_p1 = cur_p1
            self._cmd_p2 = cur_p2
            self._initialized = True

        p1_ready = float(np.clip(self.ready_elev_rad - cfg.WING1_ZERO_ELEV_RAD, self.p1_min, self.p1_max))
        p2_ready = float(np.clip(self.ready_elev_rad - cfg.WING2_ZERO_ELEV_RAD, self.p2_min, self.p2_max))

        if primary_pos is None:
            des_yaw = self._cmd_yaw + 0.45 * dt
            des_p1 = p1_ready
            des_p2 = p2_ready
            yaw_err = 0.0
            pitch_err = 0.0
            boresight_err_deg = 180.0
            on_target = False
        else:
            rel_xy = primary_pos[:2]
            target_az = math.atan2(float(rel_xy[1]), float(rel_xy[0]))
            pod = self._select_pod(target_az, cur_yaw, pod_ammo=pod_ammo)

            base_yaw = target_az if pod == 1 else (target_az - math.pi)
            trim_yaw = float(np.clip(optical_trim_yaw, -0.04, 0.04))
            trim_pitch = float(np.clip(optical_trim_pitch, -0.04, 0.04))

            yaw_delta = wrap_angle(base_yaw - cur_yaw) + trim_yaw
            des_yaw = cur_yaw + yaw_delta

            if pod == 1:
                des_p1 = float(np.clip(
                    self._solve_pod_pitch(primary_pos, 1) + trim_pitch,
                    self.p1_min, self.p1_max,
                ))
                des_p2 = p2_ready
                if secondary_pos is not None:
                    az2 = math.atan2(float(secondary_pos[1]), float(secondary_pos[0]))
                    if abs(wrap_angle(az2 - (cur_yaw + math.pi))) < math.radians(22.0):
                        des_p2 = self._solve_pod_pitch(secondary_pos, 2)
                pitch_err = des_p1 - cur_p1
            else:
                des_p2 = float(np.clip(
                    self._solve_pod_pitch(primary_pos, 2) + trim_pitch,
                    self.p2_min, self.p2_max,
                ))
                des_p1 = p1_ready
                if secondary_pos is not None:
                    az2 = math.atan2(float(secondary_pos[1]), float(secondary_pos[0]))
                    if abs(wrap_angle(az2 - cur_yaw)) < math.radians(22.0):
                        des_p1 = self._solve_pod_pitch(secondary_pos, 1)
                pitch_err = des_p2 - cur_p2

            yaw_err = yaw_delta

            # Exact 3D angular error between physical barrel boresight and commanded aim point
            m_pos, m_fwd = self.get_muzzle_pose(pod)
            aim_vec = primary_pos - m_pos
            aim_norm = float(np.linalg.norm(aim_vec))
            if aim_norm > 1e-4:
                cos_err = float(np.clip(np.dot(m_fwd, aim_vec / aim_norm), -1.0, 1.0))
                boresight_err_deg = math.degrees(math.acos(cos_err))
            else:
                boresight_err_deg = 180.0

            on_target = boresight_err_deg <= cfg.FIRE_AIM_TOL_DEG

        # Slew-rate limiter prevents torque spikes during large target handoffs
        max_dy = cfg.MAX_YAW_RATE * dt
        max_dp = cfg.MAX_PITCH_RATE * dt
        self._cmd_yaw += float(np.clip(des_yaw - self._cmd_yaw, -max_dy, max_dy))
        self._cmd_p1 += float(np.clip(des_p1 - self._cmd_p1, -max_dp, max_dp))
        self._cmd_p2 += float(np.clip(des_p2 - self._cmd_p2, -max_dp, max_dp))

        # PD + exact MuJoCo gravity & Coriolis compensation
        u_yaw = (
            cfg.KP_YAW * (self._cmd_yaw - cur_yaw)
            - cfg.KD_YAW * float(self.data.qvel[self.v_yaw])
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

        self.data.ctrl[self.a_yaw] = float(np.clip(u_yaw, -50.0, 50.0))
        self.data.ctrl[self.a_p1] = float(np.clip(u_p1, -30.0, 30.0))
        self.data.ctrl[self.a_p2] = float(np.clip(u_p2, -30.0, 30.0))

        return TurretState(
            active_pod=self.active_pod,
            yaw_rad=cur_yaw,
            p1_rad=cur_p1,
            p2_rad=cur_p2,
            yaw_err_deg=math.degrees(yaw_err),
            pitch_err_deg=math.degrees(pitch_err),
            boresight_err_deg=boresight_err_deg,
            on_target=on_target,
        )