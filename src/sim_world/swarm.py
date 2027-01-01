'''
drone swarm controller
'''
import os
import sys
import math
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import mujoco

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class DroneState(Enum):
    STANDBY = 0
    ACTIVE = 1
    NEUTRALIZED = 2
    BREACHED = 3


class FlightPattern(Enum):
    ORBIT = "orbit"
    INBOUND = "inbound"
    WEAVE = "weave"
    MANUAL_FPV = "manual_fpv"
    RL_ADVERSARY = "rl_adversary"


@dataclass
class DroneSlot:
    drone_id: int
    body_id: int
    qpos_adr: int
    qvel_adr: int
    mass: float
    state: DroneState = DroneState.STANDBY
    pattern: FlightPattern = FlightPattern.ORBIT
    spawn_time: float = 0.0
    loop_inbound: bool = True
    radius: float = 10.0
    altitude: float = 3.2
    speed: float = 4.5
    phase: float = 0.0
    direction: float = 1.0
    start_pos: np.ndarray = None
    target_pos: np.ndarray = None
    weave_amp: float = 1.8
    weave_freq: float = 1.1


@dataclass
class ImpactEvent:
    drone_id: int
    impact_pos: np.ndarray
    impact_vel: np.ndarray
    pattern: FlightPattern
    damage: int


@dataclass
class FPVTelemetry:
    active: bool
    neutralized: bool
    breached: bool
    pos: np.ndarray
    speed_mps: float
    alt_m: float
    dist_to_turret_m: float
    heading_deg: float
    boosting: bool


def _build_rl_obs(
    drone_pos: np.ndarray,
    drone_vel: np.ndarray,
    muzzle_pos: np.ndarray,
    muzzle_fwd: np.ndarray,
    turret_yaw_vel: float,
    wind_vec: np.ndarray,
    active_proj_positions: List[np.ndarray],
    active_proj_velocities: List[np.ndarray],
    ammo_frac: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 18-D radial/tangential observation matching phy_ai/rlenv.py."""
    rx, ry = float(drone_pos[0]), float(drone_pos[1])
    r_horiz = math.hypot(rx, ry)
    if r_horiz > 1e-5:
        e_r = np.array([rx / r_horiz, ry / r_horiz, 0.0], dtype=np.float64)
    else:
        e_r = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_t = np.array([-e_r[1], e_r[0], 0.0], dtype=np.float64)

    v_r = float(np.dot(drone_vel, e_r))
    v_t = float(np.dot(drone_vel, e_t))
    v_z = float(drone_vel[2])

    b_r = float(np.dot(muzzle_fwd, e_r))
    b_t = float(np.dot(muzzle_fwd, e_t))
    b_z = float(muzzle_fwd[2])

    to_drone = drone_pos - muzzle_pos
    to_norm = max(float(np.linalg.norm(to_drone)), 1e-5)
    aim_threat = float(np.clip(np.dot(muzzle_fwd, to_drone / to_norm), -1.0, 1.0))

    w_r = float(np.dot(wind_vec, e_r))
    w_t = float(np.dot(wind_vec, e_t))

    has_inc = 0.0
    pr_r, pr_t, pr_z, p_close = 0.0, 0.0, 0.0, 0.0
    best_dist = 18.0
    for p_pos, p_vel in zip(active_proj_positions, active_proj_velocities):
        rel = p_pos - drone_pos
        d = float(np.linalg.norm(rel))
        if d < best_dist:
            best_dist = d
            has_inc = 1.0
            pr_r = float(np.dot(rel, e_r))
            pr_t = float(np.dot(rel, e_t))
            pr_z = float(rel[2])
            p_close = float(np.dot(p_vel - drone_vel, -rel / max(d, 1e-4)))

    obs = np.array(
        [
            np.clip(r_horiz / cfg.ARENA_RADIUS_M, 0.0, 1.5),
            np.clip(float(drone_pos[2]) / 8.0, 0.0, 1.5),
            np.clip(v_r / 15.0, -1.5, 1.5),
            np.clip(v_t / 15.0, -1.5, 1.5),
            np.clip(v_z / 6.0, -1.5, 1.5),
            b_r,
            b_t,
            b_z,
            aim_threat,
            np.clip(turret_yaw_vel / 8.0, -1.5, 1.5),
            np.clip(w_r / 25.0, -1.5, 1.5),
            np.clip(w_t / 25.0, -1.5, 1.5),
            has_inc,
            np.clip(pr_r / 15.0, -1.5, 1.5),
            np.clip(pr_t / 15.0, -1.5, 1.5),
            np.clip(pr_z / 6.0, -1.5, 1.5),
            np.clip(p_close / 70.0, -1.5, 1.5),
            np.clip(ammo_frac, 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    return obs, e_r, e_t


def _rl_action_to_vel(
    action: np.ndarray,
    e_r: np.ndarray,
    e_t: np.ndarray,
    drone_pos: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Maps policy output to committed inward-attacking kamikaze velocity."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    # Force inward commitment: radial speed in [-14.5, -2.5] m/s (cannot retreat out of arena)
    vr = -2.5 - 0.5 * (1.0 - a[0]) * (cfg.RL_MAX_SPEED_MPS - 2.5)
    vt = a[1] * (cfg.RL_MAX_SPEED_MPS * 0.85)
    vz = a[2] * cfg.RL_MAX_VERT_MPS

    # Terminal dive guidance inside 4.0m so attacker slams into Emden's 0.35m chassis
    if drone_pos is not None:
        r_h = math.hypot(float(drone_pos[0]), float(drone_pos[1]))
        if r_h < 4.0:
            z_err = float(cfg.EMDEN_IMPACT_CENTER[2]) - float(drone_pos[2])
            vz = float(np.clip(vz + 1.8 * z_err, -cfg.RL_MAX_VERT_MPS, cfg.RL_MAX_VERT_MPS))

    v_world = vr * e_r + vt * e_t + np.array([0.0, 0.0, vz], dtype=np.float64)
    h_spd = math.hypot(float(v_world[0]), float(v_world[1]))
    if h_spd > cfg.RL_MAX_SPEED_MPS:
        scale = cfg.RL_MAX_SPEED_MPS / h_spd
        v_world[0] *= scale
        v_world[1] *= scale
    return v_world


class DroneSwarm:
    """Manages Skydio X2 kamikaze divers, orbiters, Red-Team FPV, and PPO RL Boss."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int = 7):
        self.model = model
        self.data = data
        self.gravity = model.opt.gravity.copy()
        self.rng = np.random.default_rng(seed)
        self.slots: Dict[int, DroneSlot] = {}
        self.last_impacts: List[ImpactEvent] = []

        self.fpv_heading_rad: float = math.pi
        self.fpv_cmd_vel = np.zeros(3, dtype=np.float64)
        self.fpv_boosting: bool = False

        self.rl_session = None
        self.rl_input_name: Optional[str] = None
        self.rl_boss_id: Optional[int] = None
        self.rl_cmd_vel = np.zeros(3, dtype=np.float64)

        for i in range(cfg.MAX_DRONES):
            body_name = f"{cfg.DRONE_BODY_PREFIX}{i}"
            joint_name = f"{body_name}_joint"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if bid < 0 or jid < 0:
                continue

            self.slots[i] = DroneSlot(
                drone_id=i,
                body_id=bid,
                qpos_adr=int(model.jnt_qposadr[jid]),
                qvel_adr=int(model.jnt_dofadr[jid]),
                mass=float(model.body_mass[bid]),
                start_pos=np.zeros(3, dtype=np.float64),
                target_pos=cfg.EMDEN_IMPACT_CENTER.copy(),
            )

        self.reset_all()

    def _teleport(
        self,
        slot: DroneSlot,
        pos: np.ndarray,
        vel: Optional[np.ndarray] = None,
        yaw_rad: float = 0.0,
    ) -> None:
        qa, va = slot.qpos_adr, slot.qvel_adr
        self.data.qpos[qa : qa + 3] = pos
        self.data.qpos[qa + 3 : qa + 7] = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
        self.data.qvel[va : va + 6] = 0.0
        if vel is not None:
            self.data.qvel[va : va + 3] = vel
        self.data.xfrc_applied[slot.body_id, :] = 0.0

    def park(self, drone_id: int) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.STANDBY
        if self.rl_boss_id == drone_id:
            self.rl_boss_id = None
        px = cfg.DRONE_STANDBY_XY[0] + 2.0 * drone_id
        py = cfg.DRONE_STANDBY_XY[1]
        self._teleport(slot, np.array([px, py, cfg.DRONE_STANDBY_Z], dtype=np.float64))

    def reset_all(self, preserve_fpv: bool = False, preserve_rl: bool = False) -> None:
        self.last_impacts.clear()
        for did in self.slots:
            if preserve_fpv and did == cfg.FPV_DRONE_ID and self.is_fpv_active():
                continue
            if preserve_rl and did == self.rl_boss_id and self.is_rl_boss_active():
                continue
            self.park(did)
        mujoco.mj_forward(self.model, self.data)

    # ---------------- Stage 4B: Trained PPO Red-Team Boss ----------------

    def load_rl_policy(self, model_path: str = cfg.RL_RED_ONNX_PATH) -> bool:
        if ort is None or not os.path.exists(model_path):
            self.rl_session = None
            return False
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        self.rl_session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.rl_input_name = self.rl_session.get_inputs()[0].name
        return True

    def is_rl_boss_active(self) -> bool:
        if self.rl_boss_id is None:
            return False
        slot = self.slots.get(self.rl_boss_id)
        return bool(
            slot is not None
            and slot.pattern == FlightPattern.RL_ADVERSARY
            and slot.state == DroneState.ACTIVE
        )

    def spawn_rl_boss(
        self,
        azimuth_rad: Optional[float] = None,
        start_range: float = 17.5,
        altitude: float = 3.6,
        reserve_fpv: bool = False,
    ) -> Optional[int]:
        if self.rl_session is None and not self.load_rl_policy():
            return None

        did = None
        if self.rl_boss_id is not None and not (reserve_fpv and self.rl_boss_id == cfg.FPV_DRONE_ID):
            did = self.rl_boss_id
        else:
            for cand in (4, 3, 2, 1, 0, 5):
                if cand not in self.slots:
                    continue
                if reserve_fpv and cand == cfg.FPV_DRONE_ID:
                    continue
                if self.slots[cand].state != DroneState.ACTIVE:
                    did = cand
                    break
            if did is None:
                did = 4 if (4 in self.slots) else 0

        az = float(self.rng.uniform(0.0, 2.0 * math.pi)) if azimuth_rad is None else float(azimuth_rad)
        slot = self.slots[did]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.RL_ADVERSARY
        slot.spawn_time = float(self.data.time)
        slot.loop_inbound = False

        pos = np.array(
            [start_range * math.cos(az), start_range * math.sin(az), altitude],
            dtype=np.float64,
        )
        yaw_in = math.atan2(-pos[1], -pos[0])
        self.rl_boss_id = did
        self.rl_cmd_vel = np.zeros(3, dtype=np.float64)
        self._teleport(slot, pos, vel=np.zeros(3, dtype=np.float64), yaw_rad=yaw_in)
        mujoco.mj_forward(self.model, self.data)
        return did

    def step_rl_boss_policy(
        self,
        muzzle_pos: np.ndarray,
        muzzle_fwd: np.ndarray,
        turret_yaw_vel: float,
        wind_vec: np.ndarray,
        active_proj_positions: List[np.ndarray],
        active_proj_velocities: List[np.ndarray],
        ammo_frac: float,
    ) -> None:
        if not self.is_rl_boss_active() or self.rl_session is None:
            return
        slot = self.slots[self.rl_boss_id]
        d_pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
        d_vel = self.data.qvel[slot.qvel_adr : slot.qvel_adr + 3]

        obs, e_r, e_t = _build_rl_obs(
            d_pos, d_vel, muzzle_pos, muzzle_fwd, turret_yaw_vel,
            wind_vec, active_proj_positions, active_proj_velocities, ammo_frac,
        )
        act = self.rl_session.run(None, {self.rl_input_name: obs[None, :]})[0][0]
        self.rl_cmd_vel = _rl_action_to_vel(act, e_r, e_t, drone_pos=d_pos)

    # ---------------- Manual Red-Team FPV Pilot ----------------

    def is_fpv_active(self) -> bool:
        slot = self.slots.get(cfg.FPV_DRONE_ID)
        return bool(slot is not None and slot.pattern == FlightPattern.MANUAL_FPV and slot.state == DroneState.ACTIVE)

    def spawn_fpv_pilot(
        self,
        azimuth_rad: float = 0.35,
        start_range: float = 16.5,
        altitude: float = 3.8,
    ) -> int:
        did = cfg.FPV_DRONE_ID
        slot = self.slots[did]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.MANUAL_FPV
        slot.spawn_time = float(self.data.time)
        slot.loop_inbound = False

        pos = np.array(
            [start_range * math.cos(azimuth_rad), start_range * math.sin(azimuth_rad), altitude],
            dtype=np.float64,
        )
        self.fpv_heading_rad = math.atan2(-pos[1], -pos[0])
        self.fpv_cmd_vel = np.zeros(3, dtype=np.float64)
        self.fpv_boosting = False

        self._teleport(slot, pos, vel=np.zeros(3, dtype=np.float64), yaw_rad=self.fpv_heading_rad)
        mujoco.mj_forward(self.model, self.data)
        return did

    def set_fpv_controls(
        self,
        fwd: float,
        strafe: float,
        climb: float,
        yaw_rate: float,
        boost: bool,
        dt: float,
    ) -> None:
        if not self.is_fpv_active():
            self.fpv_cmd_vel[:] = 0.0
            self.fpv_boosting = False
            return

        self.fpv_heading_rad += yaw_rate * cfg.FPV_YAW_RATE_RADS * dt
        self.fpv_boosting = boost
        max_spd = cfg.FPV_BOOST_SPEED_MPS if boost else cfg.FPV_MAX_SPEED_MPS

        ch, sh = math.cos(self.fpv_heading_rad), math.sin(self.fpv_heading_rad)
        vx = fwd * ch - strafe * sh
        vy = fwd * sh + strafe * ch
        h_mag = math.hypot(vx, vy)
        if h_mag > 1.0:
            vx /= h_mag
            vy /= h_mag

        self.fpv_cmd_vel[0] = vx * max_spd
        self.fpv_cmd_vel[1] = vy * max_spd
        self.fpv_cmd_vel[2] = climb * cfg.FPV_VERT_SPEED_MPS

    def get_fpv_telemetry(self) -> FPVTelemetry:
        slot = self.slots[cfg.FPV_DRONE_ID]
        pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3].copy()
        vel = self.data.qvel[slot.qvel_adr : slot.qvel_adr + 3].copy()
        return FPVTelemetry(
            active=(slot.pattern == FlightPattern.MANUAL_FPV and slot.state == DroneState.ACTIVE),
            neutralized=(slot.pattern == FlightPattern.MANUAL_FPV and slot.state == DroneState.NEUTRALIZED),
            breached=(slot.pattern == FlightPattern.MANUAL_FPV and slot.state == DroneState.BREACHED),
            pos=pos,
            speed_mps=float(np.linalg.norm(vel)),
            alt_m=float(pos[2]),
            dist_to_turret_m=float(np.linalg.norm(pos - cfg.EMDEN_IMPACT_CENTER)),
            heading_deg=math.degrees(self.fpv_heading_rad) % 360.0,
            boosting=self.fpv_boosting,
        )

    # ---------------- Scripted Swarm & Click-to-Spawn ----------------

    def spawn_orbit(
        self,
        drone_id: int,
        radius: float = 9.5,
        altitude: float = 3.0,
        speed: float = 4.5,
        phase: float = 0.0,
        direction: float = 1.0,
    ) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.ORBIT
        slot.spawn_time = float(self.data.time)
        slot.loop_inbound = True
        slot.radius = radius
        slot.altitude = altitude
        slot.speed = speed
        slot.phase = phase
        slot.direction = direction

        p0, v0 = self._desired_kinematics(slot, slot.spawn_time)
        self._teleport(slot, p0, v0)
        mujoco.mj_forward(self.model, self.data)

    def spawn_inbound(
        self,
        drone_id: int,
        azimuth_rad: float = 0.0,
        start_range: float = 16.0,
        altitude: float = 3.8,
        speed: float = 4.8,
        weave_amp: float = 0.0,
        weave_freq: float = 1.1,
        loop_inbound: bool = False,
    ) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.WEAVE if weave_amp > 0.05 else FlightPattern.INBOUND
        slot.spawn_time = float(self.data.time)
        slot.loop_inbound = loop_inbound
        slot.altitude = altitude
        slot.speed = speed
        slot.weave_amp = weave_amp
        slot.weave_freq = weave_freq
        slot.start_pos = np.array(
            [start_range * math.cos(azimuth_rad), start_range * math.sin(azimuth_rad), altitude],
            dtype=np.float64,
        )
        # Aim directly into Emden's 3D chassis for true kamikaze terminal dives
        slot.target_pos = cfg.EMDEN_IMPACT_CENTER.copy()

        p0, v0 = self._desired_kinematics(slot, slot.spawn_time)
        self._teleport(slot, p0, v0)
        mujoco.mj_forward(self.model, self.data)

    def spawn_at_xy(
        self,
        world_x: float,
        world_y: float,
        pattern_name: str = "WEAVE",
        reserve_fpv: bool = False,
    ) -> Optional[int]:
        candidates = [
            did for did, s in self.slots.items()
            if s.state != DroneState.ACTIVE and (not (reserve_fpv and did == cfg.FPV_DRONE_ID))
        ]
        if not candidates:
            return None

        did = candidates[0]
        rng_m = max(5.5, min(cfg.ARENA_RADIUS_M, math.hypot(world_x, world_y)))
        az = math.atan2(world_y, world_x)
        alt = float(np.clip(rng_m * 0.24, 2.2, 4.8))

        p_up = pattern_name.upper()
        if p_up == "ORBIT":
            self.spawn_orbit(did, radius=rng_m, altitude=alt, speed=4.8, phase=az, direction=1.0)
        elif p_up == "INBOUND":
            self.spawn_inbound(
                did, azimuth_rad=az, start_range=rng_m, altitude=alt,
                speed=5.5, weave_amp=0.0, loop_inbound=False,
            )
        else:
            self.spawn_inbound(
                did, azimuth_rad=az, start_range=rng_m, altitude=alt,
                speed=5.0, weave_amp=1.7, weave_freq=1.2, loop_inbound=False,
            )
        return did

    def spawn_demo_wave(self) -> None:
        self.reset_all()
        self.spawn_orbit(0, radius=9.5, altitude=3.0, speed=4.2, phase=0.2, direction=1.0)
        self.spawn_orbit(1, radius=12.5, altitude=3.8, speed=4.6, phase=math.pi + 0.4, direction=-1.0)
        self.spawn_inbound(
            2, azimuth_rad=0.65, start_range=17.0, altitude=4.0, speed=3.8,
            weave_amp=1.8, weave_freq=1.1, loop_inbound=True,
        )

    def spawn_combat_wave(self, wave_num: int = 1, reserve_fpv: bool = False) -> int:
        self.reset_all(preserve_fpv=reserve_fpv)
        max_ai = (cfg.MAX_DRONES - 1) if reserve_fpv else cfg.MAX_DRONES

        if wave_num == 1:
            self.spawn_inbound(
                0, azimuth_rad=0.45, start_range=16.0, altitude=3.6, speed=4.6,
                weave_amp=1.4, weave_freq=1.1, loop_inbound=False,
            )
            self.spawn_orbit(1, radius=9.0, altitude=2.8, speed=4.8, phase=2.4, direction=1.0)
            self.spawn_inbound(
                2, azimuth_rad=-1.85, start_range=18.0, altitude=4.2, speed=5.0,
                weave_amp=1.6, weave_freq=1.2, loop_inbound=False,
            )
            self.spawn_orbit(3, radius=12.0, altitude=3.6, speed=5.2, phase=-0.7, direction=-1.0)
            return 4

        if wave_num == 2:
            self.spawn_inbound(
                0, azimuth_rad=0.1, start_range=15.5, altitude=3.5, speed=5.2,
                weave_amp=1.6, weave_freq=1.2, loop_inbound=False,
            )
            self.spawn_inbound(
                1, azimuth_rad=2.1, start_range=17.0, altitude=4.0, speed=5.4,
                weave_amp=1.8, weave_freq=1.3, loop_inbound=False,
            )
            self.spawn_inbound(
                2, azimuth_rad=-1.2, start_range=18.5, altitude=4.4, speed=5.2,
                weave_amp=1.5, weave_freq=1.1, loop_inbound=False,
            )
            self.spawn_orbit(3, radius=8.5, altitude=2.7, speed=5.4, phase=1.1, direction=1.0)
            self.spawn_orbit(4, radius=11.5, altitude=3.5, speed=5.6, phase=-2.4, direction=-1.0)
            return 5

        count = max_ai
        base_az = float(self.rng.uniform(0.0, 2.0 * math.pi))
        for i in range(count):
            az = base_az + i * (2.0 * math.pi / count) + float(self.rng.uniform(-0.22, 0.22))
            if i % 3 != 2:
                rng_m = float(self.rng.uniform(14.5, 19.0))
                alt = float(self.rng.uniform(3.0, 4.6))
                spd = min(7.0, float(self.rng.uniform(5.0, 6.0)) + 0.25 * wave_num)
                weave = float(self.rng.uniform(1.2, 2.1))
                self.spawn_inbound(
                    i, azimuth_rad=az, start_range=rng_m, altitude=alt,
                    speed=spd, weave_amp=weave, weave_freq=1.25, loop_inbound=False,
                )
            else:
                rad = float(self.rng.uniform(8.0, 13.0))
                alt = float(self.rng.uniform(2.4, min(4.2, rad * 0.34)))
                spd = float(self.rng.uniform(5.0, 6.4))
                direction = 1.0 if (i % 2 == 0) else -1.0
                self.spawn_orbit(i, radius=rad, altitude=alt, speed=spd, phase=az, direction=direction)
        return count

    def neutralize(self, drone_id: int, impulse: Optional[np.ndarray] = None) -> None:
        if drone_id not in self.slots:
            return
        slot = self.slots[drone_id]
        slot.state = DroneState.NEUTRALIZED
        self.data.xfrc_applied[slot.body_id, :] = 0.0
        if impulse is not None:
            va = slot.qvel_adr
            self.data.qvel[va : va + 3] += impulse / max(slot.mass, 0.1)
            self.data.qvel[va + 3 : va + 6] += np.array([11.0, -9.0, 7.0])

    def _desired_kinematics(self, slot: DroneSlot, sim_time: float) -> Tuple[np.ndarray, np.ndarray]:
        dt = max(0.0, sim_time - slot.spawn_time)

        if slot.pattern == FlightPattern.ORBIT:
            omega = slot.direction * (slot.speed / max(slot.radius, 1.0))
            ang = slot.phase + omega * dt
            z_bob = 0.45 * math.sin(1.1 * dt + slot.phase)
            vz_bob = 0.45 * 1.1 * math.cos(1.1 * dt + slot.phase)
            pos = np.array([
                slot.radius * math.cos(ang),
                slot.radius * math.sin(ang),
                slot.altitude + z_bob,
            ], dtype=np.float64)
            vel = np.array([
                -slot.radius * omega * math.sin(ang),
                slot.radius * omega * math.cos(ang),
                vz_bob,
            ], dtype=np.float64)
            return pos, vel

        delta = slot.target_pos - slot.start_pos
        total_dist = float(np.linalg.norm(delta))
        fwd = delta / max(total_dist, 1e-6)
        side = np.array([-fwd[1], fwd[0], 0.0], dtype=np.float64)
        side_norm = float(np.linalg.norm(side))
        if side_norm > 1e-6:
            side /= side_norm

        if slot.loop_inbound:
            max_travel = max(2.0, total_dist - 4.0)
            traveled = (slot.speed * dt) % max_travel
        else:
            traveled = min(slot.speed * dt, total_dist)

        base_pos = slot.start_pos + fwd * traveled
        base_vel = fwd * slot.speed

        if slot.pattern == FlightPattern.WEAVE:
            # Taper weave smoothly to 0 in the final 3.2m for a committed terminal dive into Emden
            rem_dist = max(0.0, total_dist - traveled)
            rem_frac = float(np.clip((rem_dist - 2.2) / max(total_dist - 2.2, 1.0), 0.0, 1.0))
            amp = slot.weave_amp * rem_frac
            w = slot.weave_freq
            lat_off = amp * math.sin(w * dt)
            lat_vel = amp * w * math.cos(w * dt)
            z_off = 0.40 * rem_frac * math.sin(1.3 * w * dt)
            z_vel = 0.40 * rem_frac * 1.3 * w * math.cos(1.3 * w * dt)
            pos = base_pos + side * lat_off + np.array([0.0, 0.0, z_off])
            vel = base_vel + side * lat_vel + np.array([0.0, 0.0, z_vel])
            pos[2] = max(pos[2], 0.30)
            return pos, vel

        return base_pos, base_vel

    def apply_flight_forces(self) -> List[int]:
        """Applies 3D flight forces and detects real 3D kamikaze impacts on Emden's chassis."""
        sim_time = float(self.data.time)
        impacted_ids: List[int] = []
        self.last_impacts.clear()

        for slot in self.slots.values():
            bid = slot.body_id
            if slot.state != DroneState.ACTIVE:
                self.data.xfrc_applied[bid, :] = 0.0
                continue

            qa, va = slot.qpos_adr, slot.qvel_adr
            pos = self.data.qpos[qa : qa + 3].copy()
            vel = self.data.qvel[va : va + 3].copy()

            # Real 3D kamikaze impact check against Emden's physical chassis
            if (not slot.loop_inbound) and float(np.linalg.norm(pos - cfg.EMDEN_IMPACT_CENTER)) <= cfg.EMDEN_IMPACT_RADIUS_M:
                prev_pat = slot.pattern
                self.last_impacts.append(
                    ImpactEvent(
                        drone_id=slot.drone_id,
                        impact_pos=pos.copy(),
                        impact_vel=vel.copy(),
                        pattern=prev_pat,
                        damage=cfg.EMDEN_HIT_DAMAGE,
                    )
                )
                self.park(slot.drone_id)
                slot.pattern = prev_pat
                slot.state = DroneState.BREACHED
                impacted_ids.append(slot.drone_id)
                continue

            if slot.pattern in (FlightPattern.MANUAL_FPV, FlightPattern.RL_ADVERSARY):
                v_des = (
                    self.fpv_cmd_vel.copy()
                    if slot.pattern == FlightPattern.MANUAL_FPV
                    else self.rl_cmd_vel.copy()
                )
                if pos[2] < cfg.FPV_MIN_ALT_M and v_des[2] < 0.0:
                    v_des[2] = 2.0 * (cfg.FPV_MIN_ALT_M - pos[2])
                elif pos[2] > cfg.FPV_MAX_ALT_M and v_des[2] > 0.0:
                    v_des[2] = 2.0 * (cfg.FPV_MAX_ALT_M - pos[2])

                horiz_r = math.hypot(float(pos[0]), float(pos[1]))
                if horiz_r > cfg.ARENA_RADIUS_M:
                    inward = np.array([-pos[0] / horiz_r, -pos[1] / horiz_r], dtype=np.float64)
                    v_des[:2] += inward * 6.0 * (horiz_r - cfg.ARENA_RADIUS_M)

                a_cmd = 9.0 * (v_des - vel)
                a_norm = float(np.linalg.norm(a_cmd))
                if a_norm > 34.0:
                    a_cmd *= 34.0 / a_norm

                if slot.pattern == FlightPattern.MANUAL_FPV:
                    hdg = self.fpv_heading_rad
                else:
                    hdg = math.atan2(-float(pos[1]), -float(pos[0]))
                h_des = np.array([math.cos(hdg), math.sin(hdg), 0.0], dtype=np.float64)
            else:
                p_des, v_des = self._desired_kinematics(slot, sim_time)
                if slot.loop_inbound and np.linalg.norm(p_des - pos) > 7.0:
                    self._teleport(slot, p_des, v_des)
                    continue

                a_cmd = 22.0 * (p_des - pos) + 8.5 * (v_des - vel)
                a_norm = float(np.linalg.norm(a_cmd))
                if a_norm > 30.0:
                    a_cmd *= 30.0 / a_norm

                v_horiz = np.array([v_des[0], v_des[1], 0.0], dtype=np.float64)
                vh_norm = float(np.linalg.norm(v_horiz))
                h_des = (v_horiz / vh_norm) if vh_norm > 0.3 else None

            force_w = slot.mass * (a_cmd - self.gravity)

            R = self.data.xmat[bid].reshape(3, 3)
            z_body = R[:, 2]
            x_body = R[:, 0]
            omega_w = R @ self.data.qvel[va + 3 : va + 6]

            is_evasive = slot.pattern in (FlightPattern.MANUAL_FPV, FlightPattern.RL_ADVERSARY)
            tilt_gain = 0.024 if is_evasive else 0.030
            tilt_target = np.array([a_cmd[0] * tilt_gain, a_cmd[1] * tilt_gain, 1.0], dtype=np.float64)
            tilt_target /= np.linalg.norm(tilt_target)
            tau_tilt = 4.2 * np.cross(z_body, tilt_target)

            yaw_err = float(np.cross(x_body, h_des)[2]) if h_des is not None else 0.0
            yaw_gain = 3.2 if is_evasive else 1.8
            tau_w = tau_tilt + np.array([0.0, 0.0, yaw_gain * yaw_err]) - 0.45 * omega_w
            tau_w = np.clip(tau_w, -4.5, 4.5)

            self.data.xfrc_applied[bid, :3] = force_w
            self.data.xfrc_applied[bid, 3:] = tau_w

        return impacted_ids

    def get_active_positions(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for did, slot in self.slots.items():
            if slot.state == DroneState.ACTIVE:
                qa = slot.qpos_adr
                out[did] = self.data.qpos[qa : qa + 3].copy()
        return out

    def get_falling_positions(self) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for slot in self.slots.values():
            if slot.state == DroneState.NEUTRALIZED:
                pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
                if pos[2] > 0.25:
                    out.append(pos.copy())
        return out

    def active_count(self) -> int:
        return sum(1 for s in self.slots.values() if s.state == DroneState.ACTIVE)