'''
swarm gen file for mujoco
'''
import sys
import math
import time
from enum import Enum
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import mujoco

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg


class DroneState(Enum):
    STANDBY = 0
    ACTIVE = 1
    NEUTRALIZED = 2
    BREACHED = 3


class FlightPattern(Enum):
    ORBIT = "orbit"
    INBOUND = "inbound"
    WEAVE = "weave"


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


class DroneSwarm:
    """Manages pooled Skydio X2 drones with close-in aggressive waves and crash physics."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int = 7):
        self.model = model
        self.data = data
        self.gravity = model.opt.gravity.copy()
        self.rng = np.random.default_rng(seed)
        self.slots: Dict[int, DroneSlot] = {}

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
                target_pos=np.zeros(3, dtype=np.float64),
            )

        self.reset_all()

    def _teleport(self, slot: DroneSlot, pos: np.ndarray, vel: Optional[np.ndarray] = None) -> None:
        qa, va = slot.qpos_adr, slot.qvel_adr
        self.data.qpos[qa : qa + 3] = pos
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 6] = 0.0
        if vel is not None:
            self.data.qvel[va : va + 3] = vel
        self.data.xfrc_applied[slot.body_id, :] = 0.0

    def park(self, drone_id: int) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.STANDBY
        px = cfg.DRONE_STANDBY_XY[0] + 2.0 * drone_id
        py = cfg.DRONE_STANDBY_XY[1]
        self._teleport(slot, np.array([px, py, cfg.DRONE_STANDBY_Z], dtype=np.float64))

    def reset_all(self) -> None:
        for did in self.slots:
            self.park(did)
        mujoco.mj_forward(self.model, self.data)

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
        slot.target_pos = np.array([0.0, 0.0, 0.85], dtype=np.float64)

        p0, v0 = self._desired_kinematics(slot, slot.spawn_time)
        self._teleport(slot, p0, v0)
        mujoco.mj_forward(self.model, self.data)

    def spawn_demo_wave(self) -> None:
        """Phase 2 tracking benchmark wave."""
        self.reset_all()
        self.spawn_orbit(0, radius=9.5, altitude=3.0, speed=4.2, phase=0.2, direction=1.0)
        self.spawn_orbit(1, radius=12.5, altitude=3.8, speed=4.6, phase=math.pi + 0.4, direction=-1.0)
        self.spawn_inbound(
            2, azimuth_rad=0.65, start_range=17.0, altitude=4.0, speed=3.8,
            weave_amp=1.8, weave_freq=1.1, loop_inbound=True,
        )

    def spawn_combat_wave(self, wave_num: int = 1) -> int:
        """Close-in high-intensity C-UAS combat waves (7-18m engagement envelope)."""
        self.reset_all()
        if wave_num == 1:
            self.spawn_inbound(
                0, azimuth_rad=0.45, start_range=16.0, altitude=3.6, speed=4.4,
                weave_amp=1.4, weave_freq=1.1, loop_inbound=False,
            )
            self.spawn_orbit(1, radius=9.0, altitude=2.8, speed=4.6, phase=2.4, direction=1.0)
            self.spawn_inbound(
                2, azimuth_rad=-1.85, start_range=18.0, altitude=4.2, speed=4.8,
                weave_amp=1.6, weave_freq=1.2, loop_inbound=False,
            )
            self.spawn_orbit(3, radius=12.0, altitude=3.6, speed=5.0, phase=-0.7, direction=-1.0)
            return 4

        if wave_num == 2:
            self.spawn_inbound(
                0, azimuth_rad=0.1, start_range=15.5, altitude=3.5, speed=5.0,
                weave_amp=1.6, weave_freq=1.2, loop_inbound=False,
            )
            self.spawn_inbound(
                1, azimuth_rad=2.1, start_range=17.0, altitude=4.0, speed=5.2,
                weave_amp=1.8, weave_freq=1.3, loop_inbound=False,
            )
            self.spawn_inbound(
                2, azimuth_rad=-1.2, start_range=18.5, altitude=4.4, speed=5.0,
                weave_amp=1.5, weave_freq=1.1, loop_inbound=False,
            )
            self.spawn_orbit(3, radius=8.5, altitude=2.7, speed=5.2, phase=1.1, direction=1.0)
            self.spawn_orbit(4, radius=11.5, altitude=3.5, speed=5.4, phase=-2.4, direction=-1.0)
            return 5

        # Wave 3+: full 6-drone multi-axis saturation swarm
        count = cfg.MAX_DRONES
        base_az = float(self.rng.uniform(0.0, 2.0 * math.pi))
        for i in range(count):
            az = base_az + i * (2.0 * math.pi / count) + float(self.rng.uniform(-0.22, 0.22))
            if i % 3 != 2:
                rng_m = float(self.rng.uniform(14.5, 19.0))
                alt = float(self.rng.uniform(3.0, 4.6))
                spd = min(6.8, float(self.rng.uniform(4.8, 5.8)) + 0.25 * wave_num)
                weave = float(self.rng.uniform(1.2, 2.1))
                self.spawn_inbound(
                    i, azimuth_rad=az, start_range=rng_m, altitude=alt,
                    speed=spd, weave_amp=weave, weave_freq=1.25, loop_inbound=False,
                )
            else:
                rad = float(self.rng.uniform(8.0, 13.0))
                alt = float(self.rng.uniform(2.4, min(4.2, rad * 0.34)))
                spd = float(self.rng.uniform(4.8, 6.2))
                direction = 1.0 if (i % 2 == 0) else -1.0
                self.spawn_orbit(i, radius=rad, altitude=alt, speed=spd, phase=az, direction=direction)
        return count

    def neutralize(self, drone_id: int, impulse: Optional[np.ndarray] = None) -> None:
        """Cuts flight lift and imparts tumble torque so MuJoCo crashes the drone."""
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
            rem_frac = float(np.clip((total_dist - traveled) / max(total_dist, 1.0), 0.0, 1.0))
            amp = slot.weave_amp * rem_frac
            w = slot.weave_freq
            lat_off = amp * math.sin(w * dt)
            lat_vel = amp * w * math.cos(w * dt)
            z_off = 0.40 * rem_frac * math.sin(1.3 * w * dt)
            z_vel = 0.40 * rem_frac * 1.3 * w * math.cos(1.3 * w * dt)
            pos = base_pos + side * lat_off + np.array([0.0, 0.0, z_off])
            vel = base_vel + side * lat_vel + np.array([0.0, 0.0, z_vel])
            pos[2] = max(pos[2], 0.65)
            return pos, vel

        return base_pos, base_vel

    def apply_flight_forces(self) -> List[int]:
        """Applies 3D flight + attitude forces; returns any newly breached drone IDs."""
        sim_time = float(self.data.time)
        breached_ids: List[int] = []

        for slot in self.slots.values():
            bid = slot.body_id
            if slot.state != DroneState.ACTIVE:
                self.data.xfrc_applied[bid, :] = 0.0
                continue

            qa, va = slot.qpos_adr, slot.qvel_adr
            pos = self.data.qpos[qa : qa + 3]
            vel = self.data.qvel[va : va + 3]

            if (not slot.loop_inbound) and float(np.linalg.norm(pos[:2])) <= cfg.DEFENSE_PERIMETER_M:
                self.park(slot.drone_id)
                slot.state = DroneState.BREACHED
                breached_ids.append(slot.drone_id)
                continue

            p_des, v_des = self._desired_kinematics(slot, sim_time)
            if slot.loop_inbound and np.linalg.norm(p_des - pos) > 7.0:
                self._teleport(slot, p_des, v_des)
                continue

            a_cmd = 22.0 * (p_des - pos) + 8.5 * (v_des - vel)
            a_norm = float(np.linalg.norm(a_cmd))
            if a_norm > 30.0:
                a_cmd *= 30.0 / a_norm

            force_w = slot.mass * (a_cmd - self.gravity)

            R = self.data.xmat[bid].reshape(3, 3)
            z_body = R[:, 2]
            x_body = R[:, 0]
            omega_w = R @ self.data.qvel[va + 3 : va + 6]

            tilt_target = np.array([a_cmd[0] * 0.03, a_cmd[1] * 0.03, 1.0], dtype=np.float64)
            tilt_target /= np.linalg.norm(tilt_target)
            tau_tilt = 4.0 * np.cross(z_body, tilt_target)

            v_horiz = np.array([v_des[0], v_des[1], 0.0], dtype=np.float64)
            vh_norm = float(np.linalg.norm(v_horiz))
            yaw_err = 0.0
            if vh_norm > 0.3:
                h_des = v_horiz / vh_norm
                yaw_err = float(np.cross(x_body, h_des)[2])

            tau_w = tau_tilt + np.array([0.0, 0.0, 1.8 * yaw_err]) - 0.45 * omega_w
            tau_w = np.clip(tau_w, -4.5, 4.5)

            self.data.xfrc_applied[bid, :3] = force_w
            self.data.xfrc_applied[bid, 3:] = tau_w

        return breached_ids

    def get_active_positions(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for did, slot in self.slots.items():
            if slot.state == DroneState.ACTIVE:
                qa = slot.qpos_adr
                out[did] = self.data.qpos[qa : qa + 3].copy()
        return out

    def get_falling_positions(self) -> List[np.ndarray]:
        """Returns positions of airborne neutralized drones for crash smoke-trail VFX."""
        out: List[np.ndarray] = []
        for slot in self.slots.values():
            if slot.state == DroneState.NEUTRALIZED:
                pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
                if pos[2] > 0.25:
                    out.append(pos.copy())
        return out

    def active_count(self) -> int:
        return sum(1 for s in self.slots.values() if s.state == DroneState.ACTIVE)