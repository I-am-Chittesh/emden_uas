'''
swarm gen file for mujoco
'''

import sys
import math
import time
from enum import Enum
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    # Pattern parameters
    radius: float = 12.0
    altitude: float = 4.0
    speed: float = 3.5
    phase: float = 0.0
    direction: float = 1.0
    start_pos: np.ndarray = None
    target_pos: np.ndarray = None
    weave_amp: float = 2.0
    weave_freq: float = 0.9


class DroneSwarm:
    """Manages pooled Skydio X2 drones with physics-driven flight and crash states."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.gravity = model.opt.gravity.copy()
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
        radius: float = 12.0,
        altitude: float = 4.0,
        speed: float = 3.5,
        phase: float = 0.0,
        direction: float = 1.0,
    ) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.ORBIT
        slot.spawn_time = float(self.data.time)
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
        start_range: float = 22.0,
        altitude: float = 5.0,
        speed: float = 4.0,
        weave_amp: float = 0.0,
        weave_freq: float = 1.0,
    ) -> None:
        slot = self.slots[drone_id]
        slot.state = DroneState.ACTIVE
        slot.pattern = FlightPattern.WEAVE if weave_amp > 0.05 else FlightPattern.INBOUND
        slot.spawn_time = float(self.data.time)
        slot.altitude = altitude
        slot.speed = speed
        slot.weave_amp = weave_amp
        slot.weave_freq = weave_freq
        slot.start_pos = np.array(
            [start_range * math.cos(azimuth_rad), start_range * math.sin(azimuth_rad), altitude],
            dtype=np.float64,
        )
        slot.target_pos = np.array([0.0, 0.0, max(2.2, altitude * 0.55)], dtype=np.float64)

        p0, v0 = self._desired_kinematics(slot, slot.spawn_time)
        self._teleport(slot, p0, v0)
        mujoco.mj_forward(self.model, self.data)

    def spawn_demo_wave(self) -> None:
        """Spawns 3 distinct active drones inside Emden's elevation envelope."""
        self.reset_all()
        self.spawn_orbit(0, radius=11.0, altitude=3.8, speed=3.8, phase=0.2, direction=1.0)
        self.spawn_orbit(1, radius=15.0, altitude=5.2, speed=4.4, phase=math.pi + 0.4, direction=-1.0)
        self.spawn_inbound(
            2, azimuth_rad=0.65, start_range=22.0, altitude=5.0, speed=3.2, weave_amp=2.2, weave_freq=1.1
        )

    def neutralize(self, drone_id: int, impulse: Optional[np.ndarray] = None) -> None:
        """Cuts flight lift so MuJoCo gravity tumbles the drone to the ground."""
        if drone_id not in self.slots:
            return
        slot = self.slots[drone_id]
        slot.state = DroneState.NEUTRALIZED
        self.data.xfrc_applied[slot.body_id, :] = 0.0
        if impulse is not None:
            va = slot.qvel_adr
            self.data.qvel[va : va + 3] += impulse / max(slot.mass, 0.1)
            self.data.qvel[va + 3 : va + 6] += np.array([6.0, -5.0, 4.0])

    def _desired_kinematics(self, slot: DroneSlot, sim_time: float) -> Tuple[np.ndarray, np.ndarray]:
        dt = max(0.0, sim_time - slot.spawn_time)

        if slot.pattern == FlightPattern.ORBIT:
            omega = slot.direction * (slot.speed / max(slot.radius, 1.0))
            ang = slot.phase + omega * dt
            z_bob = 0.55 * math.sin(0.9 * dt + slot.phase)
            vz_bob = 0.55 * 0.9 * math.cos(0.9 * dt + slot.phase)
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

        # INBOUND or WEAVE: fly toward turret, then loop cleanly back out when close
        delta = slot.target_pos - slot.start_pos
        total_dist = float(np.linalg.norm(delta))
        fwd = delta / max(total_dist, 1e-6)
        side = np.array([-fwd[1], fwd[0], 0.0], dtype=np.float64)
        side_norm = float(np.linalg.norm(side))
        if side_norm > 1e-6:
            side /= side_norm

        # Stop 4.5 m shy of turret and loop back smoothly for continuous Phase 2 tracking
        max_travel = max(2.0, total_dist - 4.5)
        traveled = (slot.speed * dt) % max_travel
        base_pos = slot.start_pos + fwd * traveled
        base_vel = fwd * slot.speed

        if slot.pattern == FlightPattern.WEAVE:
            w = slot.weave_freq
            lat_off = slot.weave_amp * math.sin(w * dt)
            lat_vel = slot.weave_amp * w * math.cos(w * dt)
            z_off = 0.6 * math.sin(1.3 * w * dt)
            z_vel = 0.6 * 1.3 * w * math.cos(1.3 * w * dt)
            pos = base_pos + side * lat_off + np.array([0.0, 0.0, z_off])
            vel = base_vel + side * lat_vel + np.array([0.0, 0.0, z_vel])
            return pos, vel

        return base_pos, base_vel

    def apply_flight_forces(self) -> None:
        """Applies smooth 3D trajectory + attitude stabilization forces for active drones."""
        sim_time = float(self.data.time)

        for slot in self.slots.values():
            bid = slot.body_id
            if slot.state != DroneState.ACTIVE:
                self.data.xfrc_applied[bid, :] = 0.0
                continue

            qa, va = slot.qpos_adr, slot.qvel_adr
            pos = self.data.qpos[qa : qa + 3]
            vel = self.data.qvel[va : va + 3]

            # If inbound looped back to start, re-teleport cleanly instead of yanking across map
            p_des, v_des = self._desired_kinematics(slot, sim_time)
            if np.linalg.norm(p_des - pos) > 8.0:
                self._teleport(slot, p_des, v_des)
                continue

            # World-frame PD acceleration + gravity cancellation
            a_cmd = 18.0 * (p_des - pos) + 7.5 * (v_des - vel)
            a_norm = float(np.linalg.norm(a_cmd))
            if a_norm > 25.0:
                a_cmd *= 25.0 / a_norm

            force_w = slot.mass * (a_cmd - self.gravity)

            # Attitude stabilization (keep upright + face flight heading)
            R = self.data.xmat[bid].reshape(3, 3)
            z_body = R[:, 2]
            x_body = R[:, 0]
            omega_w = R @ self.data.qvel[va + 3 : va + 6]

            # Slight realistic bank into lateral acceleration
            tilt_target = np.array([a_cmd[0] * 0.025, a_cmd[1] * 0.025, 1.0], dtype=np.float64)
            tilt_target /= np.linalg.norm(tilt_target)
            tau_tilt = 3.5 * np.cross(z_body, tilt_target)

            v_horiz = np.array([v_des[0], v_des[1], 0.0], dtype=np.float64)
            vh_norm = float(np.linalg.norm(v_horiz))
            yaw_err = 0.0
            if vh_norm > 0.3:
                h_des = v_horiz / vh_norm
                yaw_err = float(np.cross(x_body, h_des)[2])

            tau_w = tau_tilt + np.array([0.0, 0.0, 1.5 * yaw_err]) - 0.45 * omega_w
            tau_w = np.clip(tau_w, -4.0, 4.0)

            self.data.xfrc_applied[bid, :3] = force_w
            self.data.xfrc_applied[bid, 3:] = tau_w

    def get_active_positions(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for did, slot in self.slots.items():
            if slot.state == DroneState.ACTIVE:
                qa = slot.qpos_adr
                out[did] = self.data.qpos[qa : qa + 3].copy()
        return out

    def get_active_velocities(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for did, slot in self.slots.items():
            if slot.state == DroneState.ACTIVE:
                va = slot.qvel_adr
                out[did] = self.data.qvel[va : va + 3].copy()
        return out


if __name__ == "__main__":
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
    data = mujoco.MjData(model)
    swarm = DroneSwarm(model, data)
    swarm.spawn_demo_wave()

    print("Active drones spawned:", list(swarm.get_active_positions().keys()))
    print("Close MuJoCo viewer to exit Step 2.2 flight check.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 22.0
        viewer.cam.elevation = -25.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running():
            t0 = time.perf_counter()
            for _ in range(cfg.SUBSTEPS):
                swarm.apply_flight_forces()
                mujoco.mj_step(model, data)
            viewer.sync()

            elapsed = time.perf_counter() - t0
            sleep_s = (cfg.SUBSTEPS * model.opt.timestep) - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)