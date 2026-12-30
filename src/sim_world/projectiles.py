'''
projectiles control file
'''

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import mujoco

import worldconfig as cfg


@dataclass
class ProjectileSlot:
    slot_id: int
    body_id: int
    qpos_adr: int
    qvel_adr: int
    mass: float
    active: bool = False
    pod: int = 1
    target_id: Optional[int] = None
    launch_time: float = 0.0
    launch_pos: np.ndarray = None
    prev_pos: np.ndarray = None


@dataclass
class HitEvent:
    sim_time: float
    drone_id: int
    pod: int
    range_m: float
    hit_pos: np.ndarray
    tof_s: float


def _point_to_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Minimum squared Euclidean distance from point p to segment [a, b]."""
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-12:
        diff = p - a
        return float(np.dot(diff, diff))
    t = float(np.clip(np.dot(p - a, ab) / ab_len_sq, 0.0, 1.0))
    closest = a + t * ab
    diff = p - closest
    return float(np.dot(diff, diff))


class ProjectileManager:
    """Pooled MuJoCo kinetic interceptors with continuous swept hit detection."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int = 101):
        self.model = model
        self.data = data
        self.rng = np.random.default_rng(seed)

        self.site_m1 = model.site(cfg.MUZZLE_WING1).id
        self.site_m2 = model.site(cfg.MUZZLE_WING2).id

        self.slots: List[ProjectileSlot] = []
        for i in range(cfg.MAX_PROJECTILES):
            bname = f"{cfg.PROJ_BODY_PREFIX}{i}"
            jname = f"{bname}_joint"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if bid < 0 or jid < 0:
                continue
            self.slots.append(
                ProjectileSlot(
                    slot_id=i,
                    body_id=bid,
                    qpos_adr=int(model.jnt_qposadr[jid]),
                    qvel_adr=int(model.jnt_dofadr[jid]),
                    mass=float(model.body_mass[bid]),
                    launch_pos=np.zeros(3, dtype=np.float64),
                    prev_pos=np.zeros(3, dtype=np.float64),
                )
            )

        self.ammo: Dict[int, int] = {1: cfg.POD_MAG_CAPACITY, 2: cfg.POD_MAG_CAPACITY}
        self.last_fire_time: Dict[int, float] = {1: -1e9, 2: -1e9}
        self.min_fire_interval = 1.0 / cfg.FIRE_RATE_HZ

        self.total_fired = 0
        self.total_hits = 0
        self.reset()

    def _park_slot(self, slot: ProjectileSlot) -> None:
        slot.active = False
        slot.target_id = None
        qa, va = slot.qpos_adr, slot.qvel_adr
        px = cfg.PROJ_STANDBY_XY[0] + 1.0 * slot.slot_id
        py = cfg.PROJ_STANDBY_XY[1]
        self.data.qpos[qa : qa + 3] = [px, py, cfg.PROJ_STANDBY_Z]
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 6] = 0.0

    def reset(self, reload_ammo: bool = True) -> None:
        for slot in self.slots:
            self._park_slot(slot)
        if reload_ammo:
            self.ammo = {1: cfg.POD_MAG_CAPACITY, 2: cfg.POD_MAG_CAPACITY}
        self.last_fire_time = {1: -1e9, 2: -1e9}
        mujoco.mj_forward(self.model, self.data)

    def reload_magazines(self) -> None:
        self.ammo = {1: cfg.POD_MAG_CAPACITY, 2: cfg.POD_MAG_CAPACITY}

    def get_muzzle_pose(self, pod: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (world_position, unit_boresight_direction) of Wing 1 or Wing 2 muzzle site."""
        sid = self.site_m1 if pod == 1 else self.site_m2
        pos = self.data.site_xpos[sid].copy()
        # In emden.xml, muzzle sites have zaxis pointing forward out of the barrels
        R = self.data.site_xmat[sid].reshape(3, 3)
        fwd = R[:, 2].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        return pos, fwd

    def can_fire(self, pod: int, sim_time: float) -> bool:
        return (
            self.ammo.get(pod, 0) > 0
            and (sim_time - self.last_fire_time.get(pod, -1e9)) >= self.min_fire_interval
        )

    def fire(
        self,
        pod: int,
        sim_time: float,
        target_id: Optional[int] = None,
    ) -> bool:
        """Launches one kinetic tracer along the pod's true physical barrel boresight."""
        if not self.can_fire(pod, sim_time) or not self.slots:
            return False

        # Pick first inactive slot, or recycle oldest in-flight slot
        slot = next((s for s in self.slots if not s.active), None)
        if slot is None:
            slot = min(self.slots, key=lambda s: s.launch_time)

        muzzle_pos, boresight = self.get_muzzle_pose(pod)

        # Tiny realistic mechanical barrel dispersion
        if cfg.PROJ_SPREAD_RAD > 0.0:
            jitter = self.rng.normal(0.0, cfg.PROJ_SPREAD_RAD, size=3)
            launch_dir = boresight + jitter
            launch_dir /= max(float(np.linalg.norm(launch_dir)), 1e-9)
        else:
            launch_dir = boresight

        spawn_pos = muzzle_pos + 0.08 * launch_dir
        launch_vel = launch_dir * cfg.MUZZLE_SPEED_MPS

        qa, va = slot.qpos_adr, slot.qvel_adr
        self.data.qpos[qa : qa + 3] = spawn_pos
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 3] = launch_vel
        self.data.qvel[va + 3 : va + 6] = 0.0

        slot.active = True
        slot.pod = pod
        slot.target_id = target_id
        slot.launch_time = sim_time
        slot.launch_pos = spawn_pos.copy()
        slot.prev_pos = spawn_pos.copy()

        self.ammo[pod] -= 1
        self.last_fire_time[pod] = sim_time
        self.total_fired += 1
        return True

    def step_and_check_hits(self, sim_time: float, swarm) -> List[HitEvent]:
        """Runs continuous swept segment-to-sphere hit detection against all active drones."""
        hits: List[HitEvent] = []
        active_drones = swarm.get_active_positions()
        hit_r_sq = cfg.DRONE_HIT_RADIUS_M ** 2

        for slot in self.slots:
            if not slot.active:
                continue

            qa, va = slot.qpos_adr, slot.qvel_adr
            curr_pos = self.data.qpos[qa : qa + 3].copy()
            age = sim_time - slot.launch_time

            # Check swept path against every active drone
            struck_id = None
            for did, dpos in active_drones.items():
                center = dpos + np.array([0.0, 0.0, cfg.DRONE_CENTER_Z_OFFSET], dtype=np.float64)
                if _point_to_segment_dist_sq(center, slot.prev_pos, curr_pos) <= hit_r_sq:
                    struck_id = did
                    break

            if struck_id is not None:
                proj_vel = self.data.qvel[va : va + 3].copy()
                # Realistic kinetic knockback impulse (exaggerated slightly for visible tumble)
                impulse = slot.mass * proj_vel * 2.4
                swarm.neutralize(struck_id, impulse=impulse)
                del active_drones[struck_id]

                rng_m = float(np.linalg.norm(curr_pos - slot.launch_pos))
                hits.append(
                    HitEvent(
                        sim_time=sim_time,
                        drone_id=struck_id,
                        pod=slot.pod,
                        range_m=rng_m,
                        hit_pos=curr_pos.copy(),
                        tof_s=age,
                    )
                )
                self.total_hits += 1
                self._park_slot(slot)
                continue

            # Despawn expired, out-of-bounds, or ground-struck tracers
            if (
                age > cfg.PROJ_LIFETIME_S
                or (age > 0.04 and curr_pos[2] <= 0.065)
                or float(np.linalg.norm(curr_pos[:2])) > 55.0
            ):
                self._park_slot(slot)
                continue

            slot.prev_pos = curr_pos

        return hits

    def active_count(self) -> int:
        return sum(1 for s in self.slots if s.active)