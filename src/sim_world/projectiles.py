'''
projectiles control file
'''
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
    pod: int = 1                     # 1=Wing1, 2=Wing2, 0=Zenith Roof APS
    target_id: Optional[int] = None
    is_aps: bool = False
    launch_time: float = 0.0
    launch_pos: np.ndarray = None
    prev_pos: np.ndarray = None


@dataclass
class FireEvent:
    sim_time: float
    pod: int
    tube_idx: int
    tube_pos: np.ndarray
    launch_dir: np.ndarray


@dataclass
class HitEvent:
    sim_time: float
    drone_id: int
    pod: int
    range_m: float
    hit_pos: np.ndarray
    tof_s: float
    airburst: bool = False


def _point_to_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-12:
        diff = p - a
        return float(np.dot(diff, diff)), a.copy()
    t = float(np.clip(np.dot(p - a, ab) / ab_len_sq, 0.0, 1.0))
    closest = a + t * ab
    diff = p - closest
    return float(np.dot(diff, diff)), closest


def _quat_from_z(z_dir: np.ndarray) -> np.ndarray:
    z = z_dir / max(float(np.linalg.norm(z_dir)), 1e-9)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(up, z), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    axis = np.cross(up, z)
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    ang = math.acos(dot)
    s = math.sin(0.5 * ang)
    return np.array([math.cos(0.5 * ang), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


class ProjectileManager:
    """Dual 6x6 wing pods + 6-charge Zenith Roof Top-Attack APS with wind drag & RF proximity airburst."""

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

        self.tubes: Dict[int, np.ndarray] = {}
        self.ammo: Dict[int, int] = {}
        self.next_tube: Dict[int, int] = {}
        self.last_fired_tube: Dict[int, Tuple[int, float]] = {1: (-1, -1e9), 2: (-1, -1e9)}
        self.reloading: Dict[int, bool] = {1: False, 2: False}
        self.reload_start: Dict[int, float] = {1: 0.0, 2: 0.0}
        self.reload_end: Dict[int, float] = {1: 0.0, 2: 0.0}
        self.last_fire_time: Dict[int, float] = {1: -1e9, 2: -1e9}
        self.min_fire_interval = 1.0 / cfg.FIRE_RATE_HZ

        # Zenith Roof Top-Attack APS
        self.aps_ammo: int = cfg.APS_MAG_CAPACITY
        self.last_aps_fire_time: float = -1e9

        self.total_fired = 0
        self.total_hits = 0
        self.reset()

    def _fill_pod(self, pod: int) -> None:
        self.tubes[pod] = np.ones((cfg.POD_ROWS, cfg.POD_COLS), dtype=bool)
        self.ammo[pod] = cfg.POD_MAG_CAPACITY
        self.next_tube[pod] = 0
        self.reloading[pod] = False

    def _park_slot(self, slot: ProjectileSlot) -> None:
        slot.active = False
        slot.target_id = None
        slot.is_aps = False
        qa, va = slot.qpos_adr, slot.qvel_adr
        px = cfg.PROJ_STANDBY_XY[0] + 1.0 * slot.slot_id
        py = cfg.PROJ_STANDBY_XY[1]
        self.data.qpos[qa : qa + 3] = [px, py, cfg.PROJ_STANDBY_Z]
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 6] = 0.0
        self.data.xfrc_applied[slot.body_id, :] = 0.0

    def reset(self, reload_ammo: bool = True) -> None:
        for slot in self.slots:
            self._park_slot(slot)
        if reload_ammo:
            self._fill_pod(1)
            self._fill_pod(2)
            self.aps_ammo = cfg.APS_MAG_CAPACITY
        self.last_fire_time = {1: -1e9, 2: -1e9}
        self.last_fired_tube = {1: (-1, -1e9), 2: (-1, -1e9)}
        self.last_aps_fire_time = -1e9
        mujoco.mj_forward(self.model, self.data)

    def start_reload(self, pod: int, sim_time: float) -> bool:
        if self.reloading[pod] or self.ammo[pod] >= cfg.POD_MAG_CAPACITY:
            return False
        self.reloading[pod] = True
        self.reload_start[pod] = sim_time
        self.reload_end[pod] = sim_time + cfg.RELOAD_TIME_S
        return True

    def start_reload_all(self, sim_time: float) -> List[int]:
        started = []
        for pod in (1, 2):
            if self.start_reload(pod, sim_time):
                started.append(pod)
        if self.aps_ammo < cfg.APS_MAG_CAPACITY:
            self.aps_ammo = cfg.APS_MAG_CAPACITY
        return started

    def instant_reload_all(self) -> None:
        self._fill_pod(1)
        self._fill_pod(2)
        self.aps_ammo = cfg.APS_MAG_CAPACITY

    def update_reloads(self, sim_time: float) -> List[int]:
        completed: List[int] = []
        for pod in (1, 2):
            if self.reloading[pod] and sim_time >= self.reload_end[pod]:
                self._fill_pod(pod)
                completed.append(pod)
        return completed

    def get_reload_progress(self, pod: int, sim_time: float) -> Optional[float]:
        if not self.reloading[pod]:
            return None
        dur = max(self.reload_end[pod] - self.reload_start[pod], 1e-6)
        return float(np.clip((sim_time - self.reload_start[pod]) / dur, 0.0, 1.0))

    def get_pod_ready_map(self) -> Dict[int, bool]:
        return {
            1: (not self.reloading[1]) and (self.ammo[1] > 0),
            2: (not self.reloading[2]) and (self.ammo[2] > 0),
        }

    def get_tube_pose(self, pod: int, tube_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        sid = self.site_m1 if pod == 1 else self.site_m2
        center = self.data.site_xpos[sid].copy()
        R = self.data.site_xmat[sid].reshape(3, 3)

        row = tube_idx // cfg.POD_COLS
        col = tube_idx % cfg.POD_COLS
        u_off = (col - 0.5 * (cfg.POD_COLS - 1)) * cfg.TUBE_PITCH_M
        v_off = (row - 0.5 * (cfg.POD_ROWS - 1)) * cfg.TUBE_PITCH_M

        tube_pos = center + u_off * R[:, 0] + v_off * R[:, 1]
        fwd = R[:, 2].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        return tube_pos, fwd

    def can_fire(self, pod: int, sim_time: float, fire_rate_hz: Optional[float] = None) -> bool:
        interval = (1.0 / fire_rate_hz) if (fire_rate_hz is not None and fire_rate_hz > 0.0) else self.min_fire_interval
        return (
            (not self.reloading[pod])
            and self.ammo[pod] > 0
            and (sim_time - self.last_fire_time[pod]) >= interval
        )

    def can_fire_aps(self, sim_time: float) -> bool:
        return (
            self.aps_ammo > 0
            and (sim_time - self.last_aps_fire_time) >= (1.0 / cfg.APS_FIRE_RATE_HZ)
        )

    def fire_aps(
        self,
        launch_dir: np.ndarray,
        sim_time: float,
        target_id: Optional[int] = None,
    ) -> Optional[FireEvent]:
        """Fires a vertical proximity-fuzed Top-Attack APS interceptor from the radome roof."""
        if not self.can_fire_aps(sim_time) or not self.slots:
            return None

        slot = next((s for s in self.slots if not s.active), None)
        if slot is None:
            slot = min(self.slots, key=lambda s: s.launch_time)

        ldir = np.asarray(launch_dir, dtype=np.float64)
        ldir /= max(float(np.linalg.norm(ldir)), 1e-9)
        origin = cfg.APS_ORIGIN.copy()
        spawn_pos = origin + 0.14 * ldir
        launch_vel = ldir * cfg.MUZZLE_SPEED_MPS

        qa, va = slot.qpos_adr, slot.qvel_adr
        self.data.qpos[qa : qa + 3] = spawn_pos
        self.data.qpos[qa + 3 : qa + 7] = _quat_from_z(ldir)
        self.data.qvel[va : va + 3] = launch_vel
        self.data.qvel[va + 3 : va + 6] = 0.0
        self.data.xfrc_applied[slot.body_id, :] = 0.0

        slot.active = True
        slot.pod = 0
        slot.is_aps = True
        slot.target_id = target_id
        slot.launch_time = sim_time
        slot.launch_pos = spawn_pos.copy()
        slot.prev_pos = spawn_pos.copy()

        self.aps_ammo -= 1
        self.last_aps_fire_time = sim_time
        self.total_fired += 1

        return FireEvent(
            sim_time=sim_time,
            pod=0,
            tube_idx=0,
            tube_pos=origin,
            launch_dir=ldir,
        )

    def fire(
        self,
        pod: int,
        sim_time: float,
        target_id: Optional[int] = None,
        spread_rad: Optional[float] = None,
        fire_rate_hz: Optional[float] = None,
    ) -> Optional[FireEvent]:
        if not self.can_fire(pod, sim_time, fire_rate_hz=fire_rate_hz) or not self.slots:
            return None

        slot = next((s for s in self.slots if not s.active), None)
        if slot is None:
            slot = min(self.slots, key=lambda s: s.launch_time)

        tube_idx = self.next_tube[pod] % cfg.POD_MAG_CAPACITY
        row, col = tube_idx // cfg.POD_COLS, tube_idx % cfg.POD_COLS
        tube_pos, boresight = self.get_tube_pose(pod, tube_idx)

        use_spread = cfg.PROJ_SPREAD_RAD if spread_rad is None else float(spread_rad)
        if use_spread > 0.0:
            jitter = self.rng.normal(0.0, use_spread, size=3)
            launch_dir = boresight + jitter
            launch_dir /= max(float(np.linalg.norm(launch_dir)), 1e-9)
        else:
            launch_dir = boresight

        spawn_pos = tube_pos + 0.14 * launch_dir
        launch_vel = launch_dir * cfg.MUZZLE_SPEED_MPS

        qa, va = slot.qpos_adr, slot.qvel_adr
        self.data.qpos[qa : qa + 3] = spawn_pos
        self.data.qpos[qa + 3 : qa + 7] = _quat_from_z(launch_dir)
        self.data.qvel[va : va + 3] = launch_vel
        self.data.qvel[va + 3 : va + 6] = 0.0
        self.data.xfrc_applied[slot.body_id, :] = 0.0

        slot.active = True
        slot.pod = pod
        slot.is_aps = False
        slot.target_id = target_id
        slot.launch_time = sim_time
        slot.launch_pos = spawn_pos.copy()
        slot.prev_pos = spawn_pos.copy()

        self.tubes[pod][row, col] = False
        self.ammo[pod] -= 1
        self.next_tube[pod] = (tube_idx + 1) % cfg.POD_MAG_CAPACITY
        self.last_fired_tube[pod] = (tube_idx, sim_time)
        self.last_fire_time[pod] = sim_time
        self.total_fired += 1

        if self.ammo[pod] <= 0:
            self.start_reload(pod, sim_time)

        return FireEvent(
            sim_time=sim_time,
            pod=pod,
            tube_idx=tube_idx,
            tube_pos=tube_pos,
            launch_dir=launch_dir,
        )

    def apply_aerodynamics(
        self,
        wind_vel: np.ndarray,
        drag_k: float = cfg.PROJ_DRAG_K,
    ) -> None:
        if drag_k <= 0.0:
            for slot in self.slots:
                self.data.xfrc_applied[slot.body_id, :] = 0.0
            return

        wx, wy, wz = float(wind_vel[0]), float(wind_vel[1]), float(wind_vel[2])
        for slot in self.slots:
            if not slot.active:
                self.data.xfrc_applied[slot.body_id, :] = 0.0
                continue
            va = slot.qvel_adr
            rx = float(self.data.qvel[va]) - wx
            ry = float(self.data.qvel[va + 1]) - wy
            rz = float(self.data.qvel[va + 2]) - wz
            spd = math.sqrt(rx * rx + ry * ry + rz * rz)
            coeff = -(slot.mass * drag_k * spd)
            self.data.xfrc_applied[slot.body_id, 0] = coeff * rx
            self.data.xfrc_applied[slot.body_id, 1] = coeff * ry
            self.data.xfrc_applied[slot.body_id, 2] = coeff * rz
            self.data.xfrc_applied[slot.body_id, 3:] = 0.0

    def step_and_check_hits(self, sim_time: float, swarm) -> List[HitEvent]:
        hits: List[HitEvent] = []
        active_drones = swarm.get_active_positions()
        direct_r_sq = cfg.DRONE_HIT_RADIUS_M ** 2

        for slot in self.slots:
            if not slot.active:
                continue

            qa, va = slot.qpos_adr, slot.qvel_adr
            curr_pos = self.data.qpos[qa : qa + 3].copy()
            age = sim_time - slot.launch_time
            prox_r_sq = (cfg.APS_PROX_RADIUS_M if slot.is_aps else cfg.PROX_FUZE_RADIUS_M) ** 2

            struck_id = None
            is_airburst = False
            det_pos = curr_pos

            for did, dpos in active_drones.items():
                center = dpos + np.array([0.0, 0.0, cfg.DRONE_CENTER_Z_OFFSET], dtype=np.float64)
                d_sq, closest = _point_to_segment_dist_sq(center, slot.prev_pos, curr_pos)
                if d_sq <= direct_r_sq:
                    struck_id = did
                    is_airburst = False
                    det_pos = closest
                    break
                if age >= cfg.PROX_ARM_TIME_S and d_sq <= prox_r_sq:
                    struck_id = did
                    is_airburst = True
                    det_pos = closest
                    break

            if struck_id is not None:
                proj_vel = self.data.qvel[va : va + 3].copy()
                mult = 2.0 if is_airburst else 2.8
                impulse = slot.mass * proj_vel * mult
                swarm.neutralize(struck_id, impulse=impulse)
                del active_drones[struck_id]

                rng_m = float(np.linalg.norm(det_pos - slot.launch_pos))
                hits.append(
                    HitEvent(
                        sim_time=sim_time,
                        drone_id=struck_id,
                        pod=slot.pod,
                        range_m=rng_m,
                        hit_pos=det_pos.copy(),
                        tof_s=age,
                        airburst=is_airburst,
                    )
                )
                self.total_hits += 1
                self._park_slot(slot)
                continue

            if (
                age > cfg.PROJ_LIFETIME_S
                or (age > 0.03 and curr_pos[2] <= 0.065)
                or float(np.linalg.norm(curr_pos[:2])) > 45.0
            ):
                self._park_slot(slot)
                continue

            vel = self.data.qvel[va : va + 3]
            if float(np.dot(vel, vel)) > 1.0:
                self.data.qpos[qa + 3 : qa + 7] = _quat_from_z(vel)

            slot.prev_pos = curr_pos

        return hits