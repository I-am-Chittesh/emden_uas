import sys
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg
from sim_world.swarm import DroneSwarm, DroneState, FlightPattern
from sim_world.projectiles import ProjectileManager
from sim_world.wind import WindField
from percept.radars import SearchRadar
from control.controller import TurretController
from control.ballistics import BallisticSolver, EngagementDoctrine, FireControlFSM


def build_red_observation(
    drone_pos: np.ndarray,
    drone_vel: np.ndarray,
    muzzle_pos: np.ndarray,
    muzzle_fwd: np.ndarray,
    turret_yaw_vel: float,
    wind_vec: np.ndarray,
    active_proj_positions: list,
    active_proj_velocities: list,
    ammo_frac: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds the rotationally-invariant 18-D observation in the drone's radial/tangential/up frame.
    Returns (obs_18, e_radial, e_tangential).
    """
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

    # Closest airborne projectile threatening the drone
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


def action_to_world_velocity(
    action: np.ndarray,
    e_r: np.ndarray,
    e_t: np.ndarray,
) -> np.ndarray:
    """Maps normalized radial/tangential/vertical action [-1, 1]^3 into world velocity command."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    vr = a[0] * cfg.RL_MAX_SPEED_MPS
    vt = a[1] * cfg.RL_MAX_SPEED_MPS
    vz = a[2] * cfg.RL_MAX_VERT_MPS
    v_world = vr * e_r + vt * e_t + np.array([0.0, 0.0, vz], dtype=np.float64)
    h_spd = math.hypot(float(v_world[0]), float(v_world[1]))
    if h_spd > cfg.RL_MAX_SPEED_MPS:
        scale = cfg.RL_MAX_SPEED_MPS / h_spd
        v_world[0] *= scale
        v_world[1] *= scale
    return v_world


class EmdenRedTeamEnv(gym.Env):
    """
    Fast headless physics-only C-UAS environment for training an Adversarial PPO Red-Team Drone
    to break Emden's 3D Kalman Filter + RK2 crosswind solver and breach the < 2.0m perimeter.
    """

    metadata = {"render_modes": []}

    def __init__(self, curriculum_stage: int = 1, max_steps: int = 600, seed: int = 0):
        super().__init__()
        self.curriculum_stage = int(curriculum_stage)
        self.max_steps = int(max_steps)

        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(cfg.RL_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self.model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
        self.data = mujoco.MjData(self.model)

        self.swarm = DroneSwarm(self.model, self.data, seed=seed + 11)
        self.proj_mgr = ProjectileManager(self.model, self.data, seed=seed + 23)
        self.wind = WindField(preset_idx=2, bearing_deg=90.0, gusts_enabled=True)
        self.radar = SearchRadar(seed=seed + 37)
        self.controller = TurretController(self.model, self.data)
        self.solver = BallisticSolver()
        self.fsm = FireControlFSM(doctrine=EngagementDoctrine.AUTO)

        self.rng = np.random.default_rng(seed)
        self.drone_id = cfg.FPV_DRONE_ID
        self.step_count = 0
        self.prev_dist = 16.0
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.prev_vt = 0.0
        self._last_er = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._last_et = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        slot = self.swarm.slots[self.drone_id]
        d_pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
        d_vel = self.data.qvel[slot.qvel_adr : slot.qvel_adr + 3]

        m_pos, m_fwd = self.controller.get_muzzle_pose(self.controller.active_pod)
        yaw_vel = float(self.data.qvel[self.controller.v_yaw])
        w_vec = self.wind.get_wind(float(self.data.time))

        p_pos_list = []
        p_vel_list = []
        for s in self.proj_mgr.slots:
            if s.active:
                p_pos_list.append(self.data.qpos[s.qpos_adr : s.qpos_adr + 3])
                p_vel_list.append(self.data.qvel[s.qvel_adr : s.qvel_adr + 3])

        ammo_frac = self.proj_mgr.ammo[self.controller.active_pod] / float(cfg.POD_MAG_CAPACITY)
        obs, e_r, e_t = build_red_observation(
            d_pos, d_vel, m_pos, m_fwd, yaw_vel, w_vec, p_pos_list, p_vel_list, ammo_frac
        )
        self._last_er = e_r
        self._last_et = e_t
        return obs

    def _optical_line_of_sight_fast(self, pod: int, target_pos: np.ndarray) -> bool:
        """Fast geometric FOV check matching Stage-2 narrow-FOV optical confirmation without rendering."""
        m_pos, m_fwd = self.controller.get_muzzle_pose(pod)
        rel = target_pos - m_pos
        d = float(np.linalg.norm(rel))
        if d < 0.8 or d > cfg.MAX_INTERCEPT_RANGE_M:
            return False
        cos_ang = float(np.dot(m_fwd, rel / d))
        # Narrow 35 deg FOV cone (half-angle 17.5 deg -> cos ~ 0.9537)
        return cos_ang >= 0.954

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.swarm.reset_all()
        self.proj_mgr.reset(reload_ammo=True)
        self.radar.reset()
        self.controller.reset()
        self.fsm.reset()

        # Randomize starting turret azimuth & wind field every episode
        self.data.qpos[self.controller.q_yaw] = float(self.rng.uniform(-math.pi, math.pi))
        self.wind.bearing_rad = float(self.rng.uniform(0.0, 2.0 * math.pi))
        if self.curriculum_stage == 0:
            self.wind.set_preset(int(self.rng.choice([0, 1])))
            start_r = float(self.rng.uniform(11.0, 15.5))
        else:
            self.wind.set_preset(int(self.rng.choice([0, 1, 2, 2, 3])))
            start_r = float(self.rng.uniform(14.5, 19.5))

        start_az = float(self.rng.uniform(0.0, 2.0 * math.pi))
        start_alt = float(self.rng.uniform(2.2, 5.0))
        self.swarm.spawn_fpv_pilot(azimuth_rad=start_az, start_range=start_r, altitude=start_alt)

        self.step_count = 0
        self.prev_dist = start_r
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.prev_vt = 0.0
        mujoco.mj_forward(self.model, self.data)

        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_cmd = action_to_world_velocity(a, self._last_er, self._last_et)

        # Feed world velocity directly into drone_5's flight controller
        self.swarm.fpv_cmd_vel = v_cmd
        self.swarm.fpv_boosting = bool(float(np.linalg.norm(v_cmd[:2])) > 10.0)
        slot = self.swarm.slots[self.drone_id]
        pos_now = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
        self.swarm.fpv_heading_rad = math.atan2(-float(pos_now[1]), -float(pos_now[0]))

        breached = False
        killed = False
        shots_at_me = 0

        # Stage 0 curriculum uses slightly slower fire rate so attacker learns breach path first
        if self.curriculum_stage == 0:
            self.proj_mgr.min_fire_interval = 1.0 / 4.5
        else:
            self.proj_mgr.min_fire_interval = 1.0 / cfg.FIRE_RATE_HZ

        for _ in range(cfg.RL_CONTROL_SUBSTEPS):
            sim_t = float(self.data.time)
            dt = self.model.opt.timestep
            wind_vec = self.wind.get_wind(sim_t)

            self.proj_mgr.update_reloads(sim_t)
            b_ids = self.swarm.apply_flight_forces()
            if self.drone_id in b_ids:
                breached = True
                break

            tracks = self.radar.step(sim_t, self.swarm.get_active_positions())
            primary = tracks[0] if tracks else None

            aim_pos = None
            solution = None
            if primary is not None:
                m_pos, _ = self.controller.get_muzzle_pose(self.controller.active_pod)
                solution = self.solver.solve(
                    m_pos,
                    primary.pos,
                    primary.vel,
                    wind_vel=wind_vec,
                    drag_k=cfg.PROJ_DRAG_K,
                    compensate_wind=True,
                )
                aim_pos = solution.aim_pos if solution.valid else primary.pos

            turret_state = self.controller.step(
                primary_pos=aim_pos,
                dt=dt,
                pod_ready=self.proj_mgr.get_pod_ready_map(),
                pod_reloading=self.proj_mgr.reloading,
            )

            active_pod = turret_state.active_pod
            d_pos_true = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
            opt_ok = (primary is not None) and self._optical_line_of_sight_fast(active_pod, d_pos_true)

            _, should_fire = self.fsm.update(
                sim_time=sim_t,
                has_track=(primary is not None),
                kf_hits=(primary.hits if primary is not None else 0),
                optical_confirmed=opt_ok,
                solution=solution,
                boresight_err_deg=turret_state.boresight_err_deg,
                ammo_remaining=self.proj_mgr.ammo[active_pod],
                is_reloading=self.proj_mgr.reloading[active_pod],
                target_id=(primary.track_id if primary is not None else None),
            )

            if should_fire and self.proj_mgr.can_fire(active_pod, sim_t):
                fe = self.proj_mgr.fire(active_pod, sim_t, target_id=self.drone_id)
                if fe is not None:
                    self.controller.apply_recoil(active_pod)
                    shots_at_me += 1

            self.proj_mgr.apply_aerodynamics(wind_vec, drag_k=cfg.PROJ_DRAG_K)
            mujoco.mj_step(self.model, self.data)

            hits = self.proj_mgr.step_and_check_hits(float(self.data.time), self.swarm)
            if any(h.drone_id == self.drone_id for h in hits):
                killed = True
                break

        obs = self._get_obs()
        d_pos = self.data.qpos[slot.qpos_adr : slot.qpos_adr + 3]
        d_vel = self.data.qvel[slot.qvel_adr : slot.qvel_adr + 3]
        curr_dist = math.hypot(float(d_pos[0]), float(d_pos[1]))

        # Reward shaping: progress toward breach + KF-breaking lateral acceleration - getting shot
        progress = self.prev_dist - curr_dist
        vt_now = float(np.dot(d_vel, self._last_et))
        lateral_jink = abs(vt_now - self.prev_vt)  # high lateral jerk breaks constant-velocity KF!
        aim_threat = float(obs[8])

        reward = (
            2.2 * progress
            + 0.08 * min(lateral_jink, 4.0) * max(0.0, aim_threat)
            - 0.06  # time penalty prevents cowardly loitering far away
            - 0.02 * float(np.sum((a - self.prev_action) ** 2))  # mild smoothness
        )

        # Penalize stalling near outer geofence
        if curr_dist > cfg.ARENA_RADIUS_M - 1.0:
            reward -= 0.4

        terminated = False
        truncated = False
        info: Dict[str, Any] = {
            "breached": breached,
            "killed": killed,
            "min_dist": curr_dist,
            "shots_dodged": shots_at_me,
        }

        if breached:
            reward += 140.0
            terminated = True
        elif killed:
            reward -= 100.0
            terminated = True
        elif self.step_count >= self.max_steps:
            reward -= 15.0  # timeout without breaching
            truncated = True

        self.prev_dist = curr_dist
        self.prev_action = a.copy()
        self.prev_vt = vt_now

        return obs, float(reward), terminated, truncated, info