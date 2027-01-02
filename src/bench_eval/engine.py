'''
benchmarker engine
'''
import os
import sys
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import cv2
import numpy as np
import mujoco

import worldconfig as cfg
from sim_world.swarm import DroneSwarm
from sim_world.projectiles import ProjectileManager, HitEvent
from sim_world.wind import WindField
from percept.radars import SearchRadar
from percept.camvision import OpticalTracker
from control.controller import TurretController, wrap_angle
from control.ballistics import (
    BallisticSolution,
    BallisticSolver,
    EngagementDoctrine,
    FireControlFSM,
    FireControlState,
)

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None


@dataclass
class EpisodeConfig:
    scenario: str = "wave1"               # "wave1", "wave2", "wave3", "rl_boss", "rl_mixed"
    seed: int = 42
    wind_preset: int = 2                  # 0=CALM, 1=BREEZE, 2=GALE(20m/s), 3=STORM(28m/s)
    wind_bearing_deg: float = 90.0
    wind_comp: bool = True
    use_lead: bool = True                 # False = Raw LOS baseline (ablation)
    use_aps: bool = True                  # Roof Dome Top-Attack APS
    use_dual_pod: bool = True             # Simultaneous opposite-wing engagement
    use_yolo: bool = True                 # Used when render_optics=True or record_video=True
    radar_noise_m: float = cfg.RADAR_POS_NOISE_STD_M
    max_sim_time_s: float = 24.0
    render_optics: bool = False           # Force real camera + YOLO/CV pipeline even without video
    record_video: bool = False
    video_path: Optional[str] = None
    video_fps: int = 25
    show_3d_overlays: bool = True
    log_timeseries: bool = False


@dataclass
class EpisodeResult:
    scenario: str
    seed: int
    total_spawned: int
    kills: int
    aps_kills: int
    dual_kills: int
    kill_rate: float
    hits_taken: int
    emden_hp_end: int
    survived: bool
    rounds_fired: int
    hit_efficiency: float
    rounds_per_kill: float
    avg_kill_range_m: float
    mean_kf_err_m: float
    mean_radar_err_m: float
    mean_boresight_err_deg: float
    opt_lock_rate: float
    mean_yolo_conf: float
    mean_yolo_ms: float
    detector_mode: str
    sim_duration_s: float
    wall_time_s: float
    video_path: Optional[str] = None
    kill_coords: List[Tuple[float, float, float]] = field(default_factory=list)
    impact_coords: List[Tuple[float, float, float]] = field(default_factory=list)
    telemetry: Dict[str, List[float]] = field(default_factory=dict)


@dataclass
class _MuzzleFX:
    pos: np.ndarray
    direction: np.ndarray
    start_t: float
    duration: float = 0.055


@dataclass
class _ExplosionFX:
    pos: np.ndarray
    start_t: float
    spark_dirs: np.ndarray
    scale: float = 1.0
    duration: float = 0.48
    airburst: bool = False


@dataclass
class _SmokeFX:
    pos: np.ndarray
    start_t: float
    duration: float = 0.55


def _scn_sphere(scn, pos, radius: float, rgba) -> None:
    if scn.ngeom >= scn.maxgeom or radius <= 1e-4:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _scn_capsule(scn, p1, p2, radius: float, rgba) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if float(np.linalg.norm(p2 - p1)) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), float(radius), p1, p2)
    scn.ngeom += 1


def _inject_arena_vfx(
    scn,
    sim_t: float,
    muzzle_pos: np.ndarray,
    primary_pos: Optional[np.ndarray],
    solution: Optional[BallisticSolution],
    traj_pts: Optional[List[np.ndarray]],
    fsm_state: FireControlState,
    wind_comp_on: bool,
    flashes: List[_MuzzleFX],
    explosions: List[_ExplosionFX],
    smokes: List[_SmokeFX],
    show_overlays: bool,
    system_offline: bool,
    sec_muzzle_pos: Optional[np.ndarray] = None,
    sec_target_pos: Optional[np.ndarray] = None,
    sec_firing: bool = False,
    aps_target_pos: Optional[np.ndarray] = None,
) -> None:
    if show_overlays and (not system_offline) and primary_pos is not None:
        if fsm_state in (FireControlState.FIRING, FireControlState.CIWS_TERMINAL):
            lcol = [1.0, 0.22, 0.15, 0.45]
        elif fsm_state == FireControlState.LEAD_CONVERGED:
            lcol = [0.15, 0.95, 0.35, 0.35]
        else:
            lcol = [1.0, 0.78, 0.12, 0.25]
        _scn_capsule(scn, muzzle_pos, primary_pos, 0.006, lcol)

        if solution is not None and solution.valid:
            _scn_sphere(scn, solution.intercept_pos, 0.085, [0.15, 0.90, 1.0, 0.55])
            if traj_pts and len(traj_pts) >= 2:
                tcol = [0.12, 0.90, 1.0, 0.45] if wind_comp_on else [1.0, 0.38, 0.15, 0.48]
                for i in range(len(traj_pts) - 1):
                    _scn_capsule(scn, traj_pts[i], traj_pts[i + 1], 0.008, tcol)

        if sec_firing and sec_muzzle_pos is not None and sec_target_pos is not None:
            _scn_capsule(scn, sec_muzzle_pos, sec_target_pos, 0.006, [1.0, 0.35, 0.10, 0.55])

        if aps_target_pos is not None:
            _scn_capsule(scn, cfg.APS_ORIGIN, aps_target_pos, 0.007, [0.25, 0.95, 1.0, 0.58])

    for fx in flashes:
        u = (sim_t - fx.start_t) / fx.duration
        if 0.0 <= u <= 1.0:
            tip = fx.pos + fx.direction * (0.16 * (1.0 - 0.3 * u))
            _scn_capsule(scn, fx.pos, tip, 0.016 * (1.0 - 0.5 * u), [1.0, 0.75, 0.20, 0.88 * (1.0 - u)])

    for ex in explosions:
        u = (sim_t - ex.start_t) / ex.duration
        if 0.0 <= u <= 1.0:
            alpha = max(0.0, 0.90 * (1.0 - u))
            r = ex.scale * (0.14 + 0.26 * math.sin(min(1.0, u * 1.6) * math.pi * 0.5))
            if ex.airburst:
                _scn_sphere(scn, ex.pos, r * 0.65, [1.0, 0.96, 0.82, alpha])
                _scn_sphere(scn, ex.pos, r * 1.25, [0.95, 0.82, 0.55, alpha * 0.38])
            else:
                _scn_sphere(scn, ex.pos, r * 0.55, [1.0, 0.95, 0.70, alpha])
                _scn_sphere(scn, ex.pos, r, [1.0, 0.40, 0.06, alpha * 0.62])
            for dvec in ex.spark_dirs:
                sp = ex.pos + dvec * (1.5 * ex.scale * u) + np.array([0.0, 0.0, -1.6 * u * u])
                _scn_sphere(scn, sp, 0.026 * ex.scale * (1.0 - 0.5 * u), [1.0, 0.78, 0.22, alpha])

    for sm in smokes:
        u = (sim_t - sm.start_t) / sm.duration
        if 0.0 <= u <= 1.0:
            rise = np.array([0.0, 0.0, 0.45 * u])
            _scn_sphere(scn, sm.pos + rise, 0.055 + 0.11 * u, [0.18, 0.18, 0.20, 0.48 * (1.0 - u)])


def _raw_los_solution(muzzle_pos: np.ndarray, target_pos: np.ndarray) -> BallisticSolution:
    """Zero-lead, zero-gravity, zero-wind baseline for quantitative ablation comparisons."""
    rel = np.asarray(target_pos, dtype=np.float64) - np.asarray(muzzle_pos, dtype=np.float64)
    dist = float(np.linalg.norm(rel))
    los_dir = rel / max(dist, 1e-6)
    horiz = math.hypot(float(los_dir[0]), float(los_dir[1]))
    elev_deg = math.degrees(math.atan2(float(los_dir[2]), max(horiz, 1e-6)))
    valid = 0.5 <= dist <= cfg.MAX_INTERCEPT_RANGE_M
    in_env = valid and (cfg.POD_MIN_ELEV_DEG <= elev_deg <= cfg.POD_MAX_ELEV_DEG) and (target_pos[2] > 0.20)
    return BallisticSolution(
        valid=valid,
        in_envelope=in_env,
        tof_s=dist / cfg.MUZZLE_SPEED_MPS,
        intercept_pos=target_pos.copy(),
        aim_pos=target_pos.copy(),
        launch_dir=los_dir,
        lead_angle_deg=0.0,
        gravity_drop_m=0.0,
        aim_elev_deg=elev_deg,
        wind_comp_active=False,
        wind_drift_m=0.0,
        reason="OK" if in_env else "LIMIT",
    )


def _pick_targets(tracks, cur_yaw: float, active_pod: int):
    if not tracks:
        return None, None
    primary = tracks[0]
    rear_az = (cur_yaw + math.pi) if active_pod == 1 else cur_yaw
    sector_rad = math.radians(cfg.DUAL_POD_SECTOR_DEG)
    rear_cand = None
    best_fb = None
    for tr in tracks[1:]:
        if best_fb is None:
            best_fb = tr
        az = math.atan2(float(tr.pos[1]), float(tr.pos[0]))
        if abs(wrap_angle(az - rear_az)) <= sector_rad:
            rear_cand = tr
            break
    return primary, (rear_cand if rear_cand is not None else best_fb)


def _pick_dome_threat(tracks):
    for tr in tracks:
        if tr.hits < cfg.FIRE_MIN_KF_HITS or tr.range_m > cfg.APS_MAX_RANGE_M:
            continue
        rel = tr.pos - cfg.APS_ORIGIN
        elev_deg = math.degrees(math.atan2(float(rel[2]), max(math.hypot(float(rel[0]), float(rel[1])), 1e-4)))
        if elev_deg >= cfg.APS_MIN_ELEV_DEG:
            return tr
    return None


def _draw_replay_header(
    width: int,
    scenario: str,
    emden_hp: int,
    kills: int,
    spawned: int,
    detector_txt: str,
    wind_label: str,
    use_lead: bool,
    wind_comp: bool,
    sim_t: float,
) -> np.ndarray:
    bar = np.full((45, width, 3), (12, 16, 20), dtype=np.uint8)
    cv2.line(bar, (0, 44), (width, 44), (45, 85, 70), 1)

    hp_frac = float(np.clip(emden_hp / float(cfg.EMDEN_MAX_HP), 0.0, 1.0))
    hp_col = (60, 245, 115) if hp_frac > 0.6 else ((0, 195, 255) if hp_frac > 0.25 else (55, 65, 255))
    cv2.putText(bar, "HP", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hp_col, 2)
    cv2.rectangle(bar, (38, 13), (118, 30), (30, 36, 40), -1)
    cv2.rectangle(bar, (38, 13), (38 + int(80 * hp_frac), 30), hp_col, -1)
    cv2.rectangle(bar, (38, 13), (118, 30), (95, 115, 110), 1)
    cv2.putText(bar, f"{max(0, emden_hp):3d}%", (58, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    mode_str = "RAW LOS" if not use_lead else ("IMM+RK2+W" if wind_comp else "RK2 NO-WIND")
    mode_col = (60, 95, 255) if not use_lead else ((65, 250, 130) if wind_comp else (0, 200, 255))
    cv2.putText(bar, f"| {scenario.upper()}", (128, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 235, 230), 1)
    cv2.putText(bar, f"| {mode_str}", (242, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, mode_col, 2)
    cv2.putText(bar, f"| {detector_txt}", (385, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 235, 195), 1)
    cv2.putText(bar, f"| {wind_label}", (530, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (185, 220, 235), 1)
    cv2.putText(
        bar,
        f"K:{kills}/{spawned}  t={sim_t:4.1f}s",
        (width - 135, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (220, 240, 225),
        1,
    )
    return bar


def _fast_optical_fov(controller: TurretController, pod: int, target_pos: np.ndarray) -> bool:
    m_pos, m_fwd = controller.get_muzzle_pose(pod)
    rel = target_pos - m_pos
    d = float(np.linalg.norm(rel))
    if d < 0.6 or d > cfg.MAX_INTERCEPT_RANGE_M:
        return False
    return float(np.dot(m_fwd, rel / d)) >= 0.954


def _spawn_scenario(swarm: DroneSwarm, scenario: str, rng: np.random.Generator) -> int:
    sc = scenario.lower().strip()
    if sc == "wave1":
        return swarm.spawn_combat_wave(1)
    if sc == "wave2":
        return swarm.spawn_combat_wave(2)
    if sc == "wave3":
        return swarm.spawn_combat_wave(3)
    if sc == "rl_boss":
        swarm.reset_all()
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        rid = swarm.spawn_rl_boss(azimuth_rad=az, start_range=17.5, altitude=3.6)
        if rid is None:
            swarm.spawn_inbound(
                0, azimuth_rad=az, start_range=17.5, altitude=3.6,
                speed=9.5, weave_amp=2.2, weave_freq=1.8, loop_inbound=False,
            )
        return 1
    if sc == "rl_mixed":
        n = swarm.spawn_combat_wave(1)
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        rid = swarm.spawn_rl_boss(azimuth_rad=az, start_range=18.0, altitude=3.8)
        return n + (1 if rid is not None else 0)
    return swarm.spawn_combat_wave(1)


class _MP4Writer:
    """Browser-compatible H.264 MP4 writer via imageio-ffmpeg with OpenCV fallback."""

    def __init__(self, path: str, fps: int, size_wh: Tuple[int, int]):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._is_imageio = False

        if imageio is not None:
            try:
                self._writer = imageio.get_writer(
                    self.path,
                    fps=fps,
                    codec="libx264",
                    quality=7,
                    macro_block_size=1,
                    ffmpeg_params=["-pix_fmt", "yuv420p"],
                )
                self._is_imageio = True
                return
            except Exception:
                self._writer = None

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.path, fourcc, float(fps), size_wh)

    def append_bgr(self, frame_bgr: np.ndarray) -> None:
        if self._writer is None:
            return
        if self._is_imageio:
            self._writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        else:
            self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is None:
            return
        if self._is_imageio:
            self._writer.close()
        else:
            self._writer.release()
        self._writer = None


def run_episode(ep_cfg: EpisodeConfig) -> EpisodeResult:
    """Runs a complete headless MuJoCo C-UAS engagement and returns metrics, telemetry, and optional MP4."""
    t_wall0 = time.perf_counter()

    model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(ep_cfg.seed)

    swarm = DroneSwarm(model, data, seed=ep_cfg.seed + 7)
    swarm.load_rl_policy(cfg.RL_RED_ONNX_PATH)
    proj_mgr = ProjectileManager(model, data, seed=ep_cfg.seed + 101)
    wind = WindField(
        preset_idx=ep_cfg.wind_preset,
        bearing_deg=ep_cfg.wind_bearing_deg,
        gusts_enabled=True,
    )
    radar = SearchRadar(seed=ep_cfg.seed + 42, noise_std_m=ep_cfg.radar_noise_m)
    controller = TurretController(model, data)
    solver = BallisticSolver()
    aps_solver = BallisticSolver()
    aps_solver.min_elev_deg = cfg.APS_MIN_ELEV_DEG - 4.0
    aps_solver.max_elev_deg = 90.0
    fsm = FireControlFSM(doctrine=EngagementDoctrine.AUTO)

    need_render = bool(ep_cfg.record_video or ep_cfg.render_optics)
    pod_renderer = None
    arena_renderer = None
    vision = None
    arena_cam = None
    video_writer = None

    has_dome_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cfg.CAM_DOME) >= 0

    if need_render:
        pod_renderer = mujoco.Renderer(model, height=cfg.RENDER_H, width=cfg.RENDER_W)
        vision = OpticalTracker(
            model, width=cfg.RENDER_W, height=cfg.RENDER_H, enable_yolo=ep_cfg.use_yolo
        )
        if not ep_cfg.use_yolo:
            vision.use_yolo = False
        if has_dome_cam:
            vision.dome_cam = cfg.CAM_DOME

    if ep_cfg.record_video:
        # 5-View layout: Header (840x45) + Row1 [Arena 360x240 | DOME 240x240 | PPI 240x240] + Row2 [W1 420x315 | W2 420x315] = 840x600
        arena_renderer = mujoco.Renderer(model, height=240, width=360)
        arena_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(arena_cam)
        arena_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        arena_cam.lookat[:] = [0.0, 0.0, 1.4]
        arena_cam.distance = 13.5
        arena_cam.elevation = -23.0
        arena_cam.azimuth = 130.0

        out_path = ep_cfg.video_path or str(cfg.RESULTS_DIR / "emden_replay.mp4")
        video_writer = _MP4Writer(out_path, fps=ep_cfg.video_fps, size_wh=(840, 600))
    else:
        out_path = None

    total_spawned = _spawn_scenario(swarm, ep_cfg.scenario, rng)
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    frame_interval_steps = max(1, int(round((1.0 / max(ep_cfg.video_fps, 10)) / dt)))
    optics_interval_steps = frame_interval_steps if ep_cfg.record_video else 20
    telem_interval_steps = 20

    emden_hp = cfg.EMDEN_MAX_HP
    damage_flash_until = -1.0
    total_kills = 0
    aps_kills = 0
    dual_kills = 0
    total_hits_taken = 0
    hit_log: List[HitEvent] = []
    kill_coords: List[Tuple[float, float, float]] = []
    impact_coords: List[Tuple[float, float, float]] = []

    confirmed_hostiles: Set[int] = set()
    opt_trim_yaw = 0.0
    opt_trim_pitch = 0.0
    optical_confirmed = False
    optical_coast_until = -1.0
    last_primary_id: Optional[int] = None
    sec_firing_until = -1.0
    aps_firing_until = -1.0
    aps_target_pos_3d: Optional[np.ndarray] = None
    splash_text: Optional[str] = None
    splash_until = -1.0

    flashes: List[_MuzzleFX] = []
    explosions: List[_ExplosionFX] = []
    smokes: List[_SmokeFX] = []
    last_smoke_t = 0.0

    kf_errs: List[float] = []
    radar_errs: List[float] = []
    bs_errs: List[float] = []
    opt_checks = 0
    opt_hits = 0
    yolo_confs: List[float] = []
    yolo_lat_ms: List[float] = []

    ts: Dict[str, List[float]] = {
        "t": [], "kf_err_m": [], "radar_err_m": [], "boresight_err_deg": [],
        "yaw_deg": [], "cmd_yaw_deg": [], "active_pod": [], "hp": [],
    }

    img1_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    img2_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    img_zen_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)

    max_steps = int(round(ep_cfg.max_sim_time_s / dt))
    grace_end_t: Optional[float] = None
    rl_substep_acc = 0

    for step_i in range(max_steps):
        sim_t = float(data.time)
        wind_vec = wind.get_wind(sim_t)
        sys_offline = (emden_hp <= 0)

        if not sys_offline:
            proj_mgr.update_reloads(sim_t)

        if swarm.is_rl_boss_active():
            if rl_substep_acc % cfg.RL_CONTROL_SUBSTEPS == 0:
                m_pos_rl, m_fwd_rl = controller.get_muzzle_pose(controller.active_pod)
                yaw_vel_rl = float(data.qvel[controller.v_yaw])
                p_pos_l = [data.qpos[s.qpos_adr : s.qpos_adr + 3] for s in proj_mgr.slots if s.active]
                p_vel_l = [data.qvel[s.qvel_adr : s.qvel_adr + 3] for s in proj_mgr.slots if s.active]
                ammo_f = proj_mgr.ammo[controller.active_pod] / float(cfg.POD_MAG_CAPACITY)
                swarm.step_rl_boss_policy(
                    m_pos_rl, m_fwd_rl, yaw_vel_rl, wind_vec, p_pos_l, p_vel_l, ammo_f
                )
            rl_substep_acc += 1
        else:
            rl_substep_acc = 0

        swarm.apply_flight_forces()
        for imp in getattr(swarm, "last_impacts", []):
            total_hits_taken += 1
            confirmed_hostiles.discard(imp.drone_id)
            emden_hp = max(0, emden_hp - imp.damage)
            damage_flash_until = sim_t + 0.45
            controller.apply_impact_shock(imp.impact_vel)
            impact_coords.append(
                (float(imp.impact_pos[0]), float(imp.impact_pos[1]), float(imp.impact_pos[2]))
            )
            if ep_cfg.record_video:
                sparks = rng.normal(0.0, 1.0, size=(10, 3))
                sparks[:, 2] = np.abs(sparks[:, 2])
                sparks /= np.linalg.norm(sparks, axis=1, keepdims=True)
                explosions.append(_ExplosionFX(imp.impact_pos.copy(), sim_t, sparks, scale=1.9, duration=0.65))
                splash_text = f"IMPACT T{imp.drone_id} | HP:{emden_hp}%"
                splash_until = sim_t + 2.0

        sys_offline = (emden_hp <= 0)
        true_positions = swarm.get_active_positions()
        tracks = radar.step(sim_t, true_positions)
        cur_yaw_now = float(data.qpos[controller.q_yaw])
        primary, secondary = _pick_targets(tracks, cur_yaw_now, controller.active_pod)
        dome_tgt = _pick_dome_threat(tracks) if (ep_cfg.use_aps and ep_cfg.use_lead) else None

        if primary is None or primary.track_id != last_primary_id:
            opt_trim_yaw = 0.0
            opt_trim_pitch = 0.0
            optical_confirmed = False
            optical_coast_until = -1.0
            fsm.converged_since = None
            fsm.reset_bursts()
            last_primary_id = primary.track_id if primary is not None else None

        # Primary ballistic solution
        aim_pos = None
        solution = None
        ciws_active = False
        if primary is not None and (not sys_offline):
            ciws_active = (
                primary.range_m <= cfg.CIWS_RANGE_THRESH_M
                or primary.closing_speed_mps >= cfg.CIWS_CLOSING_THRESH_MPS
            )
            muzzle_pos, _ = controller.get_muzzle_pose(controller.active_pod)
            if ep_cfg.use_lead:
                solution = solver.solve(
                    muzzle_pos,
                    primary.pos,
                    primary.vel,
                    wind_vel=wind_vec,
                    drag_k=cfg.PROJ_DRAG_K,
                    compensate_wind=ep_cfg.wind_comp,
                    target_acc=primary.acc,
                    ciws_margin_deg=(cfg.CIWS_ELEV_STOP_MARGIN_DEG if ciws_active else 0.0),
                )
            else:
                solution = _raw_los_solution(muzzle_pos, primary.pos)
            aim_pos = solution.aim_pos if solution.valid else primary.pos

        # Secondary rear-sector solution
        sec_pod_est = 3 - controller.active_pod
        sec_solution = None
        sec_aim_pos = None
        if ep_cfg.use_dual_pod and secondary is not None and (not sys_offline):
            sec_m_pos, _ = controller.get_muzzle_pose(sec_pod_est)
            if ep_cfg.use_lead:
                sec_ciws = (
                    secondary.range_m <= cfg.CIWS_RANGE_THRESH_M
                    or secondary.closing_speed_mps >= cfg.CIWS_CLOSING_THRESH_MPS
                )
                sec_solution = solver.solve(
                    sec_m_pos,
                    secondary.pos,
                    secondary.vel,
                    wind_vel=wind_vec,
                    drag_k=cfg.PROJ_DRAG_K,
                    compensate_wind=ep_cfg.wind_comp,
                    target_acc=secondary.acc,
                    ciws_margin_deg=(cfg.CIWS_ELEV_STOP_MARGIN_DEG if sec_ciws else 0.0),
                )
            else:
                sec_solution = _raw_los_solution(sec_m_pos, secondary.pos)
            sec_aim_pos = sec_solution.aim_pos if sec_solution.valid else secondary.pos

        if sys_offline:
            turret_state = controller.step_offline()
        else:
            turret_state = controller.step(
                primary_pos=aim_pos,
                secondary_pos=sec_aim_pos,
                optical_trim_yaw=opt_trim_yaw,
                optical_trim_pitch=opt_trim_pitch,
                dt=dt,
                pod_ready=proj_mgr.get_pod_ready_map(),
                pod_reloading=proj_mgr.reloading,
                primary_vel=(primary.vel if primary is not None else None),
                sim_time=sim_t,
                primary_id=(primary.track_id if primary is not None else None),
            )

        active_pod = turret_state.active_pod
        sec_pod = 3 - active_pod

        if not need_render:
            if primary is not None and primary.track_id in true_positions:
                opt_checks += 1
                optical_confirmed = _fast_optical_fov(controller, active_pod, true_positions[primary.track_id])
                if optical_confirmed:
                    opt_hits += 1
                    confirmed_hostiles.add(primary.track_id)
                    optical_coast_until = sim_t + cfg.OPTICAL_COAST_S
            else:
                optical_confirmed = False

        is_latched_close = (
            primary is not None
            and primary.range_m <= cfg.OPTICAL_TERMINAL_OVERRIDE_M
            and (primary.track_id in confirmed_hostiles or primary.closing_speed_mps >= cfg.CIWS_CLOSING_THRESH_MPS)
        )
        opt_valid_now = optical_confirmed or (sim_t <= optical_coast_until) or is_latched_close

        fsm_state, should_fire = fsm.update(
            sim_time=sim_t,
            has_track=(primary is not None),
            kf_hits=(primary.hits if primary is not None else 0),
            optical_confirmed=opt_valid_now,
            solution=solution,
            boresight_err_deg=turret_state.boresight_err_deg,
            ammo_remaining=proj_mgr.ammo[active_pod],
            is_reloading=proj_mgr.reloading[active_pod],
            target_id=(primary.track_id if primary is not None else None),
            is_swapping_pod=turret_state.ambush_active,
            system_offline=sys_offline,
            ciws_active=(ciws_active and ep_cfg.use_lead),
            target_range_m=(primary.range_m if primary is not None else 20.0),
        )

        fire_rate = cfg.CIWS_FIRE_RATE_HZ if (fsm_state == FireControlState.CIWS_TERMINAL) else cfg.FIRE_RATE_HZ
        if fsm_state == FireControlState.CIWS_TERMINAL and primary is not None:
            spread_rad = cfg.PROJ_SPREAD_RAD + primary.maneuver_prob * cfg.CIWS_MAX_BRACKET_SPREAD_RAD
        else:
            spread_rad = cfg.PROJ_SPREAD_RAD

        # 1. Primary Pod Fire
        if (not sys_offline) and should_fire and proj_mgr.can_fire(active_pod, sim_t, fire_rate_hz=fire_rate):
            fe = proj_mgr.fire(
                pod=active_pod,
                sim_time=sim_t,
                target_id=(primary.track_id if primary is not None else None),
                spread_rad=spread_rad,
                fire_rate_hz=fire_rate,
            )
            if fe is not None:
                controller.apply_recoil(active_pod)
                if ep_cfg.record_video:
                    flashes.append(_MuzzleFX(fe.tube_pos, fe.launch_dir, sim_t))
                if not (ciws_active and ep_cfg.use_lead):
                    fsm.notify_round_fired(sim_t, primary.track_id if primary is not None else None)

        # 2. Simultaneous Opposite-Wing Rear-Sector Fire
        if (
            (not sys_offline)
            and ep_cfg.use_dual_pod
            and secondary is not None
            and sec_solution is not None
            and sec_solution.valid
            and sec_solution.in_envelope
            and secondary.hits >= cfg.FIRE_MIN_KF_HITS
            and turret_state.sec_boresight_err_deg <= cfg.DUAL_POD_AIM_TOL_DEG
            and proj_mgr.can_fire(sec_pod, sim_t, fire_rate_hz=cfg.FIRE_RATE_HZ)
        ):
            fe2 = proj_mgr.fire(
                pod=sec_pod,
                sim_time=sim_t,
                target_id=secondary.track_id,
                spread_rad=cfg.PROJ_SPREAD_RAD,
                fire_rate_hz=cfg.FIRE_RATE_HZ,
            )
            if fe2 is not None:
                controller.apply_recoil(sec_pod)
                sec_firing_until = sim_t + 0.25
                if ep_cfg.record_video:
                    flashes.append(_MuzzleFX(fe2.tube_pos, fe2.launch_dir, sim_t))

        # 3. Roof DOME Top-Attack APS
        if (
            (not sys_offline)
            and dome_tgt is not None
            and proj_mgr.can_fire_aps(sim_t)
        ):
            aps_sol = aps_solver.solve(
                cfg.APS_ORIGIN,
                dome_tgt.pos,
                dome_tgt.vel,
                wind_vel=wind_vec,
                drag_k=cfg.PROJ_DRAG_K,
                compensate_wind=ep_cfg.wind_comp,
                target_acc=dome_tgt.acc,
            )
            if aps_sol.valid and aps_sol.in_envelope:
                fe_aps = proj_mgr.fire_aps(aps_sol.launch_dir, sim_t, target_id=dome_tgt.track_id)
                if fe_aps is not None:
                    aps_firing_until = sim_t + 0.30
                    aps_target_pos_3d = dome_tgt.pos.copy()
                    if ep_cfg.record_video:
                        flashes.append(_MuzzleFX(fe_aps.tube_pos, fe_aps.launch_dir, sim_t, duration=0.07))

        proj_mgr.apply_aerodynamics(wind_vec, drag_k=cfg.PROJ_DRAG_K)
        mujoco.mj_step(model, data)

        hits = proj_mgr.step_and_check_hits(float(data.time), swarm)
        for h in hits:
            total_kills += 1
            if h.pod == 0:
                aps_kills += 1
            elif h.pod != active_pod:
                dual_kills += 1
            hit_log.append(h)
            confirmed_hostiles.discard(h.drone_id)
            kill_coords.append((float(h.hit_pos[0]), float(h.hit_pos[1]), float(h.hit_pos[2])))
            fsm.reset_bursts()
            if ep_cfg.record_video:
                tag = "RL-BOSS" if h.drone_id == swarm.rl_boss_id else f"T{h.drone_id}"
                splash_text = (
                    f"APS SPLASH {tag} {h.range_m:.1f}m"
                    if h.pod == 0
                    else f"SPLASH {tag} ({'AB' if h.airburst else 'HIT'}) {h.range_m:.1f}m"
                )
                splash_until = float(data.time) + 1.8
                sparks = rng.normal(0.0, 1.0, size=(7, 3))
                sparks /= np.linalg.norm(sparks, axis=1, keepdims=True)
                explosions.append(_ExplosionFX(h.hit_pos.copy(), float(data.time), sparks, airburst=h.airburst))

        if ep_cfg.record_video and (float(data.time) - last_smoke_t) >= 0.06:
            last_smoke_t = float(data.time)
            for fpos in swarm.get_falling_positions():
                smokes.append(_SmokeFX(fpos, float(data.time)))
            if emden_hp <= 0:
                smokes.append(_SmokeFX(cfg.RADOME_POS + rng.normal(0.0, 0.07, size=3), float(data.time), 0.85))

        # 25 Hz quantitative telemetry sampling
        if (step_i % telem_interval_steps) == 0:
            kf_e = float("nan")
            rad_e = float("nan")
            if primary is not None and primary.track_id in true_positions:
                tp = true_positions[primary.track_id]
                kf_e = float(np.linalg.norm(primary.pos - tp))
                kf_errs.append(kf_e)
                raw_tr = radar._tracks.get(primary.track_id)
                if raw_tr is not None and hasattr(raw_tr, "prev_meas_pos"):
                    rad_e = float(np.linalg.norm(raw_tr.prev_meas_pos - tp))
                    radar_errs.append(rad_e)
                if turret_state.boresight_err_deg < 170.0:
                    bs_errs.append(turret_state.boresight_err_deg)

            if ep_cfg.log_timeseries:
                ts["t"].append(float(data.time))
                ts["kf_err_m"].append(kf_e)
                ts["radar_err_m"].append(rad_e)
                ts["boresight_err_deg"].append(
                    turret_state.boresight_err_deg if turret_state.boresight_err_deg < 170.0 else float("nan")
                )
                ts["yaw_deg"].append(math.degrees(turret_state.yaw_rad))
                ts["cmd_yaw_deg"].append(math.degrees(controller._cmd_yaw))
                ts["active_pod"].append(float(turret_state.active_pod))
                ts["hp"].append(float(emden_hp))

        # Rendered optical tracking & 5-view MP4 capture
        if need_render and (step_i % optics_interval_steps) == 0:
            now_sim = float(data.time)
            pod_renderer.update_scene(data, camera=cfg.CAM_WING1)
            img1_raw = cv2.cvtColor(pod_renderer.render(), cv2.COLOR_RGB2BGR)
            pod_renderer.update_scene(data, camera=cfg.CAM_WING2)
            img2_raw = cv2.cvtColor(pod_renderer.render(), cv2.COLOR_RGB2BGR)
            if ep_cfg.record_video and has_dome_cam:
                pod_renderer.update_scene(data, camera=cfg.CAM_DOME)
                img_dome_raw = cv2.cvtColor(pod_renderer.render(), cv2.COLOR_RGB2BGR)

            track_w1 = primary if active_pod == 1 else secondary
            track_w2 = primary if active_pod == 2 else secondary

            opt1 = vision.track_camera(data, cfg.CAM_WING1, img1_raw, track_w1, allow_yolo=(active_pod == 1))
            opt2 = vision.track_camera(data, cfg.CAM_WING2, img2_raw, track_w2, allow_yolo=(active_pod == 2))
            active_opt = opt1 if active_pod == 1 else opt2

            if primary is not None:
                opt_checks += 1
            optical_confirmed = (active_opt.det_uv is not None) and (primary is not None)
            if optical_confirmed:
                opt_hits += 1
                confirmed_hostiles.add(primary.track_id)
                optical_coast_until = now_sim + cfg.OPTICAL_COAST_S
                opt_trim_yaw = 0.72 * opt_trim_yaw + 0.28 * float(np.clip(active_opt.cue_d_yaw_rad, -0.03, 0.03))
                opt_trim_pitch = 0.72 * opt_trim_pitch + 0.28 * float(np.clip(active_opt.cue_d_pitch_rad, -0.03, 0.03))
                if active_opt.source == "YOLO26n" and active_opt.conf > 0.0:
                    yolo_confs.append(active_opt.conf)
            else:
                opt_trim_yaw *= 0.85
                opt_trim_pitch *= 0.85

            if vision.use_yolo and vision.yolo is not None and vision.yolo.last_ms > 0.0:
                yolo_lat_ms.append(vision.yolo.last_ms)

            if ep_cfg.record_video and video_writer is not None:
                sec_firing_now = (now_sim <= sec_firing_until)
                aps_firing_now = (now_sim <= aps_firing_until)

                flashes = [f for f in flashes if (now_sim - f.start_t) <= f.duration]
                explosions = [e for e in explosions if (now_sim - e.start_t) <= e.duration]
                smokes = [s for s in smokes if (now_sim - s.start_t) <= s.duration]

                arena_cam.azimuth = (130.0 + 9.0 * now_sim) % 360.0
                arena_renderer.update_scene(data, camera=arena_cam)

                active_muzzle, _ = controller.get_muzzle_pose(active_pod)
                sec_muzzle, _ = controller.get_muzzle_pose(sec_pod)
                traj_pts = None
                if ep_cfg.show_3d_overlays and emden_hp > 0 and solution is not None and solution.valid:
                    traj_pts = solver.predict_trajectory(
                        active_muzzle, solution.launch_dir, solution.tof_s,
                        wind_vel=wind_vec, drag_k=cfg.PROJ_DRAG_K, n_segments=8,
                    )
                _inject_arena_vfx(
                    arena_renderer.scene, now_sim, active_muzzle,
                    primary.pos if primary is not None else None,
                    solution, traj_pts, fsm_state, ep_cfg.wind_comp,
                    flashes, explosions, smokes, ep_cfg.show_3d_overlays, sys_offline,
                    sec_muzzle_pos=sec_muzzle,
                    sec_target_pos=(secondary.pos if secondary is not None else None),
                    sec_firing=sec_firing_now,
                    aps_target_pos=(aps_target_pos_3d if aps_firing_now else None),
                )
                arena_bgr = cv2.cvtColor(arena_renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.rectangle(arena_bgr, (0, 0), (360, 22), (10, 14, 18), -1)
                cv2.putText(
                    arena_bgr,
                    f"3D ARENA | W{active_pod} | RDS:{proj_mgr.total_fired}",
                    (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 235, 215), 1,
                )

                active_splash = splash_text if now_sim <= splash_until else None
                rl_id = swarm.rl_boss_id if swarm.is_rl_boss_active() else None
                dmg_flash = max(0.0, (damage_flash_until - now_sim) / 0.45)

                sol_w1 = solution if active_pod == 1 else sec_solution
                sol_w2 = solution if active_pod == 2 else sec_solution

                hud1 = vision.draw_pod_hud(
                    img1_raw, 1, active_pod == 1, opt1, track_w1, turret_state,
                    fsm_state=fsm_state if active_pod == 1 else None,
                    solution=sol_w1, ammo=proj_mgr.ammo[1], tubes=proj_mgr.tubes[1],
                    last_fired=proj_mgr.last_fired_tube[1],
                    reload_prog=proj_mgr.get_reload_progress(1, now_sim),
                    sim_time=now_sim, splash_text=active_splash, data=data,
                    rl_boss_id=rl_id, wind_comp_on=ep_cfg.wind_comp,
                    emden_hp=emden_hp, damage_flash=dmg_flash,
                    sec_firing=(sec_firing_now and active_pod != 1),
                )
                hud2 = vision.draw_pod_hud(
                    img2_raw, 2, active_pod == 2, opt2, track_w2, turret_state,
                    fsm_state=fsm_state if active_pod == 2 else None,
                    solution=sol_w2, ammo=proj_mgr.ammo[2], tubes=proj_mgr.tubes[2],
                    last_fired=proj_mgr.last_fired_tube[2],
                    reload_prog=proj_mgr.get_reload_progress(2, now_sim),
                    sim_time=now_sim, splash_text=active_splash, data=data,
                    rl_boss_id=rl_id, wind_comp_on=ep_cfg.wind_comp,
                    emden_hp=emden_hp, damage_flash=dmg_flash,
                    sec_firing=(sec_firing_now and active_pod != 2),
                )

                zen_hud = vision.draw_dome_hud(
                    img_dome_raw, data, tracks,
                    aps_ammo=proj_mgr.aps_ammo,
                    aps_target_id=(dome_tgt.track_id if dome_tgt is not None else None),
                    aps_firing=aps_firing_now,
                    sim_time=now_sim, size=240, emden_hp=emden_hp,
                )

                live_proj = [data.qpos[s.qpos_adr : s.qpos_adr + 3].copy() for s in proj_mgr.slots if s.active]
                ppi = vision.draw_radar_ppi(
                    tracks, primary.track_id if primary else None, turret_state,
                    size=240, sim_time=now_sim, wave_num=1,
                    kills=total_kills, breaches=total_hits_taken,
                    shots_fired=proj_mgr.total_fired, weapons_free=True,
                    projectile_positions=live_proj, wind_vec=wind_vec,
                    wind_comp_on=ep_cfg.wind_comp, rl_boss_id=rl_id,
                )

                header = _draw_replay_header(
                    840, ep_cfg.scenario, emden_hp, total_kills, total_spawned,
                    vision.detector_status_text(), wind.label(),
                    ep_cfg.use_lead, ep_cfg.wind_comp, now_sim,
                )
                row1 = np.hstack((arena_bgr, zen_hud, ppi))   # 360 + 240 + 240 = 840 x 240
                row2 = np.hstack((hud1, hud2))                # 420 + 420 = 840 x 315
                video_writer.append_bgr(np.vstack((header, row1, row2)))  # 840 x 600

        done_condition = (swarm.active_count() == 0) or (emden_hp <= 0)
        if done_condition:
            if grace_end_t is None:
                grace_end_t = float(data.time) + (1.0 if ep_cfg.record_video else 0.05)
            elif float(data.time) >= grace_end_t:
                break

    if video_writer is not None:
        video_writer.close()
    if pod_renderer is not None:
        pod_renderer.close()
    if arena_renderer is not None:
        arena_renderer.close()

    rounds = proj_mgr.total_fired
    kill_rate = (100.0 * total_kills / max(total_spawned, 1))
    hit_eff = (100.0 * total_kills / rounds) if rounds > 0 else 0.0
    rpk = (rounds / float(total_kills)) if total_kills > 0 else float(rounds)
    avg_rng = float(np.mean([h.range_m for h in hit_log])) if hit_log else 0.0
    det_mode = (
        ("YOLO26n" if (vision is not None and vision.use_yolo) else "CV-BLOB")
        if need_render
        else "FAST-GEOM"
    )

    return EpisodeResult(
        scenario=ep_cfg.scenario,
        seed=ep_cfg.seed,
        total_spawned=total_spawned,
        kills=total_kills,
        aps_kills=aps_kills,
        dual_kills=dual_kills,
        kill_rate=kill_rate,
        hits_taken=total_hits_taken,
        emden_hp_end=emden_hp,
        survived=(emden_hp > 0),
        rounds_fired=rounds,
        hit_efficiency=hit_eff,
        rounds_per_kill=rpk,
        avg_kill_range_m=avg_rng,
        mean_kf_err_m=float(np.mean(kf_errs)) if kf_errs else 0.0,
        mean_radar_err_m=float(np.mean(radar_errs)) if radar_errs else 0.0,
        mean_boresight_err_deg=float(np.mean(bs_errs)) if bs_errs else 0.0,
        opt_lock_rate=(100.0 * opt_hits / opt_checks) if opt_checks > 0 else 0.0,
        mean_yolo_conf=float(np.mean(yolo_confs)) if yolo_confs else 0.0,
        mean_yolo_ms=float(np.mean(yolo_lat_ms)) if yolo_lat_ms else 0.0,
        detector_mode=det_mode,
        sim_duration_s=float(data.time),
        wall_time_s=time.perf_counter() - t_wall0,
        video_path=out_path,
        kill_coords=kill_coords,
        impact_coords=impact_coords,
        telemetry=ts if ep_cfg.log_timeseries else {},
    )