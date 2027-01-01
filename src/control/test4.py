'''
phase 4 with c2 console
'''
import os
import sys
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import cv2
import numpy as np
import mujoco
import mujoco.viewer

import worldconfig as cfg
from sim_world.swarm import DroneSwarm
from sim_world.projectiles import ProjectileManager, HitEvent
from sim_world.wind import WindField
from percept.radars import SearchRadar
from percept.camvision import OpticalTracker
from control.controller import TurretController
from control.ballistics import BallisticSolver, EngagementDoctrine, FireControlFSM, FireControlState
from control.manualcontrol import ManualInputController

MAIN_WIN = "EMDEN C-UAS | AI C2 BATTLE CONSOLE"
FPV_WIN = "RED-TEAM FPV COCKPIT (T5)"
TOP_BAR_H = 38


@dataclass
class MuzzleFlashFX:
    pos: np.ndarray
    direction: np.ndarray
    start_t: float
    duration: float = 0.045


@dataclass
class ExplosionFX:
    pos: np.ndarray
    start_t: float
    spark_dirs: np.ndarray
    scale: float = 1.0
    duration: float = 0.45
    airburst: bool = False


@dataclass
class SmokePuffFX:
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


def render_3d_tactical_vfx(
    viewer,
    sim_t: float,
    muzzle_pos: np.ndarray,
    primary_pos: Optional[np.ndarray],
    solution,
    traj_pts: Optional[List[np.ndarray]],
    fsm_state: FireControlState,
    wind_comp_on: bool,
    flashes: List[MuzzleFlashFX],
    explosions: List[ExplosionFX],
    smokes: List[SmokePuffFX],
    show_overlays: bool = True,
    system_offline: bool = False,
) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0

    if show_overlays and (not system_offline) and primary_pos is not None:
        if fsm_state in (FireControlState.FIRING, FireControlState.CIWS_TERMINAL):
            lcol = [1.0, 0.22, 0.15, 0.44]
        elif fsm_state == FireControlState.AMBUSH_SWAP:
            lcol = [1.0, 0.72, 0.10, 0.48]
        elif fsm_state == FireControlState.AUTH_REQ:
            lcol = [1.0, 0.78, 0.10, 0.45]
        elif fsm_state == FireControlState.LEAD_CONVERGED:
            lcol = [0.15, 0.95, 0.35, 0.32]
        else:
            lcol = [1.0, 0.78, 0.12, 0.22]
        _scn_capsule(scn, muzzle_pos, primary_pos, 0.004, lcol)

        if solution is not None and solution.valid:
            _scn_sphere(scn, solution.intercept_pos, 0.075, [0.15, 0.90, 1.0, 0.50])
            if traj_pts and len(traj_pts) >= 2:
                tcol = [0.12, 0.90, 1.0, 0.42] if wind_comp_on else [1.0, 0.38, 0.15, 0.45]
                for i in range(len(traj_pts) - 1):
                    _scn_capsule(scn, traj_pts[i], traj_pts[i + 1], 0.006, tcol)

    for fx in flashes:
        u = (sim_t - fx.start_t) / fx.duration
        if 0.0 <= u <= 1.0:
            tip = fx.pos + fx.direction * (0.14 * (1.0 - 0.3 * u))
            _scn_capsule(scn, fx.pos, tip, 0.014 * (1.0 - 0.5 * u), [1.0, 0.72, 0.18, 0.85 * (1.0 - u)])

    for ex in explosions:
        u = (sim_t - ex.start_t) / ex.duration
        if 0.0 <= u <= 1.0:
            alpha = max(0.0, 0.88 * (1.0 - u))
            r = ex.scale * (0.14 + 0.28 * math.sin(min(1.0, u * 1.6) * math.pi * 0.5))
            if ex.airburst:
                _scn_sphere(scn, ex.pos, r * 0.65, [1.0, 0.96, 0.82, alpha])
                _scn_sphere(scn, ex.pos, r * 1.20, [0.95, 0.82, 0.55, alpha * 0.36])
            else:
                _scn_sphere(scn, ex.pos, r * 0.55, [1.0, 0.95, 0.70, alpha])
                _scn_sphere(scn, ex.pos, r, [1.0, 0.40, 0.06, alpha * 0.60])
            for dvec in ex.spark_dirs:
                sp = ex.pos + dvec * (1.5 * ex.scale * u) + np.array([0.0, 0.0, -1.6 * u * u])
                _scn_sphere(scn, sp, 0.024 * ex.scale * (1.0 - 0.5 * u), [1.0, 0.78, 0.25, alpha])

    for sm in smokes:
        u = (sim_t - sm.start_t) / sm.duration
        if 0.0 <= u <= 1.0:
            rise = np.array([0.0, 0.0, 0.45 * u])
            _scn_sphere(scn, sm.pos + rise, 0.055 + 0.11 * u, [0.18, 0.18, 0.20, 0.48 * (1.0 - u)])


def pick_targets(tracks, forced_id: Optional[int]):
    if not tracks:
        return None, None
    primary = tracks[0]
    if forced_id is not None:
        for tr in tracks:
            if tr.track_id == forced_id:
                primary = tr
                break
    secondary = None
    for tr in tracks:
        if tr.track_id != primary.track_id:
            secondary = tr
            break
    return primary, secondary


def close_window_safe(name: str) -> None:
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


def main():
    model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=cfg.RENDER_H, width=cfg.RENDER_W)

    swarm = DroneSwarm(model, data, seed=7)
    rl_ready = swarm.load_rl_policy(cfg.RL_RED_ONNX_PATH)
    proj_mgr = ProjectileManager(model, data, seed=101)
    wind = WindField(preset_idx=2, bearing_deg=90.0, gusts_enabled=True)
    radar = SearchRadar(seed=42)
    controller = TurretController(model, data)
    solver = BallisticSolver()
    fsm = FireControlFSM(doctrine=EngagementDoctrine.AUTO)
    vision = OpticalTracker(model, width=cfg.RENDER_W, height=cfg.RENDER_H, enable_yolo=True)
    vfx_rng = np.random.default_rng(99)

    total_w = cfg.RENDER_W * 2 + cfg.RENDER_H
    manual_inp = ManualInputController(
        ppi_x_offset=cfg.RENDER_W * 2,
        ppi_y_offset=TOP_BAR_H,
        ppi_size=cfg.RENDER_H,
    )

    cv2.namedWindow(MAIN_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(MAIN_WIN, manual_inp.on_mouse)

    wave_num = 1
    auto_waves = True
    wind_comp_on = True
    fpv_mode = False
    show_3d_overlays = True
    rl_substep_acc = 0

    emden_hp = cfg.EMDEN_MAX_HP
    damage_flash_until = -1.0

    swarm.spawn_combat_wave(wave_num, reserve_fpv=False)
    mujoco.mj_forward(model, data)

    forced_target_id: Optional[int] = None
    opt_trim_yaw = 0.0
    opt_trim_pitch = 0.0
    optical_confirmed = False
    optical_coast_until = -1.0
    last_primary_id: Optional[int] = None

    total_kills = 0
    total_hits_taken = 0
    hit_log: List[HitEvent] = []
    splash_text: Optional[str] = None
    splash_until = -1.0
    wave_cleared_at: Optional[float] = None
    click_ripples: List[Tuple[float, float, float]] = []

    flashes: List[MuzzleFlashFX] = []
    explosions: List[ExplosionFX] = []
    smokes: List[SmokePuffFX] = []
    last_smoke_t = 0.0

    img1_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    img2_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    img_fpv_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    frame_idx = 0

    print("=== EMDEN C-UAS | IMM TRACKER + AHEAD AIRBURST + CIWS TERMINAL DEFENSE ===")
    print(f"Optical AI : {'YOLO26n ONNX ACTIVE' if vision.use_yolo else 'CV-BLOB'}")
    print(f"RL Red-Team: {'PPO ONNX READY ([X] to spawn)' if rl_ready else 'Not trained yet'}")
    print("GNC Stack  : 2-Model IMM (CV + High-G Singer) | 95 m/s AHEAD Airburst (0.58m) | 16 Hz CIWS Terminal")
    print("Controls   : [Y] YOLO/CV | [X] RL-Boss | [P/O] FPV | [1/2/3] Doctrine | [K] WindComp | [N] Repair/Wave")

    target_frame_dt = 1.0 / 60.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 1.4]
        viewer.cam.distance = 11.0
        viewer.cam.elevation = -19.0
        viewer.cam.azimuth = 132.0

        prev_wall = time.perf_counter()
        sim_accum = 0.0

        while viewer.is_running():
            frame_start = time.perf_counter()
            wall_dt = min(frame_start - prev_wall, 0.05)
            prev_wall = frame_start
            sim_accum += wall_dt

            n_substeps = max(1, int(sim_accum / model.opt.timestep))
            sim_accum -= n_substeps * model.opt.timestep

            rws_in = manual_inp.poll_rws() if fsm.doctrine == EngagementDoctrine.RWS else None
            fpv_in = manual_inp.poll_fpv() if (fpv_mode and fsm.doctrine != EngagementDoctrine.RWS) else None

            primary = None
            secondary = None
            tracks = []
            solution = None
            fsm_state = FireControlState.SEARCH
            turret_state = None
            wind_vec = wind.get_wind(float(data.time))

            for _ in range(n_substeps):
                sim_t = float(data.time)
                dt = model.opt.timestep
                wind_vec = wind.get_wind(sim_t)
                sys_offline = (emden_hp <= 0)

                if not sys_offline:
                    for reloaded_pod in proj_mgr.update_reloads(sim_t):
                        print(f"[t={sim_t:6.2f}s] POD W{reloaded_pod} RELOAD COMPLETE (36/36 READY)")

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

                if fpv_in is not None and swarm.is_fpv_active():
                    swarm.set_fpv_controls(
                        fpv_in.fwd, fpv_in.strafe, fpv_in.climb, fpv_in.yaw_rate, fpv_in.boost, dt
                    )
                elif swarm.is_fpv_active():
                    swarm.set_fpv_controls(0.0, 0.0, 0.0, 0.0, False, dt)

                swarm.apply_flight_forces()
                for imp in swarm.last_impacts:
                    total_hits_taken += 1
                    emden_hp = max(0, emden_hp - imp.damage)
                    damage_flash_until = sim_t + 0.45
                    controller.apply_impact_shock(imp.impact_vel)

                    sparks = vfx_rng.normal(0.0, 1.0, size=(10, 3))
                    sparks[:, 2] = np.abs(sparks[:, 2])
                    sparks /= np.linalg.norm(sparks, axis=1, keepdims=True)
                    explosions.append(ExplosionFX(imp.impact_pos.copy(), sim_t, sparks, scale=1.9, duration=0.65))

                    tag = "RL-BOSS" if imp.drone_id == swarm.rl_boss_id else (
                        "FPV-T5" if (imp.drone_id == cfg.FPV_DRONE_ID and fpv_mode) else f"T{imp.drone_id}"
                    )
                    splash_text = f"IMPACT {tag} | HP:{emden_hp}%"
                    splash_until = sim_t + 2.2
                    print(
                        f"[t={sim_t:6.2f}s] DIRECT KAMIKAZE HIT by {tag}! "
                        f"Emden HP: {emden_hp}/{cfg.EMDEN_MAX_HP}%"
                    )
                    if emden_hp <= 0:
                        print("=== EMDEN TURRET DESTROYED (SYS OFFLINE) — PRESS [N] TO REPAIR & RESTART ===")

                sys_offline = (emden_hp <= 0)
                tracks = radar.step(sim_t, swarm.get_active_positions())
                primary, secondary = pick_targets(tracks, forced_target_id)

                if primary is None or primary.track_id != last_primary_id:
                    opt_trim_yaw = 0.0
                    opt_trim_pitch = 0.0
                    optical_confirmed = False
                    optical_coast_until = -1.0
                    fsm.converged_since = None
                    fsm.reset_bursts()
                    last_primary_id = primary.track_id if primary is not None else None

                aim_pos = None
                target_omega = 0.0
                ciws_active = False
                if primary is not None and (not sys_offline):
                    ciws_active = (
                        primary.range_m <= cfg.CIWS_RANGE_THRESH_M
                        or primary.closing_speed_mps >= cfg.CIWS_CLOSING_THRESH_MPS
                    )
                    px, py = float(primary.pos[0]), float(primary.pos[1])
                    target_omega = float(
                        (px * float(primary.vel[1]) - py * float(primary.vel[0])) / max(px * px + py * py, 0.5)
                    )
                    muzzle_pos, _ = controller.get_muzzle_pose(controller.active_pod)
                    solution = solver.solve(
                        muzzle_pos,
                        primary.pos,
                        primary.vel,
                        wind_vel=wind_vec,
                        drag_k=cfg.PROJ_DRAG_K,
                        compensate_wind=wind_comp_on,
                        target_acc=primary.acc,
                    )
                    aim_pos = solution.aim_pos if solution.valid else primary.pos
                else:
                    solution = None

                sec_pos = secondary.pos if secondary is not None else None

                if sys_offline:
                    turret_state = controller.step_offline()
                elif fsm.doctrine == EngagementDoctrine.RWS and rws_in is not None:
                    turret_state = controller.step_manual(
                        yaw_cmd=rws_in.yaw_cmd,
                        pitch_cmd=rws_in.pitch_cmd,
                        fast=rws_in.fast,
                        dt=dt,
                        pod_ready=proj_mgr.get_pod_ready_map(),
                        pod_reloading=proj_mgr.reloading,
                        ref_aim_pos=aim_pos,
                    )
                else:
                    turret_state = controller.step(
                        primary_pos=aim_pos,
                        secondary_pos=sec_pos,
                        optical_trim_yaw=opt_trim_yaw,
                        optical_trim_pitch=opt_trim_pitch,
                        dt=dt,
                        pod_ready=proj_mgr.get_pod_ready_map(),
                        pod_reloading=proj_mgr.reloading,
                        primary_vel=(primary.vel if primary is not None else None),
                        sim_time=sim_t,
                    )

                active_pod = turret_state.active_pod
                opt_valid_now = optical_confirmed or (sim_t <= optical_coast_until)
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
                    ciws_active=ciws_active,
                )

                if (not sys_offline) and fsm.doctrine == EngagementDoctrine.RWS and rws_in is not None and rws_in.fire:
                    should_fire = (not proj_mgr.reloading[active_pod]) and (proj_mgr.ammo[active_pod] > 0)
                    if should_fire:
                        fsm_state = FireControlState.FIRING

                fire_rate = cfg.CIWS_FIRE_RATE_HZ if (fsm_state == FireControlState.CIWS_TERMINAL) else cfg.FIRE_RATE_HZ
                if fsm_state == FireControlState.CIWS_TERMINAL and primary is not None:
                    spread_rad = cfg.PROJ_SPREAD_RAD + primary.maneuver_prob * cfg.CIWS_MAX_BRACKET_SPREAD_RAD
                else:
                    spread_rad = cfg.PROJ_SPREAD_RAD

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
                        flashes.append(MuzzleFlashFX(fe.tube_pos, fe.launch_dir, sim_t))

                        if fsm.doctrine != EngagementDoctrine.RWS and (not ciws_active):
                            burst_done = fsm.notify_round_fired(
                                sim_t, primary.track_id if primary is not None else None
                            )
                            if (
                                burst_done
                                and primary is not None
                                and fsm.consec_bursts_on_target >= cfg.AMBUSH_MAX_CONSEC_BURSTS
                                and abs(target_omega) >= cfg.AMBUSH_CROSSING_RATE_RADS
                            ):
                                if controller.request_ambush_swap(
                                    sim_t, target_omega, proj_mgr.get_pod_ready_map()
                                ):
                                    fsm.reset_bursts()
                                    print(
                                        f"[t={sim_t:6.2f}s] FRONT AMBUSH SWAP -> W{controller.active_pod} "
                                        f"vs T{primary.track_id}"
                                    )

                        if proj_mgr.reloading[active_pod]:
                            print(f"[t={sim_t:6.2f}s] POD W{active_pod} EMPTY -> AUTO-RELOADING (2.0s)")

                proj_mgr.apply_aerodynamics(wind_vec, drag_k=cfg.PROJ_DRAG_K)
                mujoco.mj_step(model, data)

                hits = proj_mgr.step_and_check_hits(float(data.time), swarm)
                for h in hits:
                    total_kills += 1
                    hit_log.append(h)
                    fsm.reset_bursts()
                    if h.drone_id == swarm.rl_boss_id:
                        tag = "RL-BOSS"
                    elif h.drone_id == cfg.FPV_DRONE_ID and fpv_mode:
                        tag = "FPV-T5"
                    else:
                        tag = f"T{h.drone_id}"
                    mode_tag = "AIRBURST" if h.airburst else "DIRECT"
                    splash_text = f"SPLASH {tag} ({'AB' if h.airburst else 'HIT'}) {h.range_m:.1f}m"
                    splash_until = float(data.time) + 1.8
                    sparks = vfx_rng.normal(0.0, 1.0, size=(7, 3))
                    sparks /= np.linalg.norm(sparks, axis=1, keepdims=True)
                    explosions.append(
                        ExplosionFX(h.hit_pos.copy(), float(data.time), sparks, airburst=h.airburst)
                    )
                    if forced_target_id == h.drone_id:
                        forced_target_id = None
                    print(
                        f"[t={h.sim_time:6.2f}s] SPLASH [{mode_tag}]! {tag} DOWN by W{h.pod} "
                        f"at {h.range_m:.1f}m (TOF {h.tof_s:.2f}s) | Rds:{proj_mgr.total_fired}"
                    )

                if (float(data.time) - last_smoke_t) >= 0.06:
                    last_smoke_t = float(data.time)
                    for fpos in swarm.get_falling_positions():
                        smokes.append(SmokePuffFX(fpos, float(data.time)))
                    if emden_hp <= 0:
                        jitter = vfx_rng.normal(0.0, 0.08, size=3)
                        smokes.append(SmokePuffFX(cfg.RADOME_POS + jitter, float(data.time), duration=0.85))
                    elif emden_hp <= 35 and vfx_rng.random() < 0.45:
                        jitter = vfx_rng.normal(0.0, 0.06, size=3)
                        smokes.append(SmokePuffFX(cfg.RADOME_POS + jitter, float(data.time), duration=0.55))

                if auto_waves and (not sys_offline) and swarm.active_count() == 0:
                    if wave_cleared_at is None:
                        wave_cleared_at = float(data.time)
                        proj_mgr.start_reload_all(float(data.time))
                        print(f"=== WAVE {wave_num} NEUTRALIZED! Reloading -> Next wave in 2.2s ===")
                    elif (float(data.time) - wave_cleared_at) >= 2.2:
                        wave_num += 1
                        wave_cleared_at = None
                        proj_mgr.instant_reload_all()
                        radar.reset()
                        fsm.reset()
                        forced_target_id = None
                        n_spawn = swarm.spawn_combat_wave(wave_num, reserve_fpv=fpv_mode)
                        print(f"\n=== WAVE {wave_num} LAUNCHED ({n_spawn} hostile UAS) ===")
                else:
                    wave_cleared_at = None

            now_sim = float(data.time)

            for ev in manual_inp.pop_clicks():
                if ev.kind == "spawn":
                    did = swarm.spawn_at_xy(
                        ev.world_x, ev.world_y,
                        pattern_name=manual_inp.spawn_type,
                        reserve_fpv=fpv_mode,
                    )
                    if did is not None:
                        click_ripples.append((ev.world_x, ev.world_y, now_sim))
                        print(
                            f"[t={now_sim:6.2f}s] PPI SPAWN -> T{did} ({manual_inp.spawn_type}) "
                            f"at ({ev.world_x:+.1f}m, {ev.world_y:+.1f}m)"
                        )
                    else:
                        print("All drone slots active — press [C] to clear.")
                elif ev.kind == "designate":
                    nearest = None
                    best_d = 3.5
                    for tr in tracks:
                        d = math.hypot(float(tr.pos[0]) - ev.world_x, float(tr.pos[1]) - ev.world_y)
                        if d < best_d:
                            best_d = d
                            nearest = tr
                    if nearest is not None:
                        forced_target_id = nearest.track_id
                        print(f"[t={now_sim:6.2f}s] PPI DESIGNATED PRIORITY -> T{forced_target_id}")
                    else:
                        forced_target_id = None
                        print(f"[t={now_sim:6.2f}s] PPI AUTO THREAT RANKING RESTORED")

            flashes = [f for f in flashes if (now_sim - f.start_t) <= f.duration]
            explosions = [e for e in explosions if (now_sim - e.start_t) <= e.duration]
            smokes = [s for s in smokes if (now_sim - s.start_t) <= s.duration]
            click_ripples = [r for r in click_ripples if (now_sim - r[2]) <= 0.65]

            active_muzzle, _ = controller.get_muzzle_pose(turret_state.active_pod)
            traj_pts = None
            if show_3d_overlays and emden_hp > 0 and solution is not None and solution.valid:
                traj_pts = solver.predict_trajectory(
                    active_muzzle,
                    solution.launch_dir,
                    solution.tof_s,
                    wind_vel=wind_vec,
                    drag_k=cfg.PROJ_DRAG_K,
                    n_segments=8,
                )

            with viewer.lock():
                render_3d_tactical_vfx(
                    viewer,
                    now_sim,
                    active_muzzle,
                    primary.pos if primary is not None else None,
                    solution,
                    traj_pts,
                    fsm_state,
                    wind_comp_on,
                    flashes,
                    explosions,
                    smokes,
                    show_overlays=show_3d_overlays,
                    system_offline=(emden_hp <= 0),
                )
            viewer.sync()

            frame_idx += 1
            if turret_state.active_pod == 1 or (frame_idx % 2 == 0):
                renderer.update_scene(data, camera=cfg.CAM_WING1)
                img1_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if turret_state.active_pod == 2 or (frame_idx % 2 == 1):
                renderer.update_scene(data, camera=cfg.CAM_WING2)
                img2_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            track_w1 = primary if turret_state.active_pod == 1 else secondary
            track_w2 = primary if turret_state.active_pod == 2 else secondary

            opt1 = vision.track_camera(
                data, cfg.CAM_WING1, img1_raw, track_w1, allow_yolo=(turret_state.active_pod == 1)
            )
            opt2 = vision.track_camera(
                data, cfg.CAM_WING2, img2_raw, track_w2, allow_yolo=(turret_state.active_pod == 2)
            )

            active_opt = opt1 if turret_state.active_pod == 1 else opt2
            optical_confirmed = (active_opt.det_uv is not None) and (primary is not None)
            if optical_confirmed:
                optical_coast_until = now_sim + cfg.OPTICAL_COAST_S
                opt_trim_yaw = 0.70 * opt_trim_yaw + 0.30 * float(np.clip(active_opt.cue_d_yaw_rad, -0.035, 0.035))
                opt_trim_pitch = 0.70 * opt_trim_pitch + 0.30 * float(np.clip(active_opt.cue_d_pitch_rad, -0.035, 0.035))
            else:
                opt_trim_yaw *= 0.85
                opt_trim_pitch *= 0.85

            active_splash = splash_text if now_sim <= splash_until else None
            fpv_marker_id = cfg.FPV_DRONE_ID if fpv_mode else None
            rl_marker_id = swarm.rl_boss_id if swarm.is_rl_boss_active() else None
            dmg_flash = max(0.0, (damage_flash_until - now_sim) / 0.45)

            hud1 = vision.draw_pod_hud(
                img1_raw, 1, turret_state.active_pod == 1, opt1, track_w1, turret_state,
                fsm_state=fsm_state if turret_state.active_pod == 1 else None,
                solution=solution if turret_state.active_pod == 1 else None,
                ammo=proj_mgr.ammo[1],
                tubes=proj_mgr.tubes[1],
                last_fired=proj_mgr.last_fired_tube[1],
                reload_prog=proj_mgr.get_reload_progress(1, now_sim),
                sim_time=now_sim,
                splash_text=active_splash,
                data=data,
                fpv_id=fpv_marker_id,
                rl_boss_id=rl_marker_id,
                wind_comp_on=wind_comp_on,
                emden_hp=emden_hp,
                damage_flash=dmg_flash,
            )
            hud2 = vision.draw_pod_hud(
                img2_raw, 2, turret_state.active_pod == 2, opt2, track_w2, turret_state,
                fsm_state=fsm_state if turret_state.active_pod == 2 else None,
                solution=solution if turret_state.active_pod == 2 else None,
                ammo=proj_mgr.ammo[2],
                tubes=proj_mgr.tubes[2],
                last_fired=proj_mgr.last_fired_tube[2],
                reload_prog=proj_mgr.get_reload_progress(2, now_sim),
                sim_time=now_sim,
                splash_text=active_splash,
                data=data,
                fpv_id=fpv_marker_id,
                rl_boss_id=rl_marker_id,
                wind_comp_on=wind_comp_on,
                emden_hp=emden_hp,
                damage_flash=dmg_flash,
            )

            live_proj_pos = [
                data.qpos[s.qpos_adr : s.qpos_adr + 3].copy()
                for s in proj_mgr.slots
                if s.active
            ]
            ppi = vision.draw_radar_ppi(
                tracks,
                primary.track_id if primary else None,
                turret_state,
                size=cfg.RENDER_H,
                sim_time=now_sim,
                wave_num=wave_num,
                kills=total_kills,
                breaches=total_hits_taken,
                shots_fired=proj_mgr.total_fired,
                weapons_free=fsm.weapons_free,
                projectile_positions=live_proj_pos,
                wind_vec=wind_vec,
                wind_comp_on=wind_comp_on,
                fpv_id=fpv_marker_id,
                rl_boss_id=rl_marker_id,
                click_ripples=click_ripples,
            )

            header = vision.draw_c2_header(
                total_w, fsm.doctrine, wind.label(), wind_comp_on,
                manual_inp.spawn_type, swarm.is_fpv_active(), auto_waves,
                detector_txt=vision.detector_status_text(),
                rl_boss_active=swarm.is_rl_boss_active(),
                emden_hp=emden_hp,
            )
            footer = vision.draw_c2_footer(total_w, fsm.doctrine, swarm.is_fpv_active())
            console = np.vstack((header, np.hstack((hud1, hud2, ppi)), footer))
            cv2.imshow(MAIN_WIN, console)

            if fpv_mode:
                renderer.update_scene(data, camera=cfg.CAM_FPV)
                img_fpv_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                telem = swarm.get_fpv_telemetry()

                fpv_incoming = any(s.active and s.target_id == cfg.FPV_DRONE_ID for s in proj_mgr.slots)
                is_fpv_pri = (primary is not None and primary.track_id == cfg.FPV_DRONE_ID)
                is_fpv_tracked = any(tr.track_id == cfg.FPV_DRONE_ID for tr in tracks)

                if emden_hp <= 0:
                    rwr = "CLEAR"
                elif fpv_incoming or (
                    is_fpv_pri and fsm_state in (FireControlState.FIRING, FireControlState.CIWS_TERMINAL)
                ):
                    rwr = "INCOMING"
                elif is_fpv_pri and (
                    optical_confirmed
                    or fsm_state in (
                        FireControlState.OPTICAL_LOCK,
                        FireControlState.LEAD_CONVERGED,
                        FireControlState.AUTH_REQ,
                    )
                ):
                    rwr = "LOCKED"
                elif is_fpv_tracked:
                    rwr = "TRACKED"
                else:
                    rwr = "CLEAR"

                fpv_hud = vision.draw_fpv_hud(img_fpv_raw, telem, rwr, wind.label(), now_sim)
                cv2.imshow(FPV_WIN, fpv_hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("y"):
                mode_name = vision.toggle_detector()
                print(f"[OPTICS] Switched Stage-2 detector -> {mode_name}")
            elif key == ord("x"):
                rid = swarm.spawn_rl_boss(reserve_fpv=fpv_mode)
                if rid is not None:
                    print(f"[t={now_sim:6.2f}s] PPO KAMIKAZE BOSS SPAWNED -> RL-T{rid}")
                else:
                    print("PPO Red-Team ONNX not found — run: python src/phy_ai/rltrainer.py")
            elif key == ord("1"):
                fsm.set_doctrine(EngagementDoctrine.AUTO)
                print("Doctrine -> AUTO (C-RAM)")
            elif key == ord("2"):
                fsm.set_doctrine(EngagementDoctrine.HOTL)
                print("Doctrine -> HOTL ([ENTER] to authorize fire)")
            elif key == ord("3"):
                fsm.set_doctrine(EngagementDoctrine.RWS)
                print("Doctrine -> RWS MANUAL")
            elif key in (13, 10):
                if fsm.doctrine == EngagementDoctrine.HOTL and primary is not None:
                    fsm.authorize_hotl(primary.track_id, now_sim)
                    print(f"[t={now_sim:6.2f}s] HOTL FIRE AUTHORIZED -> T{primary.track_id}")
            elif key == ord("p"):
                fpv_mode = True
                if fsm.doctrine == EngagementDoctrine.RWS:
                    fsm.set_doctrine(EngagementDoctrine.AUTO)
                az_spawn = float(vfx_rng.uniform(0.0, 2.0 * math.pi))
                swarm.spawn_fpv_pilot(azimuth_rad=az_spawn, start_range=17.5, altitude=3.8)
                print("[FPV] Red-Team Kamikaze T5 LIVE! Dive into Emden (<0.85m) to damage/destroy it!")
            elif key == ord("o"):
                if fpv_mode:
                    fpv_mode = False
                    swarm.park(cfg.FPV_DRONE_ID)
                    close_window_safe(FPV_WIN)
                    print("[FPV] Exited Red-Team Pilot mode.")
            elif key == ord("k"):
                wind_comp_on = not wind_comp_on
                print("Ballistic Wind Compensation:", "ON" if wind_comp_on else "OFF")
            elif key == ord("b"):
                p = wind.cycle_preset()
                print(f"Wind Preset -> {p.name} ({p.base_speed_mps:.0f} m/s)")
            elif key == ord("["):
                print(f"Wind Bearing -> {wind.rotate_bearing(-30.0):.0f} deg")
            elif key == ord("]"):
                print(f"Wind Bearing -> {wind.rotate_bearing(+30.0):.0f} deg")
            elif key == ord("t"):
                print(f"PPI Left-Click Spawn Brush -> {manual_inp.cycle_spawn_type()}")
            elif key == ord("f"):
                fsm.weapons_free = not fsm.weapons_free
                print("Weapons:", "FREE" if fsm.weapons_free else "HOLD")
            elif key == ord("g"):
                auto_waves = not auto_waves
                print("Auto-Waves:", "ON" if auto_waves else "PAUSED")
            elif key == ord("c"):
                auto_waves = False
                swarm.reset_all(preserve_fpv=fpv_mode)
                radar.reset()
                fsm.reset()
                forced_target_id = None
                print("Cleared AI swarm (Auto-Waves PAUSED). Press [X] for RL-Boss duel or [P] for FPV!")
            elif key == ord("r"):
                if emden_hp <= 0:
                    emden_hp = cfg.EMDEN_MAX_HP
                    controller.reset()
                    proj_mgr.instant_reload_all()
                    fsm.reset()
                    print("EMDEN REPAIRED (100% HP) & PODS RELOADED!")
                else:
                    started = proj_mgr.start_reload_all(now_sim)
                    print(f"Tactical reload initiated on pods: {started}" if started else "Pods full or reloading.")
            elif key == ord("v"):
                show_3d_overlays = not show_3d_overlays
                print("3D Overlays:", "ON" if show_3d_overlays else "OFF")
            elif key == 9:
                if fsm.doctrine == EngagementDoctrine.RWS:
                    print(f"RWS Active Pod -> W{controller.swap_active_pod()}")
                elif tracks:
                    ids = [tr.track_id for tr in tracks]
                    if forced_target_id in ids:
                        forced_target_id = ids[(ids.index(forced_target_id) + 1) % len(ids)]
                    else:
                        forced_target_id = ids[1 % len(ids)]
                    print(f"Priority Target -> T{forced_target_id}")
            elif key == ord("n"):
                if emden_hp <= 0:
                    emden_hp = cfg.EMDEN_MAX_HP
                    wave_num = 1
                    print("=== EMDEN REPAIRED (100% HP) — RESTARTING WAVE 1 ===")
                else:
                    wave_num += 1
                wave_cleared_at = None
                controller.reset()
                proj_mgr.instant_reload_all()
                radar.reset()
                fsm.reset()
                forced_target_id = None
                n_spawn = swarm.spawn_combat_wave(wave_num, reserve_fpv=fpv_mode)
                print(f"Launched Wave {wave_num} ({n_spawn} hostile UAS)")

            elapsed = time.perf_counter() - frame_start
            sleep_s = target_frame_dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    renderer.close()
    cv2.destroyAllWindows()

    acc = (100.0 * total_kills / proj_mgr.total_fired) if proj_mgr.total_fired > 0 else 0.0
    avg_rng = (sum(h.range_m for h in hit_log) / len(hit_log)) if hit_log else 0.0
    print("\n=== EMDEN C2 BATTLE SUMMARY ===")
    print(f"Waves reached  : {wave_num}")
    print(f"Emden HP left  : {emden_hp}%")
    print(f"Drones downed  : {total_kills}")
    print(f"Direct hits on Emden: {total_hits_taken}")
    print(f"Rounds fired   : {proj_mgr.total_fired} (hit efficiency: {acc:.1f}%)")
    if hit_log:
        print(f"Avg kill range : {avg_rng:.1f} m")


if __name__ == "__main__":
    main()