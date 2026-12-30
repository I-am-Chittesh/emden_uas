'''
phase 3 test file
'''
import sys
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import mujoco
import mujoco.viewer

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg
from sim_world.swarm import DroneSwarm
from sim_world.projectiles import ProjectileManager, HitEvent
from percept.radars import SearchRadar
from percept.camvision import OpticalTracker
from control.controller import TurretController
from control.ballistics import BallisticSolver, FireControlFSM, FireControlState


@dataclass
class MuzzleFlashFX:
    pos: np.ndarray
    direction: np.ndarray
    start_t: float
    duration: float = 0.055


@dataclass
class ExplosionFX:
    pos: np.ndarray
    start_t: float
    spark_dirs: np.ndarray
    duration: float = 0.65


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
    fsm_state: FireControlState,
    flashes: List[MuzzleFlashFX],
    explosions: List[ExplosionFX],
    smokes: List[SmokePuffFX],
) -> None:
    """Draws live 3D defense VFX in the MuJoCo viewer without affecting physics."""
    scn = viewer.user_scn
    scn.ngeom = 0

    # 1. Rotating ground search-radar sweep beam around Emden's pad
    sweep_ang = (sim_t * 3.8) % (2.0 * math.pi)
    r_from = np.array([0.0, 0.0, 0.06], dtype=np.float64)
    r_to = np.array([17.5 * math.cos(sweep_ang), 17.5 * math.sin(sweep_ang), 0.06], dtype=np.float64)
    _scn_capsule(scn, r_from, r_to, 0.018, [0.15, 0.95, 0.45, 0.32])

    # 2. Active target designation laser + 3D ballistic lead parabola
    if primary_pos is not None:
        if fsm_state == FireControlState.FIRING:
            lcol = [1.0, 0.20, 0.15, 0.55]
        elif fsm_state == FireControlState.LEAD_CONVERGED:
            lcol = [0.15, 1.0, 0.35, 0.45]
        else:
            lcol = [1.0, 0.78, 0.10, 0.32]
        _scn_capsule(scn, muzzle_pos, primary_pos, 0.010, lcol)

        if solution is not None and solution.valid:
            # Draw 6-segment predicted gravity-curved trajectory arc
            g_vec = np.array([0.0, 0.0, cfg.GRAVITY_Z], dtype=np.float64)
            v_vec = solution.launch_dir * cfg.MUZZLE_SPEED_MPS
            n_seg = 6
            prev_p = muzzle_pos
            for k in range(1, n_seg + 1):
                tk = solution.tof_s * (k / n_seg)
                pk = muzzle_pos + v_vec * tk + 0.5 * g_vec * (tk * tk)
                _scn_capsule(scn, prev_p, pk, 0.012, [0.10, 0.88, 1.0, 0.42])
                prev_p = pk
            _scn_sphere(scn, solution.intercept_pos, 0.13, [0.10, 0.92, 1.0, 0.50])

    # 3. Per-tube muzzle flashes
    for fx in flashes:
        u = (sim_t - fx.start_t) / fx.duration
        if 0.0 <= u <= 1.0:
            r = 0.085 * (1.0 - 0.65 * u)
            tip = fx.pos + fx.direction * (0.24 * (1.0 - 0.3 * u))
            _scn_sphere(scn, fx.pos + fx.direction * 0.06, r, [1.0, 0.90, 0.35, 0.90 * (1.0 - u)])
            _scn_capsule(scn, fx.pos, tip, 0.025 * (1.0 - 0.5 * u), [1.0, 0.55, 0.10, 0.85 * (1.0 - u)])

    # 4. Kinetic kill explosions (fireball core + expanding shockwave + flying sparks)
    for ex in explosions:
        u = (sim_t - ex.start_t) / ex.duration
        if 0.0 <= u <= 1.0:
            core_r = 0.20 + 0.65 * math.sin(min(1.0, u * 1.4) * math.pi * 0.5)
            alpha_core = max(0.0, 0.92 * (1.0 - u))
            _scn_sphere(scn, ex.pos, core_r * 0.55, [1.0, 0.95, 0.65, alpha_core])
            _scn_sphere(scn, ex.pos, core_r, [1.0, 0.42, 0.08, alpha_core * 0.65])
            _scn_sphere(scn, ex.pos, 0.35 + 1.55 * u, [1.0, 0.75, 0.35, max(0.0, 0.30 * (1.0 - u))])
            for dvec in ex.spark_dirs:
                sp = ex.pos + dvec * (2.6 * u) + np.array([0.0, 0.0, -1.8 * u * u])
                _scn_sphere(scn, sp, 0.055 * (1.0 - 0.5 * u), [1.0, 0.72, 0.15, alpha_core])

    # 5. Trailing smoke puffs behind crashing drones
    for sm in smokes:
        u = (sim_t - sm.start_t) / sm.duration
        if 0.0 <= u <= 1.0:
            _scn_sphere(scn, sm.pos, 0.09 + 0.16 * u, [0.22, 0.22, 0.24, 0.55 * (1.0 - u)])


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


def main():
    model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=cfg.RENDER_H, width=cfg.RENDER_W)

    swarm = DroneSwarm(model, data, seed=7)
    proj_mgr = ProjectileManager(model, data, seed=101)
    radar = SearchRadar(seed=42)
    controller = TurretController(model, data)
    solver = BallisticSolver()
    fsm = FireControlFSM()
    vision = OpticalTracker(model, width=cfg.RENDER_W, height=cfg.RENDER_H)
    vfx_rng = np.random.default_rng(99)

    wave_num = 1
    wave_drones = swarm.spawn_combat_wave(wave_num)
    mujoco.mj_forward(model, data)

    forced_target_id: Optional[int] = None
    opt_trim_yaw = 0.0
    opt_trim_pitch = 0.0
    optical_confirmed = False
    optical_coast_until = -1.0
    last_primary_id: Optional[int] = None

    total_kills = 0
    total_breaches = 0
    hit_log: List[HitEvent] = []
    splash_text: Optional[str] = None
    splash_until = -1.0
    wave_cleared_at: Optional[float] = None

    flashes: List[MuzzleFlashFX] = []
    explosions: List[ExplosionFX] = []
    smokes: List[SmokePuffFX] = []
    last_smoke_t = 0.0

    img1_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    img2_raw = np.zeros((cfg.RENDER_H, cfg.RENDER_W, 3), dtype=np.uint8)
    frame_idx = 0

    print("=== EMDEN C-UAS PHASE 3 | 6x6 KINETIC INTERCEPT CONSOLE ===")
    print(f"Wave {wave_num} inbound ({wave_drones} hostile UAS) | Pods: 36/36 + 36/36")
    print("Controls (click OpenCV HUD window):")
    print("  F     : toggle WEAPONS FREE / HOLD")
    print("  R     : tactical reload pods (2.0s cycle)")
    print("  SPACE : cycle priority target manually")
    print("  A     : automatic threat ranking")
    print("  N     : launch next wave immediately")
    print("  ESC/Q : quit")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Framed tighter so turret 6x6 salvoes AND close-in intercepts share the viewport
        viewer.cam.lookat[:] = [0.0, 0.0, 1.4]
        viewer.cam.distance = 10.5
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 132.0

        prev_wall = time.perf_counter()

        while viewer.is_running():
            now_wall = time.perf_counter()
            wall_dt = float(np.clip(now_wall - prev_wall, 0.012, 0.045))
            prev_wall = now_wall

            # Adaptive real-time substepping: guarantees true 1.0x wall-clock speed
            n_substeps = max(6, min(22, int(round(wall_dt / model.opt.timestep))))

            primary = None
            secondary = None
            tracks = []
            solution = None
            fsm_state = FireControlState.SEARCH
            turret_state = None

            for _ in range(n_substeps):
                sim_t = float(data.time)

                # 1. Advance timed pod reloads
                for reloaded_pod in proj_mgr.update_reloads(sim_t):
                    print(f"[t={sim_t:6.2f}s] POD W{reloaded_pod} RELOAD COMPLETE (36/36 READY)")

                # 2. Drone swarm flight & perimeter breach checks
                breached = swarm.apply_flight_forces()
                for bid in breached:
                    total_breaches += 1
                    print(f"[t={sim_t:6.2f}s] BREACH! Hostile T{bid} penetrated 2.0m defense perimeter!")

                # 3. Search radar + 3D Kalman Filter
                tracks = radar.step(sim_t, swarm.get_active_positions())
                primary, secondary = pick_targets(tracks, forced_target_id)

                if primary is None or primary.track_id != last_primary_id:
                    opt_trim_yaw = 0.0
                    opt_trim_pitch = 0.0
                    optical_confirmed = False
                    optical_coast_until = -1.0
                    fsm.converged_since = None
                    last_primary_id = primary.track_id if primary is not None else None

                # 4. Gravity-compensated ballistic lead solver
                aim_pos = None
                if primary is not None:
                    muzzle_pos, _ = controller.get_muzzle_pose(controller.active_pod)
                    solution = solver.solve(muzzle_pos, primary.pos, primary.vel)
                    aim_pos = solution.aim_pos if solution.valid else primary.pos
                else:
                    solution = None

                sec_pos = secondary.pos if secondary is not None else None

                # 5. High-speed turret GNC with automatic pod handoff during reload
                turret_state = controller.step(
                    primary_pos=aim_pos,
                    secondary_pos=sec_pos,
                    optical_trim_yaw=opt_trim_yaw,
                    optical_trim_pitch=opt_trim_pitch,
                    dt=model.opt.timestep,
                    pod_ready=proj_mgr.get_pod_ready_map(),
                    pod_reloading=proj_mgr.reloading,
                )

                # 6. Fire-control FSM & 6x6 barrel firing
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
                )

                if should_fire and proj_mgr.can_fire(active_pod, sim_t):
                    fe = proj_mgr.fire(
                        pod=active_pod,
                        sim_time=sim_t,
                        target_id=primary.track_id if primary else None,
                    )
                    if fe is not None:
                        controller.apply_recoil(active_pod)
                        flashes.append(MuzzleFlashFX(fe.tube_pos, fe.launch_dir, sim_t))
                        if proj_mgr.reloading[active_pod]:
                            print(f"[t={sim_t:6.2f}s] POD W{active_pod} EMPTY -> AUTO-RELOADING (2.0s)")

                # 7. Physics step
                mujoco.mj_step(model, data)

                # 8. Continuous swept hit detection & explosion VFX
                hits = proj_mgr.step_and_check_hits(float(data.time), swarm)
                for h in hits:
                    total_kills += 1
                    hit_log.append(h)
                    splash_text = f"SPLASH T{h.drone_id} | {h.range_m:.1f}m"
                    splash_until = float(data.time) + 1.8
                    sparks = vfx_rng.normal(0.0, 1.0, size=(7, 3))
                    sparks /= np.linalg.norm(sparks, axis=1, keepdims=True)
                    explosions.append(ExplosionFX(h.hit_pos.copy(), float(data.time), sparks))
                    if forced_target_id == h.drone_id:
                        forced_target_id = None
                    print(
                        f"[t={h.sim_time:6.2f}s] SPLASH! T{h.drone_id} DOWN by W{h.pod} "
                        f"at {h.range_m:.1f}m (TOF {h.tof_s:.2f}s) | Kills:{total_kills} | "
                        f"W1:{proj_mgr.ammo[1]:02d}/36 W2:{proj_mgr.ammo[2]:02d}/36"
                    )

                # 9. Spawn crash smoke behind falling neutralized drones
                if (float(data.time) - last_smoke_t) >= 0.045:
                    last_smoke_t = float(data.time)
                    for fpos in swarm.get_falling_positions():
                        smokes.append(SmokePuffFX(fpos, float(data.time)))

                # 10. Auto-advance waves 2.2s after clear
                if swarm.active_count() == 0:
                    if wave_cleared_at is None:
                        wave_cleared_at = float(data.time)
                        proj_mgr.start_reload_all(float(data.time))
                        print(f"=== WAVE {wave_num} NEUTRALIZED! Reloading pods -> Next wave in 2.2s ===")
                    elif (float(data.time) - wave_cleared_at) >= 2.2:
                        wave_num += 1
                        wave_cleared_at = None
                        proj_mgr.instant_reload_all()
                        radar.reset()
                        fsm.reset()
                        forced_target_id = None
                        n_spawn = swarm.spawn_combat_wave(wave_num)
                        print(f"\n=== WAVE {wave_num} LAUNCHED ({n_spawn} hostile UAS) | Pods 36/36 ===")
                else:
                    wave_cleared_at = None

            # Prune expired 3D VFX
            now_sim = float(data.time)
            flashes = [f for f in flashes if (now_sim - f.start_t) <= f.duration]
            explosions = [e for e in explosions if (now_sim - e.start_t) <= e.duration]
            smokes = [s for s in smokes if (now_sim - s.start_t) <= s.duration]

            # Update 3D tactical VFX & sync viewer
            active_muzzle, _ = controller.get_muzzle_pose(turret_state.active_pod)
            with viewer.lock():
                render_3d_tactical_vfx(
                    viewer,
                    now_sim,
                    active_muzzle,
                    primary.pos if primary is not None else None,
                    solution,
                    fsm_state,
                    flashes,
                    explosions,
                    smokes,
                )
            viewer.sync()

            # Render active pod every frame; standby pod every 2nd frame for snappy FPS
            frame_idx += 1
            if turret_state.active_pod == 1 or (frame_idx % 2 == 0):
                renderer.update_scene(data, camera=cfg.CAM_WING1)
                img1_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if turret_state.active_pod == 2 or (frame_idx % 2 == 1):
                renderer.update_scene(data, camera=cfg.CAM_WING2)
                img2_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            track_w1 = primary if turret_state.active_pod == 1 else secondary
            track_w2 = primary if turret_state.active_pod == 2 else secondary

            opt1 = vision.track_camera(data, cfg.CAM_WING1, img1_raw, track_w1)
            opt2 = vision.track_camera(data, cfg.CAM_WING2, img2_raw, track_w2)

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
                breaches=total_breaches,
                shots_fired=proj_mgr.total_fired,
                weapons_free=fsm.weapons_free,
                projectile_positions=live_proj_pos,
            )

            cv2.imshow("EMDEN C-UAS | MIL-SPEC Fire Control Console", np.hstack((hud1, hud2, ppi)))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("f"):
                fsm.weapons_free = not fsm.weapons_free
                print("Weapons:", "FREE" if fsm.weapons_free else "HOLD")
            elif key == ord("r"):
                started = proj_mgr.start_reload_all(now_sim)
                if started:
                    print(f"[t={now_sim:6.2f}s] Tactical reload initiated on pods: {started}")
                else:
                    print("Both pods already full (36/36) or reloading.")
            elif key == ord(" ") and tracks:
                ids = [tr.track_id for tr in tracks]
                if forced_target_id in ids:
                    forced_target_id = ids[(ids.index(forced_target_id) + 1) % len(ids)]
                else:
                    forced_target_id = ids[1 % len(ids)]
                print(f"Manual priority -> T{forced_target_id}")
            elif key == ord("a"):
                forced_target_id = None
                print("Automatic threat ranking active")
            elif key == ord("n"):
                wave_num += 1
                wave_cleared_at = None
                proj_mgr.instant_reload_all()
                radar.reset()
                fsm.reset()
                forced_target_id = None
                n_spawn = swarm.spawn_combat_wave(wave_num)
                print(f"Launched Wave {wave_num} ({n_spawn} hostile UAS)")

    renderer.close()
    cv2.destroyAllWindows()

    acc = (100.0 * total_kills / proj_mgr.total_fired) if proj_mgr.total_fired > 0 else 0.0
    avg_rng = (sum(h.range_m for h in hit_log) / len(hit_log)) if hit_log else 0.0
    print("\n=== EMDEN ENGAGEMENT SUMMARY ===")
    print(f"Waves reached  : {wave_num}")
    print(f"Drones downed  : {total_kills}")
    print(f"Breaches       : {total_breaches}")
    print(f"Rounds fired   : {proj_mgr.total_fired} (hit efficiency: {acc:.1f}%)")
    if hit_log:
        print(f"Avg kill range : {avg_rng:.1f} m")


if __name__ == "__main__":
    main()