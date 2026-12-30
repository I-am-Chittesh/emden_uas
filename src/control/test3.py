'''
phase 3 test file
'''

import sys
import time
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

    wave_num = 1
    wave_drones = swarm.spawn_combat_wave(wave_num)
    mujoco.mj_forward(model, data)

    forced_target_id: Optional[int] = None
    opt_trim_yaw = 0.0
    opt_trim_pitch = 0.0
    optical_confirmed = False
    last_primary_id: Optional[int] = None

    total_kills = 0
    total_breaches = 0
    hit_log: List[HitEvent] = []
    splash_text: Optional[str] = None
    splash_until = -1.0
    wave_cleared_at: Optional[float] = None

    print("=== EMDEN PHASE 3: AUTONOMOUS BALLISTIC INTERCEPT ===")
    print(f"Wave {wave_num} inbound ({wave_drones} drones)")
    print("Controls (click OpenCV HUD window):")
    print("  F     : toggle WEAPONS FREE / WEAPONS HOLD")
    print("  SPACE : cycle priority target manually")
    print("  A     : automatic threat ranking")
    print("  N     : launch next wave immediately (reloads pods)")
    print("  R     : reload magazines")
    print("  ESC/Q : quit")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 16.0
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running():
            t0 = time.perf_counter()

            # Inner physics, radar, ballistics, GNC & fire-control loop (500 Hz)
            primary = None
            secondary = None
            tracks = []
            solution = None
            fsm_state = FireControlState.SEARCH
            turret_state = None

            for _ in range(cfg.SUBSTEPS):
                sim_t = float(data.time)

                # 1. Drone swarm flight & breach checks
                breached = swarm.apply_flight_forces()
                for bid in breached:
                    total_breaches += 1
                    print(f"[t={sim_t:6.2f}s] BREACH! Drone T{bid} entered defense perimeter!")

                # 2. Radar + Kalman Filter
                tracks = radar.step(sim_t, swarm.get_active_positions())
                primary, secondary = pick_targets(tracks, forced_target_id)

                if primary is None or primary.track_id != last_primary_id:
                    opt_trim_yaw = 0.0
                    opt_trim_pitch = 0.0
                    optical_confirmed = False
                    fsm.converged_since = None
                    last_primary_id = primary.track_id if primary is not None else None

                # 3. Gravity-compensated 3D ballistic lead solution
                aim_pos = None
                if primary is not None:
                    muzzle_pos, _ = controller.get_muzzle_pose(controller.active_pod)
                    solution = solver.solve(muzzle_pos, primary.pos, primary.vel)
                    aim_pos = solution.aim_pos if solution.valid else primary.pos
                else:
                    solution = None

                sec_pos = secondary.pos if secondary is not None else None

                # 4. Closed-loop turret GNC aiming at ballistic lead point
                turret_state = controller.step(
                    primary_pos=aim_pos,
                    secondary_pos=sec_pos,
                    optical_trim_yaw=opt_trim_yaw,
                    optical_trim_pitch=opt_trim_pitch,
                    dt=model.opt.timestep,
                    pod_ammo=proj_mgr.ammo,
                )

                # 5. Fire-control FSM & muzzle launch
                active_pod = turret_state.active_pod
                fsm_state, should_fire = fsm.update(
                    sim_time=sim_t,
                    has_track=(primary is not None),
                    kf_hits=(primary.hits if primary is not None else 0),
                    optical_confirmed=optical_confirmed,
                    solution=solution,
                    boresight_err_deg=turret_state.boresight_err_deg,
                    ammo_remaining=proj_mgr.ammo.get(active_pod, 0),
                )

                if should_fire and proj_mgr.can_fire(active_pod, sim_t):
                    proj_mgr.fire(
                        pod=active_pod,
                        sim_time=sim_t,
                        target_id=primary.track_id if primary else None,
                    )

                # 6. Step MuJoCo physics
                mujoco.mj_step(model, data)

                # 7. Continuous swept hit detection & takedowns
                hits = proj_mgr.step_and_check_hits(float(data.time), swarm)
                for h in hits:
                    total_kills += 1
                    hit_log.append(h)
                    splash_text = f"SPLASH T{h.drone_id} ({h.range_m:.1f}m)"
                    splash_until = float(data.time) + 1.8
                    if forced_target_id == h.drone_id:
                        forced_target_id = None
                    print(
                        f"[t={h.sim_time:6.2f}s] SPLASH! Drone T{h.drone_id} neutralized by W{h.pod} "
                        f"at {h.range_m:.1f}m (TOF {h.tof_s:.2f}s) | Kills: {total_kills} | Shots: {proj_mgr.total_fired}"
                    )

                # 8. Auto-advance to next wave 2.5s after clearing current wave
                if swarm.active_count() == 0:
                    if wave_cleared_at is None:
                        wave_cleared_at = float(data.time)
                        print(f"=== WAVE {wave_num} CLEARED! Next wave in 2.5s ===")
                    elif (float(data.time) - wave_cleared_at) >= 2.5:
                        wave_num += 1
                        wave_cleared_at = None
                        proj_mgr.reload_magazines()
                        radar.reset()
                        fsm.reset()
                        forced_target_id = None
                        n_spawn = swarm.spawn_combat_wave(wave_num)
                        print(f"\n=== WAVE {wave_num} LAUNCHED ({n_spawn} drones) | Pods Reloaded ===")
                else:
                    wave_cleared_at = None

            viewer.sync()

            # Stage 2 optical confirmation & cue-trim at 60 Hz
            renderer.update_scene(data, camera=cfg.CAM_WING1)
            img1_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            renderer.update_scene(data, camera=cfg.CAM_WING2)
            img2_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            track_w1 = primary if turret_state.active_pod == 1 else secondary
            track_w2 = primary if turret_state.active_pod == 2 else secondary

            opt1 = vision.track_camera(data, cfg.CAM_WING1, img1_raw, track_w1)
            opt2 = vision.track_camera(data, cfg.CAM_WING2, img2_raw, track_w2)

            active_opt = opt1 if turret_state.active_pod == 1 else opt2
            optical_confirmed = (active_opt.det_uv is not None) and (primary is not None)

            if optical_confirmed:
                # Trim out radar Gaussian noise using optical-vs-radar-cue residual (safe during lead)
                opt_trim_yaw = 0.70 * opt_trim_yaw + 0.30 * float(np.clip(active_opt.cue_d_yaw_rad, -0.035, 0.035))
                opt_trim_pitch = 0.70 * opt_trim_pitch + 0.30 * float(np.clip(active_opt.cue_d_pitch_rad, -0.035, 0.035))
            else:
                opt_trim_yaw *= 0.85
                opt_trim_pitch *= 0.85

            active_splash = splash_text if float(data.time) <= splash_until else None

            hud1 = vision.draw_pod_hud(
                img1_raw, 1, turret_state.active_pod == 1, opt1, track_w1, turret_state,
                fsm_state=fsm_state if turret_state.active_pod == 1 else None,
                solution=solution if turret_state.active_pod == 1 else None,
                ammo=proj_mgr.ammo[1],
                splash_text=active_splash,
                data=data,
            )
            hud2 = vision.draw_pod_hud(
                img2_raw, 2, turret_state.active_pod == 2, opt2, track_w2, turret_state,
                fsm_state=fsm_state if turret_state.active_pod == 2 else None,
                solution=solution if turret_state.active_pod == 2 else None,
                ammo=proj_mgr.ammo[2],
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
                wave_num=wave_num,
                kills=total_kills,
                breaches=total_breaches,
                shots_fired=proj_mgr.total_fired,
                weapons_free=fsm.weapons_free,
                projectile_positions=live_proj_pos,
            )

            cv2.imshow("EMDEN C-UAS | Fire Control + Radar PPI", np.hstack((hud1, hud2, ppi)))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("f"):
                fsm.weapons_free = not fsm.weapons_free
                print("Weapons:", "FREE" if fsm.weapons_free else "HOLD")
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
            elif key == ord("r"):
                proj_mgr.reload_magazines()
                print("Pods reloaded (30/30 each)")
            elif key == ord("n"):
                wave_num += 1
                wave_cleared_at = None
                proj_mgr.reload_magazines()
                radar.reset()
                fsm.reset()
                forced_target_id = None
                n_spawn = swarm.spawn_combat_wave(wave_num)
                print(f"Launched Wave {wave_num} ({n_spawn} drones)")

            elapsed = time.perf_counter() - t0
            sleep_s = (cfg.SUBSTEPS * model.opt.timestep) - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    renderer.close()
    cv2.destroyAllWindows()

    # Final combat telemetry summary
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