'''
phase2 testing file
'''

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mujoco
import mujoco.viewer

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg
from sim_world.swarm import DroneSwarm
from percept.radars import SearchRadar, TrackEstimate
from percept.camvision import OpticalTracker
from control.controller import TurretController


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

    swarm = DroneSwarm(model, data)
    radar = SearchRadar(seed=42)
    controller = TurretController(model, data)
    vision = OpticalTracker(model, width=cfg.RENDER_W, height=cfg.RENDER_H)

    swarm.spawn_demo_wave()

    forced_target_id: Optional[int] = None
    opt_trim_yaw = 0.0
    opt_trim_pitch = 0.0
    lock_frames = 0
    total_frames = 0

    print("=== EMDEN PHASE 2: AUTONOMOUS RADAR-TO-OPTICAL TRACKING ===")
    print("Controls (click OpenCV HUD window):")
    print("  SPACE : cycle priority target manually")
    print("  A     : return to automatic threat ranking")
    print("  R     : respawn demo wave")
    print("  ESC/Q : quit")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 14.0
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running():
            t0 = time.perf_counter()

            # Physics & GNC inner loop (500 Hz)
            for _ in range(cfg.SUBSTEPS):
                swarm.apply_flight_forces()
                tracks = radar.step(float(data.time), swarm.get_active_positions())
                primary, secondary = pick_targets(tracks, forced_target_id)

                pri_pos = primary.pos if primary is not None else None
                sec_pos = secondary.pos if secondary is not None else None

                turret_state = controller.step(
                    primary_pos=pri_pos,
                    secondary_pos=sec_pos,
                    optical_trim_yaw=opt_trim_yaw,
                    optical_trim_pitch=opt_trim_pitch,
                    dt=model.opt.timestep,
                )
                mujoco.mj_step(model, data)

            viewer.sync()

            # Render both pod cameras (60 Hz)
            renderer.update_scene(data, camera=cfg.CAM_WING1)
            img1_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            renderer.update_scene(data, camera=cfg.CAM_WING2)
            img2_raw = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            # Stage 2 optical lock on active pod
            track_w1 = primary if turret_state.active_pod == 1 else secondary
            track_w2 = primary if turret_state.active_pod == 2 else secondary

            opt1 = vision.track_camera(data, cfg.CAM_WING1, img1_raw, track_w1)
            opt2 = vision.track_camera(data, cfg.CAM_WING2, img2_raw, track_w2)

            active_opt = opt1 if turret_state.active_pod == 1 else opt2
            if active_opt.det_uv is not None and primary is not None:
                # Smooth closed-loop optical boresight trim removes radar noise offset
                opt_trim_yaw = 0.65 * opt_trim_yaw + 0.35 * active_opt.d_yaw_rad
                opt_trim_pitch = 0.65 * opt_trim_pitch + 0.35 * active_opt.d_pitch_rad
            else:
                opt_trim_yaw *= 0.85
                opt_trim_pitch *= 0.85

            total_frames += 1
            if active_opt.locked:
                lock_frames += 1

            # Compose dual-pod HUD + 2D Radar PPI scope
            hud1 = vision.draw_pod_hud(img1_raw, 1, turret_state.active_pod == 1, opt1, track_w1, turret_state)
            hud2 = vision.draw_pod_hud(img2_raw, 2, turret_state.active_pod == 2, opt2, track_w2, turret_state)
            ppi = vision.draw_radar_ppi(
                tracks,
                primary.track_id if primary else None,
                turret_state,
                size=cfg.RENDER_H,
            )

            cv2.imshow("EMDEN C-UAS | Pod Optics + Radar PPI", np.hstack((hud1, hud2, ppi)))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord(" ") and tracks:
                ids = [tr.track_id for tr in tracks]
                if forced_target_id in ids:
                    forced_target_id = ids[(ids.index(forced_target_id) + 1) % len(ids)]
                else:
                    forced_target_id = ids[1 % len(ids)]
                print(f"Switched priority target -> T{forced_target_id}")
            elif key == ord("a"):
                forced_target_id = None
                print("Returned to automatic threat ranking")
            elif key == ord("r"):
                swarm.spawn_demo_wave()
                radar.reset()
                controller.reset()
                forced_target_id = None
                print("Respawned demo wave")

            elapsed = time.perf_counter() - t0
            sleep_s = (cfg.SUBSTEPS * model.opt.timestep) - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    renderer.close()
    cv2.destroyAllWindows()
    if total_frames > 0:
        print(f"Session summary: Optical lock {100.0 * lock_frames / total_frames:.1f}% of frames")


if __name__ == "__main__":
    main()