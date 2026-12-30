'''
world file bootup and test file for mujuco
'''
import time
import math
import numpy as np
import mujoco
import mujoco.viewer
import cv2

MODEL_PATH = "assets/world.xml"
RENDER_W, RENDER_H = 480, 360
SUBSTEPS = 8  # 8 * 0.002s = 16ms per rendered frame (~60 FPS)


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=RENDER_H, width=RENDER_W)

    j_yaw = model.joint("yaw_joint").id
    j_p1 = model.joint("pitch_wing1").id
    j_p2 = model.joint("pitch_wing2").id

    p1_min, p1_max = model.jnt_range[j_p1]
    p2_min, p2_max = model.jnt_range[j_p2]

    q_yaw, v_yaw = model.jnt_qposadr[j_yaw], model.jnt_dofadr[j_yaw]
    q_p1, v_p1 = model.jnt_qposadr[j_p1], model.jnt_dofadr[j_p1]
    q_p2, v_p2 = model.jnt_qposadr[j_p2], model.jnt_dofadr[j_p2]

    a_yaw = model.actuator("yaw_motor").id
    a_p1 = model.actuator("pitch1_motor").id
    a_p2 = model.actuator("pitch2_motor").id

    mid1, amp1 = 0.5 * (p1_min + p1_max), 0.48 * (p1_max - p1_min)
    mid2, amp2 = 0.5 * (p2_min + p2_max), 0.48 * (p2_max - p2_min)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            frame_start = time.perf_counter()

            for _ in range(SUBSTEPS):
                t = data.time

                target_yaw = 1.57 * math.sin(0.5 * t)
                target_p1 = float(np.clip(mid1 + amp1 * math.sin(1.2 * t), p1_min, p1_max))
                target_p2 = float(np.clip(mid2 + amp2 * math.sin(1.2 * t), p2_min, p2_max))

                data.ctrl[a_yaw] = (
                    40.0 * (target_yaw - data.qpos[q_yaw])
                    - 6.0 * data.qvel[v_yaw]
                    + data.qfrc_bias[v_yaw]
                )
                data.ctrl[a_p1] = (
                    60.0 * (target_p1 - data.qpos[q_p1])
                    - 6.0 * data.qvel[v_p1]
                    + data.qfrc_bias[v_p1]
                )
                data.ctrl[a_p2] = (
                    60.0 * (target_p2 - data.qpos[q_p2])
                    - 6.0 * data.qvel[v_p2]
                    + data.qfrc_bias[v_p2]
                )

                mujoco.mj_step(model, data)

            viewer.sync()

            yaw_deg = math.degrees(data.qpos[q_yaw])
            p1_deg = math.degrees(data.qpos[q_p1])
            p2_deg = math.degrees(data.qpos[q_p2])

            renderer.update_scene(data, camera="cam_wing1")
            img1 = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(
                img1,
                f"WING 1 (+X) | Y:{yaw_deg:+.1f} P:{p1_deg:+.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            renderer.update_scene(data, camera="cam_wing2")
            img2 = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(
                img2,
                f"WING 2 (-X) | Y:{yaw_deg:+.1f} P:{p2_deg:+.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Emden Pod Cameras", np.hstack((img1, img2)))
            if cv2.waitKey(1) & 0xFF == 27:
                break

            elapsed = time.perf_counter() - frame_start
            sleep_time = (SUBSTEPS * model.opt.timestep) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    renderer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()