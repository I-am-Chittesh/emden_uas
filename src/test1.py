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

def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=360, width=480)

    print("Joints:", [model.joint(i).name for i in range(model.njnt)])

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t0 = time.time()
        while viewer.is_running():
            t = time.time() - t0

            # Gentle sine-wave sweep to verify joint axes & limits
            data.ctrl[0] = 5.0 * math.sin(0.8 * t)   # yaw
            data.ctrl[1] = 2.0 * math.sin(1.2 * t)   # pitch_wing1
            data.ctrl[2] = 2.0 * math.sin(1.2 * t)   # pitch_wing2

            mujoco.mj_step(model, data)
            viewer.sync()

            # Render both pod cameras side-by-side
            renderer.update_scene(data, camera="cam_wing1")
            img1 = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            renderer.update_scene(data, camera="cam_wing2")
            img2 = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            combined = np.hstack((img1, img2))
            cv2.imshow("Emden Pod Cameras (Wing 1 | Wing 2)", combined)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()