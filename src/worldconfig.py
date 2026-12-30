'''
setup for the world file in sim
'''

from pathlib import Path
import math
import numpy as np

# Project root & model paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORLD_XML = str(PROJECT_ROOT / "assets" / "world.xml")

# Simulation & rendering cadence
SIM_DT = 0.002
SUBSTEPS = 8          # 16 ms per visual frame (~60 FPS)
RENDER_W = 480
RENDER_H = 360

# MuJoCo entity names (must match emden.xml & world.xml)
YAW_JOINT = "yaw_joint"
PITCH1_JOINT = "pitch_wing1"
PITCH2_JOINT = "pitch_wing2"

YAW_ACTUATOR = "yaw_motor"
PITCH1_ACTUATOR = "pitch1_motor"
PITCH2_ACTUATOR = "pitch2_motor"

CAM_WING1 = "cam_wing1"
CAM_WING2 = "cam_wing2"

MUZZLE_WING1 = "muzzle_wing1"
MUZZLE_WING2 = "muzzle_wing2"

# Turret geometry & exact CAD resting pitch offsets (verified from wing STLs)
RADOME_POS = np.array([0.0, 0.0, 0.41], dtype=np.float64)
PIN1_POS = np.array([0.07000, 0.00010, 0.27111], dtype=np.float64)
PIN2_POS = np.array([-0.07004, -0.00039, 0.27116], dtype=np.float64)

WING1_ZERO_ELEV_RAD = math.radians(23.0)
WING2_ZERO_ELEV_RAD = math.radians(22.0)

# GNC closed-loop gains & safety limits
KP_YAW = 65.0
KD_YAW = 12.0
KP_PITCH = 80.0
KD_PITCH = 10.0

MAX_YAW_RATE = 4.5       # rad/s slew-rate cap
MAX_PITCH_RATE = 3.5     # rad/s slew-rate cap
LIMIT_MARGIN_RAD = 0.03  # software buffer inside mechanical stops

# Drone swarm pool
MAX_DRONES = 6
DRONE_BODY_PREFIX = "drone_"
DRONE_STANDBY_XY = (80.0, 80.0)
DRONE_STANDBY_Z = 0.08
ARENA_RADIUS_M = 30.0

# Stage 1 Perception: 360 deg search radar + 3D Kalman Filter
RADAR_MAX_RANGE_M = 40.0
RADAR_MIN_ELEV_DEG = -5.0
RADAR_MAX_ELEV_DEG = 80.0
RADAR_UPDATE_HZ = 20.0
RADAR_POS_NOISE_STD_M = 0.18
RADAR_MISS_PROB = 0.05

KF_PROCESS_ACCEL_STD = 2.5  # m/s^2 target maneuver uncertainty
KF_TRACK_TIMEOUT_S = 1.5
KF_CONFIRM_HITS = 2

# Stage 2 Perception: Narrow-FOV optical lock
OPTICAL_FOV_DEG = 35.0
OPTICAL_LOCK_PX_THRESH = 45.0