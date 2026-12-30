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
SUBSTEPS = 10         # baseline 20 ms step (test3 adapts to wall-clock for 1.0x real-time)
RENDER_W = 420
RENDER_H = 315

# MuJoCo entity names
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

# High-authority C-UAS servo gains & slew limits
KP_YAW = 240.0
KD_YAW = 24.0
KP_PITCH = 220.0
KD_PITCH = 18.0

YAW_TORQUE_LIMIT = 180.0
PITCH_TORQUE_LIMIT = 100.0

MAX_YAW_RATE = 11.0      # rad/s (~630 deg/s rapid snap slew)
MAX_PITCH_RATE = 9.0     # rad/s (~515 deg/s)
LIMIT_MARGIN_RAD = 0.03  # software buffer inside mechanical stops

# Drone swarm pool (tighter, punchier defense envelope)
MAX_DRONES = 6
DRONE_BODY_PREFIX = "drone_"
DRONE_STANDBY_XY = (80.0, 80.0)
DRONE_STANDBY_Z = 0.08
ARENA_RADIUS_M = 22.0
DEFENSE_PERIMETER_M = 2.0

# Stage 1 Perception: 360 deg search radar + 3D Kalman Filter
RADAR_MAX_RANGE_M = 35.0
RADAR_MIN_ELEV_DEG = -5.0
RADAR_MAX_ELEV_DEG = 80.0
RADAR_UPDATE_HZ = 25.0
RADAR_POS_NOISE_STD_M = 0.14
RADAR_MISS_PROB = 0.04

KF_PROCESS_ACCEL_STD = 3.0
KF_TRACK_TIMEOUT_S = 1.5
KF_CONFIRM_HITS = 2

# Stage 2 Perception: Narrow-FOV optical lock
OPTICAL_FOV_DEG = 35.0
OPTICAL_LOCK_PX_THRESH = 48.0
OPTICAL_COAST_S = 0.35

# Stage 3 Ballistics & 6x6 Kinetic Intercept Pods
MAX_PROJECTILES = 16
PROJ_BODY_PREFIX = "proj_"
PROJ_STANDBY_XY = (90.0, -90.0)
PROJ_STANDBY_Z = 0.05

POD_ROWS = 6
POD_COLS = 6
POD_MAG_CAPACITY = POD_ROWS * POD_COLS  # 36 tubes per wing (6x6 array)
TUBE_PITCH_M = 0.0165                   # physical spacing across the 6x6 launcher face
RELOAD_TIME_S = 2.0                     # automatic reload duration per pod

MUZZLE_SPEED_MPS = 68.0                 # punchy high-velocity tracer
GRAVITY_Z = -9.81
MAX_INTERCEPT_RANGE_M = 28.0
MAX_TOF_S = 1.15
POD_MIN_ELEV_DEG = -32.0
POD_MAX_ELEV_DEG = 31.5

FIRE_RATE_HZ = 10.0                     # punchy 10 rps salvo cadence
PROJ_LIFETIME_S = 1.3
PROJ_SPREAD_RAD = 0.0028
DRONE_HIT_RADIUS_M = 0.38
DRONE_CENTER_Z_OFFSET = 0.05
RECOIL_PITCH_KICK_RADS = 0.16

# Fire-control FSM thresholds
FIRE_MIN_KF_HITS = 3
FIRE_AIM_TOL_DEG = 2.6
FIRE_HOLD_TIME_S = 0.04