# EMDEN C-UAS — Autonomous Counter-UAS Simulation & Defense Platform

**EMDEN** is a physics-driven Counter-UAS (C-UAS) simulation and fire-control testbed built in **MuJoCo**. It pairs **deterministic aerospace Guidance, Navigation & Control (GNC)**—a 2-Model Interacting Multiple Model (IMM) Kalman tracker, an RK2 crosswind/drag ballistic solver, STL-verified mechanical stops, and layered overhead Active Protection—with **custom-trained `YOLO26n` ONNX optical perception** and an **adversarial `PPO` Red-Team kamikaze drone**.

---

## System Highlights

* **Deterministic Defense GNC (Zero Black-Box RL on Weapon Servos):**
  * **2-Model IMM Kalman Filter:** Bayesian mixing of a low-noise Constant-Velocity cruise model and a High-G Singer maneuver model over noisy 25 Hz 3D radar returns (`0.137 m` mean 3D error).
  * **Crosswind & Drag RK2 Ballistic Solver:** Exact vacuum quartic initial guess refined via 7-step RK2 predictor-corrector integration under gravity and quadratic relative-wind drag (reduces `20 m/s` crosswind miss distance from **`0.93 m`** uncompensated to **`0.06 m`** compensated).
  * **2nd-Order S-Curve Servo Profiling:** Acceleration-limited trapezoidal/parabolic slewing (`yaw_joint`, `pitch_wing1`, `pitch_wing2`) with a Zenith Singularity Guard and STL-verified radome clearance stops (`-32°` to `+31.5°`).
* **Layered Kinetic & Top-Attack Defense:**
  * **Dual 6×6 Wing Pods (`72` rounds):** Launches `95 m/s` AHEAD-style RF proximity-fuzed airburst projectiles (`0.58 m` lethal radius) with `AUTO (C-RAM)`, `HOTL (Human-on-the-Loop)`, and `RWS MANUAL` doctrines, `CIWS TERM` escalation (`16 Hz`), and simultaneous dual-pod rear-sector engagement.
  * **Zenith EO Dome (`cam_zenith`, `110°` FOV) + 6-Charge Roof APS:** Covers the `> 28°` overhead blind cone created by physical wing elevation limits against steep top-down kamikaze dives.
  * **Real 3D Kamikaze Consequences:** Hostile drones execute terminal 3D dives into Emden's chassis (`r ≤ 0.85 m`), applying impact shock and structural armor damage (`100% → 0% HP`).
* **Sim-to-Real Neural Perception (`YOLO26n` ONNX):**
  * Auto-generated **2,800 domain-randomized MuJoCo frames** using exact 3D-to-2D camera projection (including 300 hard-negative distractor/tracer frames).
  * Fine-tuned `YOLO26n` on CUDA and exported NMS-free to ONNX (`9.71 MB`, **`13.0 ms`** live inference, `0.875` mean combat confidence) with live hotkey A/B toggling against an OpenCV contrast-blob baseline.
* **Adversarial Red-Team AI (`PPO` ONNX) + Playable FPV Mode:**
  * Trained a compact `64×64` MLP policy across 450,000 curriculum steps in headless MuJoCo to stress-test Emden's tracker and exploit overhead blind spots.
  * Includes a live **Red-Team FPV Cockpit** (`WASD` + Arrows + Boost) with a real-time Radar Warning Receiver (`CLEAR` → `RADAR TRACKED` → `OPTICAL LOCK` → `INCOMING FIRE`).

---

## System Architecture

```mermaid
flowchart LR
    subgraph SIM["MuJoCo Physics World (500 Hz)"]
        SWARM["Skydio X2 Swarm<br/>Scripted / FPV / PPO RL-BOSS"]
        WIND["3D Dynamic Crosswind<br/>& Quadratic Drag"]
        TURRET["Emden 3-DOF Turret<br/>Dual 6x6 Pods + Roof APS"]
    end

    subgraph PERCEPT["Two-Stage Sensor Fusion"]
        RADAR["25 Hz Noisy 360° Radar"] --> IMM["2-Model IMM Filter<br/>(CV + High-G Singer)"]
        CAMS["Wing EO + 110° Zenith Dome"] --> YOLO["YOLO26n ONNX (13 ms)<br/>+ Hostile ID Latch"]
    end

    subgraph GNC["Deterministic Fire Control"]
        SOLVER["RK2 Crosswind & Accel<br/>Ballistic Lead Solver"]
        FSM["Doctrine FSM<br/>AUTO / HOTL / RWS / CIWS"]
        CTRL["2nd-Order S-Curve Profiler<br/>+ STL Safety Stops"]
    end

    SWARM --> RADAR
    SWARM --> CAMS
    IMM --> SOLVER
    WIND --> SOLVER
    YOLO --> FSM
    SOLVER --> FSM
    SOLVER --> CTRL
    FSM --> TURRET
    CTRL --> TURRET
    TURRET --> SWARM
```

---

## Quantitative Monte Carlo & Ablation Benchmarks

All configurations were evaluated headless across **8 randomized seeds** in a **`20 m/s` GALE crosswind** with live aerodynamic drag, `0.14 m` 3D radar noise, and full kamikaze chassis impact physics (`src/bench_eval/benchmarker.py`):

| Configuration | Kill Rate | Survival | Avg HP | Hit Eff. | Rds/Kill | Avg Range | IMM Err | Opt Lock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw LOS (No Lead)** | 96.9% | 100.0% | 100% | 3.5% | 28.3 | 10.1 m | 0.135 m | 78.7% |
| **RK2 Wind-Comp OFF** | 93.8% | 100.0% | 91% | 21.9% | 4.6 | 10.2 m | 0.142 m | 39.5% |
| **Full Stack (Wave 1)** | 96.9% | 100.0% | 96% | 21.7% | 4.6 | 9.9 m | 0.137 m | 40.5% |
| **Full Stack (Wave 2)** | 90.0% | 100.0% | 82% | 20.2% | 4.9 | 9.2 m | 0.144 m | 39.0% |
| **Saturation (Wave 3)** | 83.3% | 100.0% | 65% | 19.0% | 5.2 | 8.5 m | 0.144 m | 39.7% |
| **PPO Kamikaze RL-BOSS** | 100.0% | 100.0% | 100% | 33.3% | 3.0 | 8.6 m | 0.320 m | 68.9% |
| **Optical: CV-BLOB** *(Rendered)* | 100.0% | 100.0% | 100% | 13.1% | 7.6 | 9.9 m | 0.151 m | 53.2% |
| **Optical: YOLO26n ONNX** *(Rendered)* | 100.0% | 100.0% | 100% | 12.9% | 7.8 | 10.0 m | 0.150 m | 48.4% |

### Key Findings
* **Ballistic Lead Impact:** Enabling IMM + RK2 lead cuts ammunition consumption by **83.7%** (`28.3 → 4.6 rds/kill`, a **6.2×** efficiency gain) over Raw LOS.
* **Adversarial Validation:** The `PPO` Kamikaze policy successfully degraded radar tracking accuracy (`0.14 m → 0.32 m` IMM error) and attacked from steep overhead angles; the **Zenith EO Dome + Roof APS** countered `8/8` (`100%`) adversarial sorties at `3.0 rds/kill`.
* **Perception Speed:** `YOLO26n` ONNX achieves **`13.0 ms`** mean inference latency and **`0.875`** mean combat confidence on rendered wing feeds while providing semantic UAS classification.

---

## Telemetry & Validation Plots

| Ablation & Stress Matrix | 2-Model IMM Tracking Accuracy |
| :---: | :---: |
| ![Ablation Matrix](benchresults/plot1_ablation_comparison.png) | ![IMM Tracking](benchresults/plot2_kalman_tracking.png) |
| **2D Tactical Engagement Footprint** | **S-Curve Servo & Boresight Convergence** |
| ![Polar Footprint](benchresults/plot3_engagement_polar.png) | ![Servo Response](benchresults/plot4_gnc_servo_response.png) |

---

## Repository Structure

```text
emden_uas/
├── app.py                              # Gradio interactive C2 web console & replay generator
├── requirements.txt                    # Lightweight runtime dependencies (no PyTorch needed)
├── assets/
│   ├── world.xml                       # MuJoCo arena, Skydio X2 swarm pool, cam_fpv & cam_zenith
│   ├── emdenmodels/                    # STL-verified Emden turret MJCF & meshes
│   └── dronemodels/                    # Skydio X2 quadrotor mesh & textures
├── trainingmodels/
│   ├── yolo26n_uas.onnx                # Custom-trained NMS-free YOLO26n UAS detector (9.7 MB)
│   └── red_policy.onnx                 # Trained PPO Kamikaze Red-Team MLP actor (< 30 KB)
├── benchresults/
│   ├── benchmark_summary.json          # Full Monte Carlo & perception JSON metrics
│   ├── benchmark_table.csv             # Exported CSV benchmark table
│   └── plot1..plot4_*.png              # Dark-mode defense telemetry plots
└── src/
    ├── worldconfig.py                  # Centralized physics, GNC, IMM, APS & model parameters
    ├── sim_world/
    │   ├── swarm.py                    # Scripted waves, click-spawn, manual FPV & PPO RL-BOSS
    │   ├── projectiles.py              # Dual 6x6 wing pods, Roof APS, wind drag & RF proximity fuze
    │   └── wind.py                     # 3D gusting crosswind field (0–28 m/s)
    ├── percept/
    │   ├── radars.py                   # 25 Hz noisy 360° radar + 2-Model IMM Kalman Filter
    │   ├── yolodetector.py             # Fast ONNXRuntime YOLO26n inference wrapper
    │   └── camvision.py                # Wing HUDs, Zenith EO Dome HUD, Radar PPI & FPV RWR HUD
    ├── control/
    │   ├── ballistics.py               # RK2 crosswind/accel solver & AUTO/HOTL/RWS/CIWS FSM
    │   ├── controller.py               # 2nd-order S-curve servo profiler & dual-pod logic
    │   ├── manualcontrol.py            # Simultaneous multi-key polling & PPI mouse click handler
    │   └── test4.py                    # Real-time interactive 3D MuJoCo + C2 Battle Console
    ├── phy_ai/
    │   ├── bboxgen.py                  # Headless MuJoCo synthetic dataset + 3D bbox auto-labeler
    │   ├── yolotrainer.py              # YOLO26n CUDA fine-tuning & NMS-free ONNX export
    │   ├── rlenv.py                    # Fast headless physics-only Gymnasium C-UAS environment
    │   └── rltrainer.py                # Multi-core curriculum PPO trainer & ONNX actor export
    └── bench_eval/
        ├── engine.py                   # Zero-GLFW headless episode engine & 5-view MP4 recorder
        └── benchmarker.py              # Multi-seed Monte Carlo runner & dark-mode plot generator
```

---

## Quick Start

### 1. Install Runtime Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive 3D C2 Battle Console (Desktop)
```bash
python src/control/test4.py
```

| Category | Hotkeys |
| :--- | :--- |
| **Doctrines** | `[1]` AUTO (C-RAM) · `[2]` HOTL (`[ENTER]` to authorize fire) · `[3]` RWS Manual (`Arrows` + `Shift` + `Space`) |
| **AI & Red-Team** | `[Y]` Toggle `YOLO26n` / `CV-BLOB` · `[X]` Spawn `PPO` Kamikaze RL-BOSS · `[P]` / `[O]` Fly / Exit FPV (`WASD` + `Arrows` + `Shift`) |
| **Wind & Arena** | `[K]` Wind Comp ON/OFF · `[B]` Wind Preset · `[` / `]` Wind Bearing · `[LMB PPI]` Spawn (`[T]` type) · `[RMB PPI]` Lock |
| **Operations** | `[F]` Weapons Free/Hold · `[G]` Pause Waves · `[C]` Clear AI (1v1 Duel) · `[R]` Reload · `[N]` Next Wave / Repair Turret |

### 3. Launch the Interactive Gradio Web Console
```bash
python app.py
```
Opens locally at `http://127.0.0.1:7860` with synchronized 5-view H.264 combat replays (3D Arena + Zenith Dome + Radar PPI + Dual Wing Optics), live per-episode telemetry plots, and the Monte Carlo dashboard.

### 4. Re-Run Benchmarks or Retrain Models (Optional)
```bash
# Run 8-seed Monte Carlo suite & regenerate benchresults/ plots
python src/bench_eval/benchmarker.py

# Stage 4A: Regenerate 2,800 synthetic frames & fine-tune YOLO26n (CUDA)
python src/phy_ai/bboxgen.py
python src/phy_ai/yolotrainer.py

# Stage 4B: Retrain 450k-step PPO Kamikaze Red-Team & export ONNX
python src/phy_ai/rltrainer.py
```