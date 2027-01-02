# EMDEN Counter-UAS

A 3-DOF counter-drone turret simulation built in MuJoCo from custom SolidWorks CAD ([`CAD Model`](CAD/)) . Emden tracks incoming quadrotors using simulated 360° radar and wing-mounted cameras, calculates ballistic lead in crosswind, and defends itself against scripted swarms, a flyable FPV drone, and a trained RL kamikaze drone agent.

## How It Works

* **Turret & Weapons:** Dual 6×6 launcher pods (72 rounds total) firing proximity-fuzed airburst rounds under gravity and quadratic equation based wind drag ([`projectiles.py`](src/sim_world/projectiles.py), [`wind.py`](src/sim_world/wind.py)). Because the wings hit physical radome clearance stops at `31.5°`, an overhead dome camera (`cam_zenith`) and a 6-shot roof APS handle steep top-down attacks.
* **Tracking & Vision:** A 25 Hz noisy radar feeds a 2-model IMM Kalman filter ([`radars.py`](src/percept/radars.py)) to track both straight and high-G curving targets. Wing cameras confirm targets using a custom-trained `YOLO26n` ONNX detector ([`yolodetector.py`](src/percept/yolodetector.py)), with a live toggle back to an OpenCV blob baseline ([`camvision.py`](src/percept/camvision.py)).
* **Fire Control:** Deterministic control only—no RL on the turret. An RK2 solver handles gravity, drag, and crosswind lead ([`ballistics.py`](src/control/ballistics.py)), driving an acceleration-limited servo controller ([`controller.py`](src/control/controller.py)). Supports Auto, Human-on-the-Loop, and manual RWS modes, plus simultaneous dual-pod firing when targets line up on opposite sides.
* **Adversaries & Damage:** Drones deal chassis damage on 3D impact (0% HP disables the turret). Includes escalating scripted waves, a manual FPV cockpit, and a PPO kamikaze drone trained to evade gunfire and dive into Emden ([`swarm.py`](src/sim_world/swarm.py), [`phy_ai`](src/phy_ai/)).

## Benchmarks

Headless 8-seed tests in a `20 m/s` crosswind were run via [`benchmarker.py`](src/bench_eval/benchmarker.py) (built on [`engine.py`](src/bench_eval/engine.py)). Short version: predictive lead cuts ammo use from `28.3` to `4.6` rounds/kill compared to raw line-of-sight aiming, `YOLO26n` runs at `~13 ms` per frame in ONNX, and the roof APS stopped `8/8` overhead PPO dives.

Raw outputs and plots are in [`benchresults`](benchresults/):
* Metrics: [`benchmark_table.csv`](benchresults/benchmark_table.csv) · [`benchmark_summary.json`](benchresults/benchmark_summary.json)
* Plots: [`ablation comparison`](benchresults/plot1_ablation_comparison.png) · [`IMM tracking error`](benchresults/plot2_kalman_tracking.png) · [`engagement polar map`](benchresults/plot3_engagement_polar.png) · [`servo response`](benchresults/plot4_gnc_servo_response.png)

## Quick Start

```bash
pip install -r requirements.txt
```

Run the live 3D simulation and C2 console:

```bash
python src/control/test4.py
```

Re-run the headless Monte Carlo benchmarks and regenerate plots:

```bash
python src/bench_eval/benchmarker.py
```

Optional training scripts (see [`req.md`](req.md) for CUDA PyTorch, Ultralytics, and SB3 dependencies):

```bash
python src/phy_ai/bboxgen.py      # generate synthetic MuJoCo dataset
python src/phy_ai/yolotrainer.py  # fine-tune YOLO26n & export ONNX
python src/phy_ai/rltrainer.py    # train PPO kamikaze attacker & export ONNX
```

## Live Console Controls

* **Modes:** `1` Auto · `2` Human-on-the-Loop (`Enter` to authorize fire) · `3` Manual RWS (`Arrows` slew, `Shift` fast, `Space` fire, `Tab` swap pod)
* **Optics & Red-Team:** `Y` toggle `YOLO26n` / OpenCV · `X` spawn PPO kamikaze drone · `P` / `O` enter or exit manual FPV (`WASD` fly, `Arrows` alt/yaw, `Shift` boost)
* **Environment:** `K` wind compensation on/off · `B` wind strength · `[` / `]` wind direction · Left-click radar PPI to spawn (`T` changes pattern) · Right-click PPI to lock target
* **Arena:** `F` weapons free/hold · `G` pause waves · `C` clear AI swarm · `R` reload · `N` next wave / repair turret

## Repo Layout

* [`assets/`](assets/) — MuJoCo arena XML, Emden turret meshes, and drone models
* [`CAD/`](CAD/) — SolidWorks CAD source files
* [`src/`](src/) — Simulation (`sim_world/`), radar/optics (`percept/`), GNC (`control/`), AI training (`phy_ai/`), and headless benchmarks (`bench_eval/`)
* [`trainingmodels/`](trainingmodels/) — Exported `yolo26n_uas.onnx` and `red_policy.onnx` weights
* [`benchresults/`](benchresults/) — Saved benchmark tables, JSON summaries, and plots
---
#### Made with ❤️ by I-am-Chittesh