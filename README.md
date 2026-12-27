# Emden

A simulation of an autonomous 2-DOF Counter-UAS (C-UAS) kinetic intercept turret built in MuJoCo. The system models a full Guidance, Navigation, and Control (GNC) pipeline—from wide-area radar cueing and optical lock-on to ballistic lead-angle computation and multi-target swarm engagement.

## Current Status
```
planning and finalising
CAD modelling 
last updated on 28th December 2026
```

## System Architecture

1. **Dual-Stage Perception**
   * **Stage 1 — Wide-Area Search Radar:** 360° perimeter scan with injected range/azimuth noise and latency. Detects incoming aerial targets and feeds raw tracks to the threat prioritizer.
   * **Stage 2 — Narrow-FOV Optical Tracker:** Once the turret slews onto a cued bearing, a barrel-mounted camera takes over using OpenCV/YOLOv8n for high-rate, sub-degree target tracking.

2. **Command & Control (C2) — Multi-Target Prioritization**
   * Scores simultaneous drone threats by Time-to-Impact (TTI), range, and heading.
   * Manages the fire-control state machine (`SEARCH` → `SLEW` → `OPTICAL_LOCK` → `ENGAGE` → `HANDOFF`) to neutralize a target and immediately transition to the next threat.

3. **GNC Stack**
   * **State Estimation (EKF/UKF):** Fuses noisy radar range with optical bearing angles to estimate 3D target position, velocity, and acceleration.
   * **Ballistic Lead-Angle Solver:** Iteratively solves for projectile Time-of-Flight ($t_{tof}$) accounting for muzzle velocity, gravity drop, and aerodynamic drag to compute the 3D intercept point.
   * **Torque Control (LQR):** Drives the pan/tilt joints using continuous-time LQR control while enforcing physical motor torque and angular velocity limits.

4. **Kinetic Intercept & Takedown Physics**
   * Fires simulated bursts with continuous line-segment hit detection (proximity fuze) to prevent high-velocity tunneling.
   * On intercept, cuts target rotor thrust and applies a physical kinetic impulse to the drone's rigid body, resulting in an unscripted crash.

## Tech Stack

| Component | Tool / Library |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Physics Engine** | MuJoCo |
| **Turret CAD** | SolidWorks → URDF / MJCF (custom mass & inertia) |
| **Target Models** | MuJoCo Menagerie (`skydio_x2`) |
| **GNC & Math** | NumPy, SciPy |
| **Vision & HUD** | OpenCV, YOLOv8n |
| **Telemetry & Plots** | Matplotlib / Plotly |
| **Final Showcase** | Gradio (Hugging Face Spaces) |

## Evaluation Scenarios & Metrics

The system is benchmarked across three difficulty tiers:
* **Tier 1 (Patrol):** Single target, steady flight path.
* **Tier 2 (High-G Evasive):** Single target executing aggressive banking, weaving, and dives.
* **Tier 3 (Swarm):** 3+ simultaneous targets approaching from different bearings.

**Tracked Metrics:**
* EKF 3D position & velocity estimation error (vs. ground truth)
* RMS tracking error (degrees)
* Time-to-Lock (ms)
* Intercept hit rate (%)
* Pan/tilt actuator torque profiles

## Deliverables

* Custom 2-DOF turret CAD assembly and MJCF physics model
* Split-screen engagement playback (3rd-person 3D arena + barrel-camera Gunner HUD)
* Quantitative GNC benchmark plots
* Interactive Hugging Face Space demo

## Status

- Phase 1: SolidWorks 2-DOF turret CAD, MJCF export, and MuJoCo arena setup
- Phase 2: Wide-Area Radar & Narrow-FOV Optical cueing pipeline
- Phase 3: EKF/UKF estimator, Ballistic Lead Solver, and C2 Threat Prioritizer
- Phase 4: LQR torque controller, tracer ballistics, and kinetic crash physics
- Phase 5: Gunner HUD, split-screen recorder, and benchmark telemetry
- Phase 6: Hugging Face Space deployment