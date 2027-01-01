'''
root file for gradio huggingface space
'''
import os
import sys
import json
import time
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = str(PROJECT_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

import worldconfig as cfg
from bench_eval.engine import EpisodeConfig, run_episode
from bench_eval.benchmarker import run_benchmark_suite

REPLAY_DIR = cfg.RESULTS_DIR / "replays"
REPLAY_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_MAP = {
    "Wave 1 — Standard Mixed (4 UAS)": "wave1",
    "Wave 2 — Heavy Swarm (5 UAS)": "wave2",
    "Wave 3 — Saturation Attack (6 UAS)": "wave3",
    "Kamikaze PPO RL-BOSS (1v1 Adversarial Duel)": "rl_boss",
    "Mixed Swarm + PPO RL-BOSS (5 UAS)": "rl_mixed",
}

WIND_MAP = {
    "CALM (0 m/s)": 0,
    "BREEZE (12 m/s)": 1,
    "GALE (20 m/s)": 2,
    "STORM (28 m/s)": 3,
}


def _cleanup_old_replays(keep: int = 5) -> None:
    files = sorted(REPLAY_DIR.glob("replay_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


def _make_live_telemetry_fig(ts: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), facecolor="#0d1117")
    t = np.asarray(ts.get("t", []), dtype=np.float64)
    kf = np.asarray(ts.get("kf_err_m", []), dtype=np.float64)
    rad = np.asarray(ts.get("radar_err_m", []), dtype=np.float64)
    bs = np.asarray(ts.get("boresight_err_deg", []), dtype=np.float64)

    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e", labelsize=8.5)
        ax.xaxis.label.set_color("#e6edf3")
        ax.yaxis.label.set_color("#e6edf3")
        ax.title.set_color("#e6edf3")
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.grid(True, color="#26303c", linestyle="--", linewidth=0.6)

    vr, vk = np.isfinite(rad), np.isfinite(kf)
    if np.any(vr):
        ax1.plot(t[vr], rad[vr], color="#d29922", alpha=0.55, lw=1.0, label="Raw Radar")
    if np.any(vk):
        ax1.plot(t[vk], kf[vk], color="#39c5cf", lw=1.8, label="2-Model IMM Filter")
    ax1.set_title("Tracking Error (m)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("3D Error (m)")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)

    vb = np.isfinite(bs)
    if np.any(vb):
        ax2.plot(t[vb], np.clip(bs[vb], 0.0, 40.0), color="#bc8cff", lw=1.5, label="Boresight Error")
    ax2.axhline(cfg.FIRE_AIM_TOL_DEG, color="#3fb950", ls="--", lw=1.2, label=f"Fire Gate ({cfg.FIRE_AIM_TOL_DEG:.1f} deg)")
    ax2.set_title("Fire-Control Convergence (deg)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Error (deg)")
    ax2.set_ylim(0, 30)
    ax2.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)

    fig.tight_layout(pad=1.4)
    return fig


def run_live_engagement(
    scenario_label: str,
    wind_label: str,
    wind_bearing: float,
    radar_noise: float,
    use_lead: bool,
    wind_comp: bool,
    use_aps: bool,
    detector_choice: str,
    show_overlays: bool,
    duration_s: float,
    seed: int,
):
    _cleanup_old_replays(keep=4)
    vid_file = REPLAY_DIR / f"replay_{int(time.time() * 1000)}.mp4"

    ep = EpisodeConfig(
        scenario=SCENARIO_MAP[scenario_label],
        seed=int(seed),
        wind_preset=WIND_MAP[wind_label],
        wind_bearing_deg=float(wind_bearing),
        wind_comp=bool(wind_comp),
        use_lead=bool(use_lead),
        use_aps=bool(use_aps),
        use_dual_pod=True,
        use_yolo=(detector_choice == "YOLO26n ONNX"),
        radar_noise_m=float(radar_noise),
        max_sim_time_s=float(duration_s),
        record_video=True,
        video_path=str(vid_file),
        video_fps=25,
        show_3d_overlays=bool(show_overlays),
        log_timeseries=True,
    )
    res = run_episode(ep)

    status_badge = "OPERATIONAL" if res.survived else "DESTROYED (SYS OFFLINE)"
    yolo_extra = (
        f" | **Mean Conf:** `{res.mean_yolo_conf:.3f}` (`{res.mean_yolo_ms:.1f} ms`)"
        if res.detector_mode == "YOLO26n" and res.mean_yolo_conf > 0
        else ""
    )
    kpi_md = (
        f"### Mission Telemetry Summary — `{status_badge}`\n"
        f"- **Intercepts:** `{res.kills} / {res.total_spawned}` (`{res.kill_rate:.1f}%` kill rate | "
        f"APS: `{res.aps_kills}`, Dual-Pod: `{res.dual_kills}`) | **Direct Hits Taken:** `{res.hits_taken}` | **Emden HP:** `{res.emden_hp_end}%`\n"
        f"- **Rounds Fired:** `{res.rounds_fired}` | **Hit Efficiency:** `{res.hit_efficiency:.1f}%` "
        f"(`{res.rounds_per_kill:.1f}` rds/kill) | **Avg Kill Range:** `{res.avg_kill_range_m:.1f} m`\n"
        f"- **2-Model IMM Error:** `{res.mean_kf_err_m:.3f} m` (Raw Radar: `{res.mean_radar_err_m:.3f} m`) "
        f"| **Boresight Err:** `{res.mean_boresight_err_deg:.2f} deg`\n"
        f"- **Stage-2 Optics:** `{res.detector_mode}` (`{res.opt_lock_rate:.1f}%` lock){yolo_extra} "
        f"| **Sim:** `{res.sim_duration_s:.1f}s` rendered in `{res.wall_time_s:.1f}s`"
    )

    fig = _make_live_telemetry_fig(res.telemetry)
    return str(vid_file), kpi_md, fig


def load_benchmark_artifacts() -> Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    json_path = cfg.RESULTS_DIR / "benchmark_summary.json"
    p1 = cfg.RESULTS_DIR / "plot1_ablation_comparison.png"
    p2 = cfg.RESULTS_DIR / "plot2_kalman_tracking.png"
    p3 = cfg.RESULTS_DIR / "plot3_engagement_polar.png"
    p4 = cfg.RESULTS_DIR / "plot4_gnc_servo_response.png"

    if not json_path.exists():
        msg = (
            "No saved benchmark results found in `benchresults/` yet. "
            "Run `python src/bench_eval/benchmarker.py` or click **Run Quick Benchmark Suite** below."
        )
        return msg, None, None, None, None

    data = json.loads(json_path.read_text(encoding="utf-8"))
    rows = data.get("matrix", []) + data.get("perception", [])
    lines = [
        f"### Monte Carlo Validation Results *(Generated: {data.get('generated_at', 'N/A')} | Seeds: {len(data.get('seeds', []))})*\n",
        "| Configuration | Kill Rate | Survival | Avg HP | Hit Eff. | Rds/Kill | Avg Range | IMM Err | Opt Lock |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| **{r['name']}** | {r['kill_rate_pct']:.1f}% | {r['survival_pct']:.1f}% | "
            f"{r['avg_hp_end']:.0f}% | {r['hit_efficiency_pct']:.1f}% | {r['rounds_per_kill']:.1f} | "
            f"{r['avg_kill_range_m']:.1f} m | {r['kf_err_m']:.3f} m | {r['opt_lock_pct']:.1f}% |"
        )

    return (
        "\n".join(lines),
        str(p1) if p1.exists() else None,
        str(p2) if p2.exists() else None,
        str(p3) if p3.exists() else None,
        str(p4) if p4.exists() else None,
    )


def trigger_quick_benchmark():
    run_benchmark_suite(n_seeds=3, quick=True)
    return load_benchmark_artifacts()


ARCH_MD = """
## EMDEN C-UAS — Layered Defense Architecture

1. **Mechanical & MuJoCo Physics Core**
   - 3-DOF dual-wing kinetic interceptor (`yaw_joint`, `pitch_wing1`, `pitch_wing2`) built from SolidWorks CAD meshes with STL-verified radome clearance stops (`-32 deg` to `+31.5 deg`).
   - Dual **6×6 (36-tube)** pods (`72` rounds) launching `95 m/s` **AHEAD-style RF proximity-fuzed airburst** projectiles under real quadratic aerodynamic drag and 3D dynamic crosswind gusts (`xfrc_applied`).
   - **Zenith EO Dome (`cam_zenith`, 110° FOV)** + 6-charge **Roof Top-Attack APS** covering the `> 28°` overhead cone of silence against steep kamikaze dives.
   - Real 3D kamikaze chassis impact physics (`r <= 0.85 m`) with recoil shock and `100% -> 0%` structural integrity.

2. **Deterministic Defense GNC Stack (Zero Black-Box RL on Weapon Control)**
   - **Stage 1 (Radar + 2-Model IMM Filter):** 360° noisy 25 Hz radar drives a Bayesian **Interacting Multiple Model (IMM)** filter mixing Constant-Velocity cruise and High-G Singer maneuver models.
   - **Stage 2 (Sim-to-Real `YOLO26n` ONNX Optics):** Fine-tuned on 2,800 domain-randomized MuJoCo frames with 3D-projected ground-truth labels + hard negatives, exported NMS-free to ONNX (`9.7 MB`, `~18 ms`, `mAP50 > 0.98`), paired with a Persistent Hostile ID Latch inside `5.5 m`.
   - **RK2 Crosswind & Acceleration Lead Solver:** Exact vacuum quartic initial guess refined via 7 iterations of RK2 predictor-corrector integration under `g - k_d ||v - w||(v - w)`.
   - **2nd-Order S-Curve Servo Profiler & Dual-Pod Engagement:** Acceleration-limited trapezoidal/parabolic slewing with a Zenith Singularity Guard, `AUTO / HOTL / RWS` doctrines, `CIWS TERM` escalation (`16 Hz` + IMM salvo bracketing), and simultaneous opposite-wing rear-sector fire.

3. **Adversarial Red-Team AI**
   - A `64×64` **PPO** MLP policy (`red_policy.onnx`) trained in headless physics-only MuJoCo across 450,000 curriculum steps to actively evade Emden's gunfire and execute committed 3D kamikaze dives.
"""


def build_ui() -> gr.Blocks:
    init_md, init_p1, init_p2, init_p3, init_p4 = load_benchmark_artifacts()

    with gr.Blocks(title="EMDEN C-UAS | Autonomous Counter-UAS Defense Console") as demo:
        gr.Markdown(
            "# EMDEN C-UAS — Autonomous Counter-Drone Defense Platform\n"
            "*2-Model IMM + RK2 Crosswind GNC | Custom-Trained `YOLO26n` ONNX Optics | Zenith EO Dome & Top-Attack APS | Adversarial `PPO` Red-Team*"
        )

        with gr.Tabs():
            with gr.Tab("Live Engagement Console"):
                with gr.Row():
                    with gr.Column(scale=1):
                        scenario_dd = gr.Dropdown(
                            choices=list(SCENARIO_MAP.keys()),
                            value="Wave 1 — Standard Mixed (4 UAS)",
                            label="Combat Scenario",
                        )
                        wind_dd = gr.Dropdown(
                            choices=list(WIND_MAP.keys()),
                            value="GALE (20 m/s)",
                            label="Crosswind Environment",
                        )
                        wind_brg = gr.Slider(0, 360, value=90, step=15, label="Wind Bearing (deg)")
                        radar_noise = gr.Slider(0.05, 0.35, value=0.14, step=0.01, label="Radar Noise Std (m)")
                        detector_rad = gr.Radio(
                            choices=["YOLO26n ONNX", "OpenCV Blob"],
                            value="YOLO26n ONNX",
                            label="Stage-2 Optical Detector",
                        )
                        with gr.Row():
                            use_lead_cb = gr.Checkbox(value=True, label="IMM+RK2 Lead")
                            wind_comp_cb = gr.Checkbox(value=True, label="Wind Comp")
                            use_aps_cb = gr.Checkbox(value=True, label="Zenith APS")
                            overlays_cb = gr.Checkbox(value=True, label="3D Overlays")
                        with gr.Row():
                            dur_sl = gr.Slider(8, 24, value=16, step=2, label="Max Duration (s)")
                            seed_num = gr.Number(value=42, precision=0, label="Seed")
                        run_btn = gr.Button("Launch Headless Engagement", variant="primary")

                    with gr.Column(scale=2):
                        vid_out = gr.Video(label="5-View Synchronized Combat Replay (3D Arena + Zenith Dome + PPI + Dual Pod Optics)")
                        kpi_out = gr.Markdown("Configure parameters on the left and click **Launch Headless Engagement**.")
                        telem_plot = gr.Plot(label="Episode IMM Tracking & Fire-Control Telemetry")

                run_btn.click(
                    fn=run_live_engagement,
                    inputs=[
                        scenario_dd, wind_dd, wind_brg, radar_noise,
                        use_lead_cb, wind_comp_cb, use_aps_cb, detector_rad, overlays_cb, dur_sl, seed_num,
                    ],
                    outputs=[vid_out, kpi_out, telem_plot],
                )

            with gr.Tab("Monte Carlo Benchmarks & Plots"):
                bench_md = gr.Markdown(init_md)
                with gr.Row():
                    refresh_btn = gr.Button("Reload Saved Results")
                    run_bench_btn = gr.Button("Run Quick 3-Seed Benchmark Suite", variant="secondary")
                with gr.Row():
                    img_p1 = gr.Image(value=init_p1, label="Ablation & Stress Matrix")
                    img_p2 = gr.Image(value=init_p2, label="2-Model IMM Tracking Accuracy")
                with gr.Row():
                    img_p3 = gr.Image(value=init_p3, label="2D Tactical Engagement Polar Footprint")
                    img_p4 = gr.Image(value=init_p4, label="S-Curve Servo & Boresight Convergence")

                refresh_btn.click(
                    fn=load_benchmark_artifacts,
                    outputs=[bench_md, img_p1, img_p2, img_p3, img_p4],
                )
                run_bench_btn.click(
                    fn=trigger_quick_benchmark,
                    outputs=[bench_md, img_p1, img_p2, img_p3, img_p4],
                )

            with gr.Tab("Architecture & Specs"):
                gr.Markdown(ARCH_MD)

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)