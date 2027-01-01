'''
actual bench marker file
'''

import os
import sys
import csv
import json
import math
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import worldconfig as cfg
from bench_eval.engine import EpisodeConfig, EpisodeResult, run_episode

BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#26303c"
TXT_MAIN = "#e6edf3"
TXT_DIM = "#8b949e"
C_GREEN = "#3fb950"
C_CYAN = "#39c5cf"
C_AMBER = "#d29922"
C_RED = "#f85149"
C_PURPLE = "#bc8cff"


def _style_ax(ax) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TXT_DIM, labelsize=9)
    ax.xaxis.label.set_color(TXT_MAIN)
    ax.yaxis.label.set_color(TXT_MAIN)
    ax.title.set_color(TXT_MAIN)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.8)


def _aggregate(label: str, results: List[EpisodeResult]) -> Dict:
    total_sp = sum(r.total_spawned for r in results)
    total_k = sum(r.kills for r in results)
    total_aps = sum(r.aps_kills for r in results)
    total_dual = sum(r.dual_kills for r in results)
    total_rds = sum(r.rounds_fired for r in results)
    total_hits = sum(r.hits_taken for r in results)
    kill_ranges = [r.avg_kill_range_m for r in results if r.kills > 0]
    kf_errs = [r.mean_kf_err_m for r in results if r.mean_kf_err_m > 0]
    rad_errs = [r.mean_radar_err_m for r in results if r.mean_radar_err_m > 0]
    bs_errs = [r.mean_boresight_err_deg for r in results if r.mean_boresight_err_deg > 0]
    y_confs = [r.mean_yolo_conf for r in results if r.mean_yolo_conf > 0]
    y_ms = [r.mean_yolo_ms for r in results if r.mean_yolo_ms > 0]

    return {
        "name": label,
        "episodes": len(results),
        "kill_rate_pct": round(100.0 * total_k / max(total_sp, 1), 1),
        "survival_pct": round(100.0 * float(np.mean([1.0 if r.survived else 0.0 for r in results])), 1),
        "avg_hp_end": round(float(np.mean([r.emden_hp_end for r in results])), 1),
        "hit_efficiency_pct": round((100.0 * total_k / total_rds) if total_rds > 0 else 0.0, 1),
        "rounds_per_kill": round((total_rds / float(total_k)) if total_k > 0 else 0.0, 1),
        "avg_kill_range_m": round(float(np.mean(kill_ranges)) if kill_ranges else 0.0, 2),
        "aps_kills": int(total_aps),
        "dual_kills": int(total_dual),
        "direct_hits_taken": int(total_hits),
        "kf_err_m": round(float(np.mean(kf_errs)) if kf_errs else 0.0, 3),
        "radar_err_m": round(float(np.mean(rad_errs)) if rad_errs else 0.0, 3),
        "boresight_err_deg": round(float(np.mean(bs_errs)) if bs_errs else 0.0, 2),
        "opt_lock_pct": round(float(np.mean([r.opt_lock_rate for r in results])), 1),
        "yolo_conf": round(float(np.mean(y_confs)) if y_confs else 0.0, 3),
        "yolo_ms": round(float(np.mean(y_ms)) if y_ms else 0.0, 2),
    }


def _plot_ablation_bars(rows: List[Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor=BG_FIG)
    names = [r["name"] for r in rows]
    x = np.arange(len(names))
    w = 0.36

    ax = axes[0]
    _style_ax(ax)
    b1 = ax.bar(x - w / 2, [r["kill_rate_pct"] for r in rows], width=w, color=C_CYAN, label="Intercept Kill Rate (%)")
    b2 = ax.bar(x + w / 2, [r["survival_pct"] for r in rows], width=w, color=C_GREEN, label="Emden Survival (%)")
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontsize=8.5, color=TXT_MAIN)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Ablation & Stress Matrix: Intercept vs Survivability", fontsize=11, fontweight="bold")
    ax.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%",
                    ha="center", va="bottom", color=TXT_MAIN, fontsize=7.5)

    ax2 = axes[1]
    _style_ax(ax2)
    b3 = ax2.bar(x, [r["hit_efficiency_pct"] for r in rows], width=0.52, color=C_AMBER, label="Hit Efficiency (%)")
    ax2.set_ylim(0, max(35, max((r["hit_efficiency_pct"] for r in rows), default=20) * 1.28))
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontsize=8.5, color=TXT_MAIN)
    ax2.set_ylabel("Hit Efficiency (Kills / Rounds %)")
    ax2.set_title("Ammunition Efficiency (20 m/s Crosswind)", fontsize=11, fontweight="bold")
    for bar, r in zip(b3, rows):
        h = bar.get_height()
        rpk_s = f"{r['rounds_per_kill']:.1f} rds/k" if r["rounds_per_kill"] > 0 else "N/A"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%\n({rpk_s})",
                 ha="center", va="bottom", color=TXT_MAIN, fontsize=7.3)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def _plot_kalman_tracking(ts: Dict[str, List[float]], out_path: Path) -> None:
    t = np.asarray(ts.get("t", []), dtype=np.float64)
    rad = np.asarray(ts.get("radar_err_m", []), dtype=np.float64)
    kf = np.asarray(ts.get("kf_err_m", []), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=BG_FIG)
    _style_ax(ax)

    valid_r = np.isfinite(rad)
    valid_k = np.isfinite(kf)
    if np.any(valid_r):
        ax.plot(t[valid_r], rad[valid_r], color=C_AMBER, alpha=0.55, linewidth=1.1, label="Raw 25 Hz Noisy Radar 3D Error")
    if np.any(valid_k):
        ax.plot(t[valid_k], kf[valid_k], color=C_CYAN, linewidth=2.0, label="2-Model IMM Kalman Filter Error")

    rad_rmse = float(np.sqrt(np.mean(rad[valid_r] ** 2))) if np.any(valid_r) else 0.0
    kf_rmse = float(np.sqrt(np.mean(kf[valid_k] ** 2))) if np.any(valid_k) else 0.0
    impr = (100.0 * (1.0 - kf_rmse / max(rad_rmse, 1e-6))) if rad_rmse > 0 else 0.0

    ax.axhline(cfg.DRONE_HIT_RADIUS_M, color=C_GREEN, linestyle=":", linewidth=1.2,
               label=f"Direct Hit Radius ({cfg.DRONE_HIT_RADIUS_M:.2f} m)")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("3D Position Error (m)")
    ax.set_title("2-Model Interacting Multiple Model (IMM) Tracking Accuracy", fontsize=11.5, fontweight="bold")
    ax.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=9, loc="upper right")

    box_txt = f"Raw Radar RMSE : {rad_rmse:.3f} m\nIMM Filter RMSE: {kf_rmse:.3f} m\nNoise Reduction: {impr:+.1f}%"
    ax.text(
        0.02, 0.94, box_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=9, color=TXT_MAIN, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0d1117", edgecolor=C_CYAN, alpha=0.9),
    )

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def _plot_engagement_polar(
    kill_coords: List[Tuple[float, float, float]],
    impact_coords: List[Tuple[float, float, float]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), facecolor=BG_FIG, gridspec_kw={"width_ratios": [1.25, 1.0]})

    _style_ax(ax1)
    theta = np.linspace(0, 2 * np.pi, 180)
    for r_ring in (5, 10, 15, 20):
        ax1.plot(r_ring * np.cos(theta), r_ring * np.sin(theta), color="#2d4a3e", linewidth=0.9, linestyle="--")
        ax1.text(r_ring * 0.72, r_ring * 0.72, f"{r_ring}m", color="#5da87a", fontsize=8)
    ax1.plot(
        cfg.DEFENSE_PERIMETER_M * np.cos(theta),
        cfg.DEFENSE_PERIMETER_M * np.sin(theta),
        color=C_RED, linewidth=1.3, label="2.0m Defense Perimeter",
    )
    ax1.scatter([0], [0], s=85, c="#ffffff", marker="^", zorder=5, label="Emden C-UAS Turret")

    if kill_coords:
        kc = np.asarray(kill_coords)
        ax1.scatter(kc[:, 0], kc[:, 1], s=38, c=C_GREEN, alpha=0.82, edgecolors="#0d1117", linewidth=0.5,
                    label=f"Mid-Air Intercepts (n={len(kc)})", zorder=4)
    if impact_coords:
        ic = np.asarray(impact_coords)
        ax1.scatter(ic[:, 0], ic[:, 1], s=65, c=C_RED, marker="x", linewidth=2.0,
                    label=f"Direct Hits Taken (n={len(ic)})", zorder=6)

    ax1.set_xlim(-22, 22)
    ax1.set_ylim(-22, 22)
    ax1.set_aspect("equal", "box")
    ax1.set_xlabel("Arena X (m)")
    ax1.set_ylabel("Arena Y (m)")
    ax1.set_title("2D Tactical Engagement Footprint", fontsize=11, fontweight="bold")
    ax1.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=8, loc="upper right")

    _style_ax(ax2)
    if kill_coords:
        ranges = [math.sqrt(x * x + y * y + z * z) for (x, y, z) in kill_coords]
        ax2.hist(ranges, bins=12, color=C_CYAN, alpha=0.82, edgecolor=BG_FIG)
        mean_r = float(np.mean(ranges))
        ax2.axvline(mean_r, color=C_AMBER, linestyle="--", linewidth=1.8, label=f"Mean Kill Range: {mean_r:.1f} m")
        ax2.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=9)
    ax2.set_xlabel("Intercept Slant Range (m)")
    ax2.set_ylabel("Intercept Count")
    ax2.set_title("Intercept Range Distribution", fontsize=11, fontweight="bold")

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def _plot_gnc_servo(ts: Dict[str, List[float]], out_path: Path) -> None:
    t = np.asarray(ts.get("t", []), dtype=np.float64)
    yaw = np.asarray(ts.get("yaw_deg", []), dtype=np.float64)
    cmd = np.asarray(ts.get("cmd_yaw_deg", []), dtype=np.float64)
    bs = np.asarray(ts.get("boresight_err_deg", []), dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, facecolor=BG_FIG)

    _style_ax(ax1)
    if len(t) > 0:
        ax1.plot(t, cmd, color=C_AMBER, linestyle="--", linewidth=1.3, label="2nd-Order Profiled Yaw Command (deg)")
        ax1.plot(t, yaw, color=C_CYAN, linewidth=1.8, label="Actual Turret Yaw (deg)")
    ax1.set_ylabel("Yaw Angle (deg)")
    ax1.set_title("S-Curve Profiled Servo Tracking & Ballistic Boresight Convergence", fontsize=11.5, fontweight="bold")
    ax1.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=8.8, loc="upper right")

    _style_ax(ax2)
    valid_b = np.isfinite(bs)
    if np.any(valid_b):
        ax2.plot(t[valid_b], np.clip(bs[valid_b], 0.0, 45.0), color=C_PURPLE, linewidth=1.6,
                 label="Active Pod Boresight Error (deg)")
    ax2.axhline(cfg.FIRE_AIM_TOL_DEG, color=C_GREEN, linestyle="--", linewidth=1.4,
                label=f"Weapons-Release Gate ({cfg.FIRE_AIM_TOL_DEG:.1f} deg)")
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Boresight Error (deg)")
    ax2.set_ylim(0, 32)
    ax2.legend(facecolor=BG_AX, edgecolor="#30363d", labelcolor=TXT_MAIN, fontsize=8.8, loc="upper right")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=150, facecolor=BG_FIG)
    plt.close(fig)


def run_benchmark_suite(n_seeds: int = 8, quick: bool = False) -> Dict:
    """Executes the full Monte Carlo & Ablation suite and writes JSON, CSV, and 4 plots to benchresults/."""
    t0 = time.perf_counter()
    out_dir = cfg.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [100 + i * 17 for i in range(3 if quick else n_seeds)]
    print(f"=== EMDEN C-UAS PHASE 5 BENCHMARK SUITE ({len(seeds)} seeds/config) ===")
    print(f"Output directory: {out_dir}\n")

    matrix_specs: List[Tuple[str, Dict]] = [
        ("Raw LOS (No Lead)",    dict(scenario="wave1", wind_preset=2, wind_comp=False, use_lead=False, use_aps=False, use_dual_pod=False)),
        ("RK2 Wind-Comp OFF",    dict(scenario="wave1", wind_preset=2, wind_comp=False, use_lead=True,  use_aps=True,  use_dual_pod=True)),
        ("Full Stack (Wave 1)",  dict(scenario="wave1", wind_preset=2, wind_comp=True,  use_lead=True,  use_aps=True,  use_dual_pod=True)),
        ("Full Stack (Wave 2)",  dict(scenario="wave2", wind_preset=2, wind_comp=True,  use_lead=True,  use_aps=True,  use_dual_pod=True)),
        ("Saturation (Wave 3)",  dict(scenario="wave3", wind_preset=2, wind_comp=True,  use_lead=True,  use_aps=True,  use_dual_pod=True)),
        ("PPO Kamikaze RL-BOSS", dict(scenario="rl_boss", wind_preset=2, wind_comp=True, use_lead=True, use_aps=True,  use_dual_pod=True)),
    ]

    summary_rows: List[Dict] = []
    all_kills: List[Tuple[float, float, float]] = []
    all_impacts: List[Tuple[float, float, float]] = []

    for label, kw in matrix_specs:
        ep_results: List[EpisodeResult] = []
        for s in seeds:
            res = run_episode(EpisodeConfig(seed=s, max_sim_time_s=24.0, **kw))
            ep_results.append(res)
            if "Full Stack" in label or "Saturation" in label or "RL-BOSS" in label:
                all_kills.extend(res.kill_coords)
                all_impacts.extend(res.impact_coords)
        row = _aggregate(label, ep_results)
        summary_rows.append(row)
        print(
            f"  {label:22s} | Kill:{row['kill_rate_pct']:5.1f}% | Surv:{row['survival_pct']:5.1f}% "
            f"| Eff:{row['hit_efficiency_pct']:4.1f}% ({row['rounds_per_kill']:4.1f} r/k) "
            f"| Range:{row['avg_kill_range_m']:4.1f}m | APS:{row['aps_kills']:2d} | IMM:{row['kf_err_m']:.3f}m"
        )

    print("\n--- Stage-2 Perception Comparison (Real Rendered Pod Optics) ---")
    opt_seeds = seeds[: (1 if quick else 2)]
    perception_rows: List[Dict] = []
    for label, use_yolo in (("Optical: CV-BLOB", False), ("Optical: YOLO26n ONNX", True)):
        ep_results = []
        for s in opt_seeds:
            res = run_episode(
                EpisodeConfig(
                    scenario="wave1", seed=s, wind_preset=2, wind_comp=True,
                    use_lead=True, use_yolo=use_yolo, render_optics=True, max_sim_time_s=20.0,
                )
            )
            ep_results.append(res)
        row = _aggregate(label, ep_results)
        perception_rows.append(row)
        print(
            f"  {label:22s} | Kill:{row['kill_rate_pct']:5.1f}% | OptLock:{row['opt_lock_pct']:5.1f}% "
            f"| Eff:{row['hit_efficiency_pct']:4.1f}% | Conf:{row['yolo_conf']:.3f} | Lat:{row['yolo_ms']:.1f}ms"
        )

    print("\n--- Capturing High-Resolution Telemetry & Generating Dark-Mode Plots ---")
    detail_res = run_episode(
        EpisodeConfig(
            scenario="wave1", seed=seeds[0], wind_preset=2, wind_comp=True,
            use_lead=True, max_sim_time_s=20.0, log_timeseries=True,
        )
    )

    p1 = out_dir / "plot1_ablation_comparison.png"
    p2 = out_dir / "plot2_kalman_tracking.png"
    p3 = out_dir / "plot3_engagement_polar.png"
    p4 = out_dir / "plot4_gnc_servo_response.png"

    _plot_ablation_bars(summary_rows, p1)
    _plot_kalman_tracking(detail_res.telemetry, p2)
    _plot_engagement_polar(all_kills, all_impacts, p3)
    _plot_gnc_servo(detail_res.telemetry, p4)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds,
        "matrix": summary_rows,
        "perception": perception_rows,
        "plots": [str(p1.name), str(p2.name), str(p3.name), str(p4.name)],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    json_path = out_dir / "benchmark_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "benchmark_table.csv"
    all_rows = summary_rows + perception_rows
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nBenchmark complete in {payload['elapsed_s']:.1f}s!")
    print(f"Saved JSON  : {json_path}")
    print(f"Saved CSV   : {csv_path}")
    print(f"Saved Plots : {p1.name}, {p2.name}, {p3.name}, {p4.name}")

    print("\n### Markdown Summary Table (paste back to generate README.md)\n")
    print("| Configuration | Kill Rate | Survival | Avg HP | Hit Eff. | Rds/Kill | Avg Range | IMM Err | Opt Lock |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in all_rows:
        print(
            f"| {r['name']} | {r['kill_rate_pct']:.1f}% | {r['survival_pct']:.1f}% | "
            f"{r['avg_hp_end']:.0f}% | {r['hit_efficiency_pct']:.1f}% | {r['rounds_per_kill']:.1f} | "
            f"{r['avg_kill_range_m']:.1f} m | {r['kf_err_m']:.3f} m | {r['opt_lock_pct']:.1f}% |"
        )
    return payload


def main():
    parser = argparse.ArgumentParser(description="Emden C-UAS Phase 5 Monte Carlo & Ablation Suite")
    parser.add_argument("--seeds", type=int, default=8, help="Seeds per benchmark config (default: 8)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed verification run")
    args = parser.parse_args()
    run_benchmark_suite(n_seeds=args.seeds, quick=args.quick)


if __name__ == "__main__":
    main()