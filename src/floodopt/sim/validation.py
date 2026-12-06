"""Stylized-fact validation and diagnostic plots for the Phase 2 simulator."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from floodopt.sim.config import SimConfig, load_sim_config
from floodopt.sim.runner import run_simulation


def validate_stylized_facts(
    cfg: SimConfig,
    seeds: list[int] | None = None,
    out_dir: Path = Path("docs/figures"),
) -> dict[str, float]:
    """Run multi-seed stylized-fact diagnostics and generate Phase 2 validation figure."""
    eval_seeds = [42 + i for i in range(10)] if seeds is None else seeds
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline multi-seed run for rainfall -> depth -> demand & out-of-order lag
    base_res = run_simulation(cfg, seed=eval_seeds[0])
    gt0 = base_res.ground_truth

    # Mean rainfall, depth, and true demand per epoch
    n_epochs = len(gt0.epoch_times_min)
    ticks_per_epoch = max(1, int(round(cfg.epoch_min / cfg.tick_min)))
    epoch_rain = np.array(
        [
            gt0.rainfall_mm_hr[:, e * ticks_per_epoch : (e + 1) * ticks_per_epoch].mean()
            for e in range(n_epochs)
        ]
    )
    epoch_depth = np.array(
        [
            gt0.flood_depth_m[:, e * ticks_per_epoch : (e + 1) * ticks_per_epoch].mean()
            for e in range(n_epochs)
        ]
    )
    epoch_demand = gt0.true_demand_epoch.sum(axis=0)
    epoch_closed_zones = gt0.zone_closed_epoch.sum(axis=0)

    # Correlation between flood depth and demand across epochs
    corr_depth_demand = float(np.corrcoef(epoch_depth, epoch_demand)[0, 1])

    # Event arrival lags
    inc_events = [e for e in base_res.stream_events if e.topic == "incidents"]
    lags = np.array([e.processing_time_min - e.event_time_min for e in inc_events], dtype=float)
    out_of_order_frac = (
        float(np.mean(np.diff([e.event_time_min for e in inc_events]) < 0.0))
        if len(inc_events) > 1
        else 0.0
    )

    # 2. Reporting skew sweep across 10 seeds: skew=0.0 vs skew=0.75 vs skew=1.25
    skew_levels = [0.0, 0.75, 1.25]
    zone_ids = gt0.zone_ids
    conn_vals = np.array([gt0.zone_connectivity[z] for z in zone_ids], dtype=float)
    skew_ratios: dict[float, np.ndarray] = {}
    skew_corrs: dict[float, float] = {}

    for skew in skew_levels:
        cfg_s = cfg.model_copy(deep=True)
        cfg_s.knobs.loss_spatial_skew = skew
        true_counts = np.zeros(len(zone_ids), dtype=float)
        obs_counts = np.zeros(len(zone_ids), dtype=float)
        z_to_i = {z: i for i, z in enumerate(zone_ids)}
        for s in eval_seeds:
            sim_s = run_simulation(cfg_s, seed=s)
            for inc in sim_s.ground_truth.true_incidents:
                true_counts[z_to_i[inc.zone_id]] += 1.0
            for ev in sim_s.stream_events:
                if ev.topic == "incidents":
                    obs_counts[z_to_i[ev.zone_id]] += 1.0
        ratio = obs_counts / np.maximum(true_counts, 1.0)
        skew_ratios[skew] = ratio
        skew_corrs[skew] = float(np.corrcoef(conn_vals, ratio)[0, 1])

    # 3. Plot 4-panel stylized-fact validation figure (clearly labeled SYNTHETIC)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.flat

    # Panel (a): Rainfall & demand surge vs time
    t_hr = gt0.epoch_times_min / 60.0
    ax1_r = ax1.twinx()
    l1 = ax1.plot(t_hr, epoch_rain, color="#0284c7", lw=2.0, label="Mean Rainfall (mm/hr)")
    l2 = ax1_r.plot(
        t_hr, epoch_demand, color="#dc2626", lw=2.0, ls="--", label="True Demand (units)"
    )
    ax1.axvspan(
        cfg.knobs.surge_start_min / 60.0,
        (cfg.knobs.surge_start_min + cfg.knobs.surge_duration_min) / 60.0,
        color="#fecaca",
        alpha=0.35,
        label="Surge Window",
    )
    ax1.set_title("(a) Storm Hyetograph & True Demand Surge (SYNTHETIC)")
    ax1.set_xlabel("Storm Time (hours)")
    ax1.set_ylabel("Rainfall Intensity (mm/hr)", color="#0284c7")
    ax1_r.set_ylabel("True Demand per 15-min Epoch", color="#dc2626")
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel (b): Connectivity vs observed-to-true report ratio across skew levels
    colors = {0.0: "#64748b", 0.75: "#d97706", 1.25: "#7c3aed"}
    for skew in skew_levels:
        ax2.scatter(
            conn_vals,
            skew_ratios[skew],
            color=colors[skew],
            alpha=0.85,
            s=45,
            label=f"skew={skew:.2f} (r={skew_corrs[skew]:.2f})",
        )
        m, b = np.polyfit(conn_vals, skew_ratios[skew], 1)
        x_line = np.linspace(float(conn_vals.min()), float(conn_vals.max()), 50)
        ax2.plot(x_line, m * x_line + b, color=colors[skew], lw=1.5)
    ax2.set_title("(b) Zone Connectivity vs. Observed/True Report Ratio (10 seeds)")
    ax2.set_xlabel("Zone Connectivity Index [0-1]")
    ax2.set_ylabel("Observed Reports / True Incidents (incl. dups + FPs)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.4)

    # Panel (c): Reporting delay / out-of-order lag distribution
    ax3.hist(lags, bins=25, color="#0d9488", edgecolor="#0f172a", alpha=0.85)
    ax3.axvline(
        float(np.median(lags)),
        color="#dc2626",
        ls="--",
        lw=1.8,
        label=f"Median={np.median(lags):.1f}m",
    )
    ax3.axvline(
        float(np.percentile(lags, 90)),
        color="#d97706",
        ls=":",
        lw=1.8,
        label=f"P90={np.percentile(lags, 90):.1f}m",
    )
    ax3.set_title(f"(c) Reporting Lag Distribution (Out-of-order={100 * out_of_order_frac:.1f}%)")
    ax3.set_xlabel("Processing Time - Event Time (min)")
    ax3.set_ylabel("Incident Event Count")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, linestyle=":", alpha=0.4)

    # Panel (d): Dynamic road closures & mean travel-time inflation
    base_dz = pd.read_parquet(cfg.geo_processed_dir / "depot_to_zone_normal_min.parquet").to_numpy()
    mean_inflation = []
    for e in range(n_epochs):
        cur = gt0.depot_to_zone_tt_min[e]
        finite_mask = np.isfinite(cur)
        if np.any(finite_mask):
            mean_inflation.append(float(np.mean(cur[finite_mask] / base_dz[finite_mask])))
        else:
            mean_inflation.append(cfg.roads.max_travel_inflation)
    ax4_r = ax4.twinx()
    l_inf = ax4.plot(
        t_hr, mean_inflation, color="#0f766e", lw=2.0, label="Mean Travel Inflation (x)"
    )
    l_cls = ax4_r.step(
        t_hr,
        epoch_closed_zones,
        where="mid",
        color="#b91c1c",
        lw=1.8,
        label="Closed Zone Corridors",
    )
    ax4.set_title("(d) Dynamic Road Closures & Travel-Time Inflation")
    ax4.set_xlabel("Storm Time (hours)")
    ax4.set_ylabel("Travel-Time Multiplier (open links)", color="#0f766e")
    ax4_r.set_ylabel("Closed Zone Corridors (count / 15)", color="#b91c1c")
    ax4.legend(
        l_inf + l_cls, [x.get_label() for x in (l_inf + l_cls)], loc="upper left", fontsize=8
    )
    ax4.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Phase 2 Simulator Validation [SYNTHETIC DATA — Profile: {cfg.profile_name}]",
        fontsize=12,
        fontweight="bold",
    )

    png_path = out_dir / "phase2_simulator_validation.png"
    pdf_path = out_dir / "phase2_simulator_validation.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)

    return {
        "corr_depth_demand": corr_depth_demand,
        "corr_conn_report_skew_0": skew_corrs[0.0],
        "corr_conn_report_skew_075": skew_corrs[0.75],
        "corr_conn_report_skew_125": skew_corrs[1.25],
        "out_of_order_frac": out_of_order_frac,
        "median_lag_min": float(np.median(lags)) if lags.size else 0.0,
        "max_closed_zones": float(np.max(epoch_closed_zones)),
    }


def main() -> None:
    """CLI entrypoint for Phase 2 stylized-fact validation."""
    cfg = load_sim_config(Path("configs/sim/default.yaml"))
    summary = validate_stylized_facts(cfg)
    print("[SYNTHETIC] Phase 2 Stylized-Fact Validation:", summary)


if __name__ == "__main__":
    main()
