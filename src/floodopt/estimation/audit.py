"""Fairness and uncertainty calibration audit for Phase 4 demand estimators."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    CovariateOnlyEstimator,
    DemandEstimator,
    EstimatorConfig,
    NaiveReportEstimator,
    connectivity_group,
    load_estimator_config,
)
from floodopt.sim.config import SimConfig, load_sim_config
from floodopt.sim.models import GroundTruthState
from floodopt.sim.runner import run_simulation
from floodopt.state.config import StreamConfig, load_stream_config
from floodopt.state.engine import OperationalSnapshot
from floodopt.stream.lite import run_lite_stream


def _generate_stream_runs(
    sim_cfg: SimConfig,
    stream_cfg: StreamConfig,
    seeds: list[int],
) -> tuple[list[tuple[dict[int, OperationalSnapshot], GroundTruthState]], pd.DataFrame]:
    """Run simulator + lite stream engine for each seed."""
    runs: list[tuple[dict[int, OperationalSnapshot], GroundTruthState]] = []
    zone_meta: pd.DataFrame | None = None
    for seed in seeds:
        sim_res = run_simulation(sim_cfg, seed=seed)
        if zone_meta is None:
            zone_meta = sim_res.zone_metadata
        gt = sim_res.ground_truth
        stream_res = run_lite_stream(
            sim_res.stream_events,
            zone_ids=gt.zone_ids,
            cfg=stream_cfg,
            total_epochs=len(gt.epoch_times_min),
        )
        runs.append((stream_res.snapshots_by_epoch, gt))
    assert zone_meta is not None
    return runs, zone_meta


def evaluate_estimators(
    estimators: list[DemandEstimator],
    eval_runs: list[tuple[dict[int, OperationalSnapshot], GroundTruthState]],
    zone_metadata: pd.DataFrame,
    est_cfg: EstimatorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate estimators across held-out runs, returning group and per-zone tables."""
    records: list[dict[str, object]] = []
    for run_idx, (snaps, gt) in enumerate(eval_runs):
        z_to_i = {z: i for i, z in enumerate(gt.zone_ids)}
        for ep, snap in snaps.items():
            for est in estimators:
                preds = est.predict(snap, zone_metadata, gt.zone_connectivity)
                for zid, p in preds.items():
                    y_true = float(gt.true_demand_epoch[z_to_i[zid], ep])
                    conn = float(gt.zone_connectivity[zid])
                    grp = connectivity_group(conn, est_cfg.connectivity_groups)
                    records.append(
                        {
                            "estimator": est.name,
                            "run_idx": run_idx,
                            "epoch": ep,
                            "zone_id": zid,
                            "connectivity": conn,
                            "group": grp,
                            "y_true": y_true,
                            "y_pred": p.mean,
                            "abs_err": abs(p.mean - y_true),
                            "bias": p.mean - y_true,
                            "cov80": float(p.q10 <= y_true <= p.q90),
                            "cov90": float(p.q05 <= y_true <= p.q95),
                            "width80": p.q90 - p.q10,
                            "reporting_rate_hat": p.reporting_rate_hat,
                        }
                    )

    df = pd.DataFrame(records)
    group_summary = (
        df.groupby(["estimator", "group"], as_index=False)
        .agg(
            mae=("abs_err", "mean"),
            bias=("bias", "mean"),
            cov80=("cov80", "mean"),
            cov90=("cov90", "mean"),
            width80=("width80", "mean"),
        )
        .assign(
            cov80_gap=lambda x: (x["cov80"] - 0.80).abs(),
            cov90_gap=lambda x: (x["cov90"] - 0.90).abs(),
        )
    )
    overall = (
        df.groupby("estimator", as_index=False)
        .agg(
            mae=("abs_err", "mean"),
            bias=("bias", "mean"),
            cov80=("cov80", "mean"),
            cov90=("cov90", "mean"),
            width80=("width80", "mean"),
        )
        .assign(
            group="Overall",
            cov80_gap=lambda x: (x["cov80"] - 0.80).abs(),
            cov90_gap=lambda x: (x["cov90"] - 0.90).abs(),
        )
    )
    summary_table = pd.concat([group_summary, overall], ignore_index=True)

    zone_summary = df.groupby(
        ["estimator", "zone_id", "connectivity", "group"], as_index=False
    ).agg(
        mae=("abs_err", "mean"),
        bias=("bias", "mean"),
        cov80=("cov80", "mean"),
        cov90=("cov90", "mean"),
    )
    return summary_table, zone_summary


def plot_estimation_audit(
    summary_table: pd.DataFrame,
    zone_summary: pd.DataFrame,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate Phase 4 calibration, bias-by-zone, and group MAE comparison plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)
    ax_bias, ax_cov, ax_mae = axes

    palette = {
        "naive_raw": "#dc2626",
        "covariate_only": "#2563eb",
        "bayesian_bias_corrected": "#059669",
    }
    labels = {
        "naive_raw": "Naive Reports",
        "covariate_only": "Covariate-Only",
        "bayesian_bias_corrected": "Bayesian + Bias-Corr (Ours)",
    }

    # Panel (a): Signed Bias vs Zone Connectivity
    for est_name, grp_df in zone_summary.groupby("estimator"):
        sub = grp_df.sort_values("connectivity")
        ax_bias.plot(
            sub["connectivity"],
            sub["bias"],
            marker="o",
            lw=1.8,
            color=palette.get(str(est_name), "#334155"),
            label=labels.get(str(est_name), str(est_name)),
        )
    ax_bias.axhline(0.0, color="#0f172a", ls="--", lw=1.0)
    ax_bias.set_title("(a) Signed Demand Bias by Zone Connectivity")
    ax_bias.set_xlabel("Zone Connectivity Index [0-1]")
    ax_bias.set_ylabel("Mean Bias (Pred - True Demand / Epoch)")
    ax_bias.legend(loc="lower right", fontsize=8)
    ax_bias.grid(True, ls=":", alpha=0.4)

    # Panel (b): 80% & 90% Empirical Coverage across Connectivity Groups
    groups = ["Low", "Mid", "High"]
    x = np.arange(len(groups))
    width = 0.25
    for idx, est_name in enumerate(["naive_raw", "covariate_only", "bayesian_bias_corrected"]):
        sub = summary_table[
            (summary_table["estimator"] == est_name) & (summary_table["group"].isin(groups))
        ].set_index("group")
        vals_80 = [float(sub.loc[g, "cov80"]) if g in sub.index else 0.0 for g in groups]
        ax_cov.bar(
            x + (idx - 1) * width,
            vals_80,
            width=width,
            color=palette[est_name],
            alpha=0.88,
            label=labels[est_name],
        )
    ax_cov.axhline(0.80, color="#0f172a", ls="--", lw=1.3, label="Nominal 80%")
    ax_cov.set_xticks(x)
    ax_cov.set_xticklabels(groups)
    ax_cov.set_ylim(0.0, 1.05)
    ax_cov.set_title("(b) Empirical 80% Interval Coverage by Group")
    ax_cov.set_xlabel("Connectivity Group")
    ax_cov.set_ylabel("Empirical Coverage")
    ax_cov.legend(loc="lower right", fontsize=7.5)
    ax_cov.grid(True, axis="y", ls=":", alpha=0.4)

    # Panel (c): MAE by Connectivity Group
    for idx, est_name in enumerate(["naive_raw", "covariate_only", "bayesian_bias_corrected"]):
        sub = summary_table[
            (summary_table["estimator"] == est_name) & (summary_table["group"].isin(groups))
        ].set_index("group")
        maes = [float(sub.loc[g, "mae"]) if g in sub.index else 0.0 for g in groups]
        ax_mae.bar(
            x + (idx - 1) * width,
            maes,
            width=width,
            color=palette[est_name],
            alpha=0.88,
            label=labels[est_name],
        )
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(groups)
    ax_mae.set_title("(c) Mean Absolute Error (MAE) by Group")
    ax_mae.set_xlabel("Connectivity Group")
    ax_mae.set_ylabel("MAE (Demand Units / Epoch)")
    ax_mae.legend(loc="upper right", fontsize=7.5)
    ax_mae.grid(True, axis="y", ls=":", alpha=0.4)

    fig.suptitle(
        "Phase 4 Ethical AI Audit: Reporting Bias, Calibration & Accuracy [SYNTHETIC DATA]",
        fontsize=11.5,
        fontweight="bold",
    )

    png_path = out_dir / "phase4_estimation_audit.png"
    pdf_path = out_dir / "phase4_estimation_audit.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def run_estimation_audit(
    sim_cfg_path: Path = Path("configs/sim/default.yaml"),
    stream_cfg_path: Path = Path("configs/stream/default.yaml"),
    est_cfg_path: Path = Path("configs/estimator/default.yaml"),
    out_dir: Path = Path("docs/figures"),
    results_dir: Path = Path("results"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit estimators on calibration seeds, audit on disjoint seeds, save table and plots."""
    sim_cfg = load_sim_config(sim_cfg_path)
    stream_cfg = load_stream_config(stream_cfg_path)
    est_cfg = load_estimator_config(est_cfg_path)

    cal_runs, zone_meta = _generate_stream_runs(sim_cfg, stream_cfg, est_cfg.calibration_seeds)
    eval_runs, _ = _generate_stream_runs(sim_cfg, stream_cfg, est_cfg.audit_eval_seeds)

    naive = NaiveReportEstimator(use_dedup=False)
    cov_only = CovariateOnlyEstimator(est_cfg)
    cov_only.fit(cal_runs, zone_meta)
    bayes_corr = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=True)
    bayes_corr.fit(cal_runs, zone_meta)

    summary_table, zone_summary = evaluate_estimators(
        [naive, cov_only, bayes_corr], eval_runs, zone_meta, est_cfg
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_table.to_parquet(results_dir / "phase4_audit_summary.parquet", index=False)
    zone_summary.to_parquet(results_dir / "phase4_audit_by_zone.parquet", index=False)
    plot_estimation_audit(summary_table, zone_summary, out_dir)
    return summary_table, zone_summary


def main() -> None:
    """CLI entrypoint for Phase 4 estimation and fairness audit."""
    summary, _ = run_estimation_audit()
    print("[SYNTHETIC] Phase 4 Estimation & Fairness Audit Summary:")
    print(summary.sort_values(["group", "estimator"]).to_string(index=False))


if __name__ == "__main__":
    main()
