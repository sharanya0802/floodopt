"""Publication-grade figure generation strictly from `results/*.parquet`."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_METHOD_ORDER = ["greedy", "conventional", "fairness_only", "proposed", "oracle"]
_METHOD_LABELS = {
    "greedy": "Greedy",
    "conventional": "Conv. MILP",
    "fairness_only": "Fair-Only MILP",
    "proposed": "Proposed (Ours)",
    "oracle": "Oracle (Upper Bound)",
}
_METHOD_COLORS = {
    "greedy": "#64748b",
    "conventional": "#2563eb",
    "fairness_only": "#d97706",
    "proposed": "#059669",
    "oracle": "#0f172a",
}


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def plot_main_comparison(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot unmet demand fraction and max-min disparity across scenarios with 95% CIs."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    scenarios = summary_df["scenario"].drop_duplicates().tolist()
    labels_sc = (
        summary_df.drop_duplicates("scenario").set_index("scenario")["scenario_label"].to_dict()
    )

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), constrained_layout=True, sharex=True)
    x = np.arange(len(scenarios))
    width = 0.16

    panels = [
        (axes[0], "unmet_fraction", "(a) Unmet Rescue Demand Fraction (Lower is Better)"),
        (axes[1], "max_min_gap", "(b) Max–Min Served Ratio Disparity Gap (Lower is Fairer)"),
    ]
    for ax, metric, title in panels:
        for m_idx, method in enumerate(_METHOD_ORDER):
            sub = summary_df[summary_df["method"] == method].set_index("scenario")
            means = [
                float(sub.loc[s, f"{metric}_mean"]) if s in sub.index else 0.0 for s in scenarios
            ]
            lo = [
                max(0.0, means[i] - float(sub.loc[s, f"{metric}_ci_lo"])) if s in sub.index else 0.0
                for i, s in enumerate(scenarios)
            ]
            hi = [
                max(0.0, float(sub.loc[s, f"{metric}_ci_hi"]) - means[i]) if s in sub.index else 0.0
                for i, s in enumerate(scenarios)
            ]
            hatch = "//" if method == "oracle" else None
            ax.bar(
                x + (m_idx - 2.0) * width,
                means,
                width=width,
                yerr=[lo, hi],
                capsize=2.5,
                color=_METHOD_COLORS[method],
                alpha=0.88 if method != "oracle" else 0.55,
                hatch=hatch,
                edgecolor="#0f172a" if method == "oracle" else None,
                label=_METHOD_LABELS[method],
            )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Fraction / Ratio Gap")
        ax.grid(True, axis="y", ls=":", alpha=0.4)
        ax.legend(loc="upper left", ncol=5, fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels_sc[s] for s in scenarios], rotation=18, ha="right")
    fig.suptitle(
        "Main Scenario Comparison Across Stress Regimes (Mean ± 95% Bootstrap CI, SYNTHETIC)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig3_main_comparison.pdf")
    fig.savefig(out_dir / "fig3_main_comparison.png", dpi=220)
    plt.close(fig)


def plot_interaction_regimes(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Visualize efficiency-vs-equity tradeoffs across scenarios (interaction analysis)."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)

    # Panel (a): Disparity reduction (Conv - Proposed) vs Unmet change (Proposed - Conv)
    conv = summary_df[summary_df["method"] == "conventional"].set_index("scenario")
    prop = summary_df[summary_df["method"] == "proposed"].set_index("scenario")
    fair = summary_df[summary_df["method"] == "fairness_only"].set_index("scenario")

    scenarios = conv.index.tolist()
    disp_gain_prop = (
        conv.loc[scenarios, "max_min_gap_mean"] - prop.loc[scenarios, "max_min_gap_mean"]
    ).to_numpy()
    unmet_cost_prop = (
        prop.loc[scenarios, "unmet_fraction_mean"] - conv.loc[scenarios, "unmet_fraction_mean"]
    ).to_numpy()

    disp_gain_fair = (
        conv.loc[scenarios, "max_min_gap_mean"] - fair.loc[scenarios, "max_min_gap_mean"]
    ).to_numpy()
    unmet_cost_fair = (
        fair.loc[scenarios, "unmet_fraction_mean"] - conv.loc[scenarios, "unmet_fraction_mean"]
    ).to_numpy()

    axes[0].scatter(
        disp_gain_prop, unmet_cost_prop, color="#059669", s=70, label="Proposed vs Conv."
    )
    axes[0].scatter(
        disp_gain_fair,
        unmet_cost_fair,
        color="#d97706",
        marker="^",
        s=70,
        label="Fair-Only vs Conv.",
    )
    for i, sc in enumerate(scenarios):
        axes[0].annotate(
            sc.replace("_", "\n"),
            (disp_gain_prop[i], unmet_cost_prop[i]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7,
        )
    axes[0].axhline(0.0, color="#334155", ls="--", lw=1.0)
    axes[0].axvline(0.0, color="#334155", ls="--", lw=1.0)
    axes[0].set_title(
        "(a) Equity Gain vs. Efficiency Delta Relative to Conv. MILP", fontweight="bold"
    )
    axes[0].set_xlabel("Disparity Reduction (Conv. Gap − Method Gap, >0 Better)")
    axes[0].set_ylabel("Unmet Fraction Change (<0 More Efficient)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, ls=":", alpha=0.4)

    # Panel (b): Worst-zone served fraction across key information-stress scenarios
    focus = [
        s
        for s in [
            "baseline",
            "high_report_loss",
            "strong_spatial_skew",
            "low_fleet",
            "combined_worst_case",
        ]
        if s in scenarios
    ]
    x = np.arange(len(focus))
    w = 0.2
    for idx, m in enumerate(["greedy", "conventional", "fairness_only", "proposed"]):
        sub = summary_df[summary_df["method"] == m].set_index("scenario")
        vals = [float(sub.loc[s, "worst_zone_served_mean"]) for s in focus]
        axes[1].bar(
            x + (idx - 1.5) * w, vals, width=w, color=_METHOD_COLORS[m], label=_METHOD_LABELS[m]
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("_", "\n") for s in focus])
    axes[1].set_title("(b) Worst-Zone Served Fraction by Stress Regime", fontweight="bold")
    axes[1].set_ylabel("Worst-Zone Served Fraction (Higher is Fairer)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, axis="y", ls=":", alpha=0.4)

    fig.suptitle(
        "Interaction Analysis: When Fairness & Uncertainty Help Most [SYNTHETIC]",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig4_interaction_regimes.pdf")
    fig.savefig(out_dir / "fig4_interaction_regimes.png", dpi=220)
    plt.close(fig)


def plot_ablations(ab_summary: pd.DataFrame, out_dir: Path) -> None:
    """Plot ablation deltas relative to full Proposed across ablation scenarios."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    ab_order = [
        "ablation_no_bias_corr",
        "ablation_no_dedup",
        "ablation_no_uncertainty",
        "ablation_no_fairness",
        "ablation_no_switch",
    ]
    ab_labels = {
        "ablation_no_bias_corr": "− Bias Corr.",
        "ablation_no_dedup": "− Dedup",
        "ablation_no_uncertainty": "− Uncertainty/CVaR",
        "ablation_no_fairness": "− Fairness",
        "ablation_no_switch": "− Switch Penalty",
    }
    scenarios = ab_summary["scenario"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

    metrics = [
        (axes[0], "max_min_gap_mean", "Δ Max–Min Disparity (>0 = Worse)"),
        (axes[1], "unmet_fraction_mean", "Δ Unmet Fraction (>0 = Worse)"),
        (axes[2], "reassignment_count_mean", "Δ Reassignments (>0 = More Thrashing)"),
    ]
    x = np.arange(len(ab_order))
    w = 0.25
    sc_colors = ["#0284c7", "#d97706", "#dc2626"]
    for ax, col, title in metrics:
        for s_idx, sc in enumerate(scenarios):
            sub = ab_summary[ab_summary["scenario"] == sc].set_index("method")
            base_v = float(sub.loc["proposed", col])
            deltas = [float(sub.loc[m, col]) - base_v if m in sub.index else 0.0 for m in ab_order]
            ax.bar(
                x + (s_idx - (len(scenarios) - 1) / 2.0) * w,
                deltas,
                width=w,
                color=sc_colors[s_idx % len(sc_colors)],
                alpha=0.88,
                label=sc.replace("_", " "),
            )
        ax.axhline(0.0, color="#0f172a", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([ab_labels[m] for m in ab_order], rotation=22, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", ls=":", alpha=0.4)
        ax.legend(fontsize=7.5)

    fig.suptitle(
        "Ablation Study: Component Impact Relative to Full Proposed System [SYNTHETIC]",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig5_ablations.pdf")
    fig.savefig(out_dir / "fig5_ablations.png", dpi=220)
    plt.close(fig)


def plot_compute_latency(main_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot HiGHS optimization solve-time distribution across MILP methods."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    milp_methods = ["conventional", "fairness_only", "proposed", "oracle"]
    fig, ax = plt.subplots(figsize=(8.0, 4.5), constrained_layout=True)

    data = [
        main_df[main_df["method"] == m]["p95_solve_ms"].to_numpy(dtype=float) for m in milp_methods
    ]
    bp = ax.boxplot(data, tick_labels=[_METHOD_LABELS[m] for m in milp_methods], patch_artist=True)
    for patch, m in zip(bp["boxes"], milp_methods, strict=True):
        patch.set_facecolor(_METHOD_COLORS[m])
        patch.set_alpha(0.75)

    ax.axhline(2000.0, color="#dc2626", ls="--", lw=1.3, label="Operational Cap (2000 ms)")
    ax.set_title(
        "Per-Episode P95 Optimization Solve Time Across MILP Variants [SYNTHETIC]",
        fontweight="bold",
    )
    ax.set_ylabel("P95 Solve Time per Decision Epoch (ms)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, axis="y", ls=":", alpha=0.4)

    fig.savefig(out_dir / "fig7_compute_latency.pdf")
    fig.savefig(out_dir / "fig7_compute_latency.png", dpi=220)
    plt.close(fig)


def generate_all_paper_figures(results_dir: Path, paper_fig_dir: Path) -> None:
    """Copy Phase 1/4/5 figures and generate Phase 6 comparison/ablation figures from results."""
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(
        Path("docs/figures/phase1_chennai_geography.pdf"), paper_fig_dir / "fig1_geography.pdf"
    )
    _copy_if_exists(
        Path("docs/figures/phase1_chennai_geography.png"), paper_fig_dir / "fig1_geography.png"
    )
    _copy_if_exists(
        Path("docs/figures/phase4_estimation_audit.pdf"),
        paper_fig_dir / "fig2_estimation_audit.pdf",
    )
    _copy_if_exists(
        Path("docs/figures/phase4_estimation_audit.png"),
        paper_fig_dir / "fig2_estimation_audit.png",
    )
    _copy_if_exists(
        Path("docs/figures/phase5_pareto_frontier.pdf"), paper_fig_dir / "fig6_pareto_frontier.pdf"
    )
    _copy_if_exists(
        Path("docs/figures/phase5_pareto_frontier.png"), paper_fig_dir / "fig6_pareto_frontier.png"
    )

    main_df = pd.read_parquet(results_dir / "main_runs.parquet")
    summary_df = pd.read_parquet(results_dir / "main_summary.parquet")
    ab_summary = pd.read_parquet(results_dir / "ablation_summary.parquet")

    plot_main_comparison(summary_df, paper_fig_dir)
    plot_interaction_regimes(summary_df, paper_fig_dir)
    plot_ablations(ab_summary, paper_fig_dir)
    plot_compute_latency(main_df, paper_fig_dir)
