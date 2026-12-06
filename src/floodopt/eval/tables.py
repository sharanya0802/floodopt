"""Generate LaTeX tables directly from `results/*.parquet`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_METHOD_NAMES_TEX = {
    "greedy": "Greedy",
    "conventional": "Conv. MILP",
    "fairness_only": "Fair-Only MILP",
    "proposed": "\\textbf{Proposed}",
    "oracle": "Oracle$^{\\dagger}$",
    "ablation_no_uncertainty": "$-$ Uncertainty",
    "ablation_no_fairness": "$-$ Fairness",
    "ablation_no_switch": "$-$ Switch Penalty",
    "ablation_no_dedup": "$-$ Deduplication",
    "ablation_no_bias_corr": "$-$ Bias Correction",
}


def _fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def generate_all_latex_tables(results_dir: Path, table_dir: Path) -> None:
    """Write all LaTeX result tables strictly from saved Parquet artifacts."""
    table_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_parquet(results_dir / "main_summary.parquet")
    paired = pd.read_parquet(results_dir / "paired_tests.parquet")
    ab_sum = pd.read_parquet(results_dir / "ablation_summary.parquet")

    # Table 1: Main results across scenarios (Unmet Fraction, Max-Min Gap, Gini, Reassignments)
    lines = [
        "% Auto-generated from results/main_summary.parquet (SYNTHETIC DATA)",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Scenario & Method & Unmet Frac. & Max--Min Gap & Gini & Reassign. \\\\",
        "\\midrule",
    ]
    for _sc, grp in summary.groupby("scenario", sort=False):
        sc_lbl = str(grp["scenario_label"].iloc[0]).replace("&", "\\&")
        for idx, (_, r) in enumerate(grp.iterrows()):
            m_lbl = _METHOD_NAMES_TEX.get(str(r["method"]), str(r["method"]))
            sc_col = sc_lbl if idx == 0 else ""
            u_str = _fmt_ci(
                float(r["unmet_fraction_mean"]),
                float(r["unmet_fraction_ci_lo"]),
                float(r["unmet_fraction_ci_hi"]),
            )
            g_str = _fmt_ci(
                float(r["max_min_gap_mean"]),
                float(r["max_min_gap_ci_lo"]),
                float(r["max_min_gap_ci_hi"]),
            )
            lines.append(
                f"{sc_col} & {m_lbl} & {u_str} & {g_str} & "
                f"{float(r['gini_mean']):.3f} & {float(r['reassignment_count_mean']):.1f} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (table_dir / "table1_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Paired Wilcoxon + Holm-Bonferroni significance tests
    p_lines = [
        "% Auto-generated from results/paired_tests.parquet (SYNTHETIC DATA)",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Scenario & Comparator & Metric & $\\Delta$ & Cliff's $\\delta$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    focus_metrics = ("unmet_fraction", "max_min_gap")
    sub_p = paired[paired["metric"].isin(focus_metrics)]
    for _, r in sub_p.iterrows():
        sc = str(r["scenario"]).replace("_", "\\_")
        comp = _METHOD_NAMES_TEX.get(str(r["comparator"]), str(r["comparator"]))
        met = str(r["metric"]).replace("_", "\\_")
        sig = "*" if bool(r["significant_005"]) else ""
        p_lines.append(
            f"{sc} & {comp} & {met} & {float(r['mean_diff']):+.3f} & "
            f"{float(r['cliffs_delta']):+.2f} & {float(r['p_adj']):.4f}{sig} \\\\"
        )
    p_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (table_dir / "table2_paired_stats.tex").write_text("\n".join(p_lines) + "\n", encoding="utf-8")

    # Table 3: Ablation summary
    ab_lines = [
        "% Auto-generated from results/ablation_summary.parquet (SYNTHETIC DATA)",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Scenario & Variant & Unmet Frac. & Max--Min Gap & Reassign. \\\\",
        "\\midrule",
    ]
    for _sc, grp in ab_sum.groupby("scenario", sort=False):
        sc_lbl = str(grp["scenario_label"].iloc[0]).replace("&", "\\&")
        for idx, (_, r) in enumerate(grp.iterrows()):
            m_lbl = _METHOD_NAMES_TEX.get(str(r["method"]), str(r["method"]))
            sc_col = sc_lbl if idx == 0 else ""
            u_m = float(r["unmet_fraction_mean"])
            g_m = float(r["max_min_gap_mean"])
            r_m = float(r["reassignment_count_mean"])
            ab_lines.append(f"{sc_col} & {m_lbl} & {u_m:.3f} & {g_m:.3f} & {r_m:.1f} \\\\")
        ab_lines.append("\\midrule")
    ab_lines[-1] = "\\bottomrule"
    ab_lines.append("\\end{tabular}")
    (table_dir / "table3_ablations.tex").write_text("\n".join(ab_lines) + "\n", encoding="utf-8")

    # Table 4: Phase 4 Estimation Audit (if generated)
    p4_path = results_dir / "phase4_audit_summary.parquet"
    if p4_path.exists():
        p4 = pd.read_parquet(p4_path)
        t4_lines = [
            "% Auto-generated from results/phase4_audit_summary.parquet (SYNTHETIC DATA)",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Estimator & Group & MAE & Bias & Cov80 & Cov90 \\\\",
            "\\midrule",
        ]
        for _, r in p4.sort_values(["group", "estimator"]).iterrows():
            est_lbl = str(r["estimator"]).replace("_", "\\_")
            t4_lines.append(
                f"{est_lbl} & {r['group']} & {float(r['mae']):.3f} & "
                f"{float(r['bias']):+.3f} & {float(r['cov80']):.3f} & {float(r['cov90']):.3f} \\\\"
            )
        t4_lines.extend(["\\bottomrule", "\\end{tabular}"])
        (table_dir / "table4_estimation_audit.tex").write_text(
            "\n".join(t4_lines) + "\n", encoding="utf-8"
        )
