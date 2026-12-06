"""Bootstrap confidence intervals, paired Wilcoxon tests, Holm correction, and effect sizes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute sample mean and 95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute non-parametric Cliff's delta effect size in [-1, 1] for x vs y."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size == 0 or b.size == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    gt = float(np.sum(diff > 1e-12))
    lt = float(np.sum(diff < -1e-12))
    return (gt - lt) / float(a.size * b.size)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values using the Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * float(m - rank))
        adj = max(adj, prev_max)
        prev_max = adj
        adjusted[orig_idx] = adj
    return adjusted


def compute_summary_with_ci(
    df: pd.DataFrame,
    group_cols: list[str],
    metrics: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregate metrics by group with 95% bootstrap CIs."""
    rows: list[dict[str, object]] = []
    for keys, grp in df.groupby(group_cols, sort=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row: dict[str, object] = dict(zip(group_cols, key_tuple, strict=True))
        row["n_seeds"] = len(grp)
        for m in metrics:
            mean_v, lo_v, hi_v = bootstrap_ci(grp[m].to_numpy(dtype=float), seed=seed)
            row[f"{m}_mean"] = mean_v
            row[f"{m}_ci_lo"] = lo_v
            row[f"{m}_ci_hi"] = hi_v
        rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_tests(
    df: pd.DataFrame,
    proposed_method: str = "proposed",
    comparators: tuple[str, ...] = ("greedy", "conventional", "fairness_only"),
    metrics: tuple[str, ...] = (
        "unmet_fraction",
        "max_min_gap",
        "gini",
        "worst_zone_served",
        "reassignment_count",
    ),
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests with Holm-Bonferroni correction per scenario/metric."""
    raw_rows: list[dict[str, object]] = []
    for scenario, sc_df in df.groupby("scenario", sort=False):
        prop_df = sc_df[sc_df["method"] == proposed_method].sort_values("seed")
        if prop_df.empty:
            continue
        for comp in comparators:
            comp_df = sc_df[sc_df["method"] == comp].sort_values("seed")
            if comp_df.empty:
                continue
            merged = prop_df.merge(comp_df, on="seed", suffixes=("_prop", "_comp"))
            if merged.empty:
                continue
            for m in metrics:
                x = merged[f"{m}_prop"].to_numpy(dtype=float)
                y = merged[f"{m}_comp"].to_numpy(dtype=float)
                diff = x - y
                if np.allclose(diff, 0.0):
                    p_val = 1.0
                else:
                    _, p_raw = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                    p_val = float(p_raw)
                raw_rows.append(
                    {
                        "scenario": scenario,
                        "comparator": comp,
                        "metric": m,
                        "n_pairs": len(merged),
                        "proposed_mean": float(np.mean(x)),
                        "comparator_mean": float(np.mean(y)),
                        "mean_diff": float(np.mean(diff)),
                        "cliffs_delta": cliffs_delta(x, y),
                        "p_raw": p_val,
                    }
                )

    out_df = pd.DataFrame(raw_rows)
    if out_df.empty:
        return out_df

    # Apply Holm-Bonferroni across all tests within each metric
    out_df["p_adj"] = 1.0
    for _metric, idx in out_df.groupby("metric").groups.items():
        p_adj = holm_bonferroni(out_df.loc[idx, "p_raw"].tolist())
        out_df.loc[idx, "p_adj"] = p_adj
    out_df["significant_005"] = out_df["p_adj"] < 0.05
    return out_df
