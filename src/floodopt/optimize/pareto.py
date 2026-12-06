"""Phase 5 Pareto frontier sensitivity study (unmet demand vs. disparity)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from floodopt.baselines.policies import build_method_spec, run_policy_episode
from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    load_estimator_config,
)
from floodopt.optimize.config import OptimizerConfig, load_optimizer_config
from floodopt.sim.config import load_sim_config
from floodopt.sim.runner import run_simulation
from floodopt.state.config import load_stream_config
from floodopt.stream.lite import run_lite_stream


def run_pareto_study(
    seeds: list[int] | None = None,
    lambda_fairs: list[float] | None = None,
    results_dir: Path = Path("results"),
    fig_dir: Path = Path("docs/figures"),
) -> pd.DataFrame:
    """Sweep `lambda_fair` and uncertainty mode across seeds for the efficiency-equity frontier."""
    eval_seeds = [42, 43, 44, 45, 46] if seeds is None else seeds
    fairs = [0.0, 0.2, 0.5, 0.85, 1.5, 3.0] if lambda_fairs is None else lambda_fairs

    sim_cfg = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    est_cfg = load_estimator_config(Path("configs/estimator/default.yaml"))
    base_opt = load_optimizer_config(Path("configs/optimizer/default.yaml"))

    # Fit Bayesian estimator on disjoint calibration seeds
    cal_runs = []
    zone_meta = None
    for s in est_cfg.calibration_seeds[:6]:
        sr = run_simulation(sim_cfg, seed=s)
        zone_meta = sr.zone_metadata
        st_res = run_lite_stream(
            sr.stream_events,
            sr.ground_truth.zone_ids,
            stream_cfg,
            len(sr.ground_truth.epoch_times_min),
        )
        cal_runs.append((st_res.snapshots_by_epoch, sr.ground_truth))
    assert zone_meta is not None
    bayes = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=True)
    bayes.fit(cal_runs, zone_meta)

    # Pre-run simulation + stream replay once per eval seed
    eval_episodes = []
    for s in eval_seeds:
        sr = run_simulation(sim_cfg, seed=s)
        st_res = run_lite_stream(
            sr.stream_events,
            sr.ground_truth.zone_ids,
            stream_cfg,
            len(sr.ground_truth.epoch_times_min),
        )
        eval_episodes.append((sr, st_res.snapshots_by_epoch))

    rows: list[dict[str, float | str | int]] = []
    for unc_mode in ("deterministic", "stochastic_cvar"):
        for lf in fairs:
            opt_cfg = OptimizerConfig(
                **{
                    **base_opt.model_dump(),
                    "uncertainty_mode": unc_mode,
                    "k_scenarios": 1 if unc_mode == "deterministic" else base_opt.k_scenarios,
                    "lambda_fair": lf,
                }
            )
            spec = build_method_spec("proposed", opt_cfg, est_cfg, bayes)
            for sr, snaps in eval_episodes:
                out = run_policy_episode(
                    spec, sr, snaps, sim_cfg.knobs.unit_capacity_per_epoch, sim_cfg.epoch_min
                )
                rows.append(
                    {
                        "uncertainty_mode": unc_mode,
                        "lambda_fair": lf,
                        "seed": sr.seed,
                        "unmet_fraction": out.summary.unmet_fraction,
                        "max_min_gap": out.summary.max_min_served_gap,
                        "gini": out.summary.gini_served_fraction,
                        "worst_zone_served": out.summary.worst_zone_served_fraction,
                        "mean_solve_ms": float(pd.Series(out.solve_times_ms).mean())
                        if out.solve_times_ms
                        else 0.0,
                    }
                )

    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(results_dir / "phase5_pareto.parquet", index=False)

    agg = df.groupby(["uncertainty_mode", "lambda_fair"], as_index=False).mean(numeric_only=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)

    colors = {"deterministic": "#2563eb", "stochastic_cvar": "#059669"}
    labels = {"deterministic": "Deterministic Mean", "stochastic_cvar": "Stochastic + CVaR"}
    for mode in ("deterministic", "stochastic_cvar"):
        sub = agg[agg["uncertainty_mode"] == mode].sort_values("lambda_fair")
        ax.plot(
            sub["max_min_gap"],
            sub["unmet_fraction"],
            marker="o",
            lw=2.0,
            color=colors[mode],
            label=labels[mode],
        )
        for _, r in sub.iterrows():
            ax.annotate(
                f"λ={r['lambda_fair']:.2f}",
                xy=(float(r["max_min_gap"]), float(r["unmet_fraction"])),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
            )

    ax.set_title("Phase 5 Pareto Frontier: Unmet Demand vs. Disparity [SYNTHETIC DATA]")
    ax.set_xlabel("Max–Min Served Fraction Disparity Gap (lower is fairer)")
    ax.set_ylabel("Unmet Rescue Demand Fraction (lower is more efficient)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, ls=":", alpha=0.45)

    fig.savefig(fig_dir / "phase5_pareto_frontier.png", dpi=220)
    fig.savefig(fig_dir / "phase5_pareto_frontier.pdf")
    plt.close(fig)
    return agg


def main() -> None:
    """CLI entrypoint for Phase 5 Pareto sensitivity study."""
    agg = run_pareto_study()
    print("[SYNTHETIC] Phase 5 Pareto Frontier Summary:")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
