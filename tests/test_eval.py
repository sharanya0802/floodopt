"""Unit and regression tests for `floodopt.eval` and `floodopt.baselines`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from floodopt.eval.stats import bootstrap_ci, cliffs_delta, compute_paired_tests, holm_bonferroni


def test_stats_helpers() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    mean_v, lo, hi = bootstrap_ci(arr, n_resamples=400, seed=42)
    assert mean_v == pytest.approx(3.0)
    assert 1.0 <= lo <= mean_v <= hi <= 5.0

    # Holm-Bonferroni monotonicity
    adj = holm_bonferroni([0.005, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.015)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)

    # Cliff's delta
    assert cliffs_delta(np.array([1, 2, 3]), np.array([4, 5, 6])) == pytest.approx(-1.0)
    assert cliffs_delta(np.array([4, 5, 6]), np.array([1, 2, 3])) == pytest.approx(1.0)


def test_paired_wilcoxon_dataframe() -> None:
    rows = []
    for seed in range(10):
        rows.append(
            {
                "scenario": "baseline",
                "seed": seed,
                "method": "proposed",
                "unmet_fraction": 0.20 + 0.005 * seed,
                "max_min_gap": 0.30 + 0.01 * seed,
                "gini": 0.10,
                "worst_zone_served": 0.65,
                "reassignment_count": 4.0,
            }
        )
        rows.append(
            {
                "scenario": "baseline",
                "seed": seed,
                "method": "greedy",
                "unmet_fraction": 0.35 + 0.005 * seed,
                "max_min_gap": 0.60 + 0.01 * seed,
                "gini": 0.25,
                "worst_zone_served": 0.35,
                "reassignment_count": 8.0,
            }
        )
    df = pd.DataFrame(rows)
    res = compute_paired_tests(
        df, comparators=("greedy",), metrics=("unmet_fraction", "max_min_gap")
    )
    assert len(res) == 2
    assert bool(res.loc[0, "significant_005"]) is True
    assert float(res.loc[0, "mean_diff"]) < 0.0


@pytest.mark.skipif(
    not Path("data/processed/zones.parquet").exists(),
    reason="Processed Chennai geo artifacts required",
)
def test_baseline_and_proposed_episode_regression() -> None:
    from floodopt.baselines.policies import build_method_spec, run_policy_episode
    from floodopt.estimation.estimators import (
        BayesianBiasCorrectedEstimator,
        load_estimator_config,
    )
    from floodopt.optimize.config import load_optimizer_config
    from floodopt.sim.config import load_sim_config
    from floodopt.sim.runner import run_simulation
    from floodopt.state.config import load_stream_config
    from floodopt.stream.lite import run_lite_stream

    sim_cfg = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    est_cfg = load_estimator_config(Path("configs/estimator/default.yaml"))
    opt_cfg = load_optimizer_config(Path("configs/optimizer/default.yaml"))

    cal_runs = []
    meta = None
    for s in [1001, 1002, 1003]:
        sr = run_simulation(sim_cfg, seed=s)
        meta = sr.zone_metadata
        st_r = run_lite_stream(
            sr.stream_events,
            sr.ground_truth.zone_ids,
            stream_cfg,
            len(sr.ground_truth.epoch_times_min),
        )
        cal_runs.append((st_r.snapshots_by_epoch, sr.ground_truth))
    assert meta is not None
    bayes = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=True)
    bayes.fit(cal_runs, meta)

    eval_sr = run_simulation(sim_cfg, seed=42)
    eval_st = run_lite_stream(
        eval_sr.stream_events,
        eval_sr.ground_truth.zone_ids,
        stream_cfg,
        len(eval_sr.ground_truth.epoch_times_min),
    )

    out_greedy = run_policy_episode(
        build_method_spec("greedy", opt_cfg, est_cfg, bayes),
        eval_sr,
        eval_st.snapshots_by_epoch,
        sim_cfg.knobs.unit_capacity_per_epoch,
        sim_cfg.epoch_min,
    )
    out_prop = run_policy_episode(
        build_method_spec("proposed", opt_cfg, est_cfg, bayes),
        eval_sr,
        eval_st.snapshots_by_epoch,
        sim_cfg.knobs.unit_capacity_per_epoch,
        sim_cfg.epoch_min,
    )
    out_oracle = run_policy_episode(
        build_method_spec("oracle", opt_cfg, est_cfg, bayes),
        eval_sr,
        eval_st.snapshots_by_epoch,
        sim_cfg.knobs.unit_capacity_per_epoch,
        sim_cfg.epoch_min,
    )

    for out in (out_greedy, out_prop, out_oracle):
        assert out.summary.conservation_violations == 0
        assert out.summary.infeasible_dispatch_count == 0
        assert 0.0 <= out.summary.unmet_fraction <= 1.0
    assert out_oracle.summary.unmet_fraction <= out_prop.summary.unmet_fraction + 0.05
