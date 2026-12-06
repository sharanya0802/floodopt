"""Unit and fairness-audit tests for `floodopt.estimation`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from floodopt.estimation.audit import evaluate_estimators
from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    CovariateOnlyEstimator,
    NaiveReportEstimator,
    load_estimator_config,
)
from floodopt.sim.config import load_sim_config
from floodopt.sim.runner import run_simulation
from floodopt.state.config import load_stream_config
from floodopt.stream.lite import run_lite_stream

pytestmark = pytest.mark.skipif(
    not Path("data/processed/zones.parquet").exists(),
    reason="Processed Chennai geo artifacts required",
)


def test_estimators_reduce_low_connectivity_bias_and_calibrate_coverage(tmp_path: Path) -> None:
    sim_cfg = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    est_cfg = load_estimator_config(Path("configs/estimator/default.yaml"))

    cal_runs = []
    zone_meta = None
    for seed in [1001, 1002, 1003, 1004, 1005]:
        res = run_simulation(sim_cfg, seed=seed)
        zone_meta = res.zone_metadata
        sr = run_lite_stream(
            res.stream_events,
            res.ground_truth.zone_ids,
            stream_cfg,
            total_epochs=len(res.ground_truth.epoch_times_min),
        )
        cal_runs.append((sr.snapshots_by_epoch, res.ground_truth))
    assert zone_meta is not None

    eval_runs = []
    for seed in [501, 502, 503, 504]:
        res = run_simulation(sim_cfg, seed=seed)
        sr = run_lite_stream(
            res.stream_events,
            res.ground_truth.zone_ids,
            stream_cfg,
            total_epochs=len(res.ground_truth.epoch_times_min),
        )
        eval_runs.append((sr.snapshots_by_epoch, res.ground_truth))

    naive = NaiveReportEstimator(use_dedup=False)
    cov_only = CovariateOnlyEstimator(est_cfg)
    cov_only.fit(cal_runs, zone_meta)
    bayes = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=True)
    bayes.fit(cal_runs, zone_meta)

    summary, _ = evaluate_estimators([naive, cov_only, bayes], eval_runs, zone_meta, est_cfg)

    low_naive = summary[(summary["estimator"] == "naive_raw") & (summary["group"] == "Low")].iloc[0]
    low_bayes = summary[
        (summary["estimator"] == "bayesian_bias_corrected") & (summary["group"] == "Low")
    ].iloc[0]

    # Bias-corrected estimator substantially reduces negative under-reporting bias in Low group
    assert abs(float(low_bayes["bias"])) < abs(float(low_naive["bias"]))
    # Conformal coverage in Low connectivity group improves over naive Poisson intervals
    assert float(low_bayes["cov80"]) > float(low_naive["cov80"])
    assert float(low_bayes["cov90"]) >= 0.70

    # Verify scenario sampling produces non-negative array of requested length
    sample_snap = eval_runs[0][0][5]
    preds = bayes.predict(sample_snap, zone_meta, eval_runs[0][1].zone_connectivity)
    rng = np.random.default_rng(99)
    draws = preds["Z01"].sample_scenarios(25, rng)
    assert draws.shape == (25,)
    assert np.all(draws >= 0.0)
