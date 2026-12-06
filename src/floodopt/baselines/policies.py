"""Unified rolling-horizon dispatch execution for greedy, MILP baselines, proposed, and oracle."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    DemandEstimator,
    EstimatorConfig,
    NaiveReportEstimator,
    ZoneDemandEstimate,
)
from floodopt.optimize.config import OptimizerConfig
from floodopt.optimize.milp import (
    DispatchExplanation,
    EpochOptimizationProblem,
    solve_epoch_milp,
)
from floodopt.sim.models import DispatchAction, ScorerSummary, SimulationResult
from floodopt.sim.scorer import score_dispatch_log
from floodopt.state.engine import OperationalSnapshot

MethodName = Literal[
    "greedy",
    "conventional",
    "fairness_only",
    "proposed",
    "oracle",
    "ablation_no_uncertainty",
    "ablation_no_fairness",
    "ablation_no_switch",
    "ablation_no_dedup",
    "ablation_no_bias_corr",
]

METHOD_NAMES: tuple[str, ...] = (
    "greedy",
    "conventional",
    "fairness_only",
    "proposed",
    "oracle",
)

ABLATION_NAMES: tuple[str, ...] = (
    "proposed",
    "ablation_no_uncertainty",
    "ablation_no_fairness",
    "ablation_no_switch",
    "ablation_no_dedup",
    "ablation_no_bias_corr",
)


@dataclass
class MethodSpec:
    """Complete specification of estimator + optimizer settings for a named method."""

    name: str
    estimator: DemandEstimator | None
    optimizer_cfg: OptimizerConfig
    is_greedy: bool = False
    is_oracle: bool = False


@dataclass
class PolicyRunOutput:
    """Outputs, telemetry, and ground-truth score for a single policy episode."""

    method: str
    seed: int
    is_oracle: bool
    summary: ScorerSummary
    dispatch_log: list[DispatchAction]
    explanations: list[DispatchExplanation] = field(default_factory=list)
    solve_times_ms: list[float] = field(default_factory=list)
    mip_gaps: list[float] = field(default_factory=list)
    fallback_count: int = 0
    per_epoch_estimates: dict[int, dict[str, ZoneDemandEstimate]] = field(default_factory=dict)


def build_method_spec(
    method: str,
    base_opt_cfg: OptimizerConfig,
    est_cfg: EstimatorConfig,
    fitted_bayes: BayesianBiasCorrectedEstimator,
    fitted_bayes_nodedup: BayesianBiasCorrectedEstimator | None = None,
) -> MethodSpec:
    """Construct estimator + optimizer configuration for a baseline, proposed, or ablation."""
    if method == "greedy":
        return MethodSpec(
            name="greedy",
            estimator=NaiveReportEstimator(use_dedup=False),
            optimizer_cfg=base_opt_cfg.model_copy(deep=True),
            is_greedy=True,
        )
    if method == "conventional":
        opt = base_opt_cfg.model_copy(
            update={
                "uncertainty_mode": "deterministic",
                "k_scenarios": 1,
                "lambda_fair": 0.0,
                "lambda_switch": 0.0,
            }
        )
        return MethodSpec(
            name="conventional",
            estimator=NaiveReportEstimator(use_dedup=False),
            optimizer_cfg=opt,
        )
    if method == "fairness_only":
        opt = base_opt_cfg.model_copy(
            update={
                "uncertainty_mode": "deterministic",
                "k_scenarios": 1,
                "lambda_switch": 0.0,
            }
        )
        return MethodSpec(
            name="fairness_only",
            estimator=NaiveReportEstimator(use_dedup=False),
            optimizer_cfg=opt,
        )
    if method == "proposed":
        return MethodSpec(
            name="proposed",
            estimator=fitted_bayes,
            optimizer_cfg=base_opt_cfg.model_copy(deep=True),
        )
    if method == "oracle":
        opt = base_opt_cfg.model_copy(
            update={"uncertainty_mode": "deterministic", "k_scenarios": 1}
        )
        return MethodSpec(
            name="oracle",
            estimator=None,
            optimizer_cfg=opt,
            is_oracle=True,
        )
    if method == "ablation_no_uncertainty":
        opt = base_opt_cfg.model_copy(
            update={"uncertainty_mode": "deterministic", "k_scenarios": 1}
        )
        return MethodSpec(name="ablation_no_uncertainty", estimator=fitted_bayes, optimizer_cfg=opt)
    if method == "ablation_no_fairness":
        opt = base_opt_cfg.model_copy(update={"lambda_fair": 0.0})
        return MethodSpec(name="ablation_no_fairness", estimator=fitted_bayes, optimizer_cfg=opt)
    if method == "ablation_no_switch":
        opt = base_opt_cfg.model_copy(update={"lambda_switch": 0.0})
        return MethodSpec(name="ablation_no_switch", estimator=fitted_bayes, optimizer_cfg=opt)
    if method == "ablation_no_dedup":
        est = fitted_bayes_nodedup if fitted_bayes_nodedup is not None else fitted_bayes
        return MethodSpec(
            name="ablation_no_dedup",
            estimator=est,
            optimizer_cfg=base_opt_cfg.model_copy(deep=True),
        )
    if method == "ablation_no_bias_corr":
        return MethodSpec(
            name="ablation_no_bias_corr",
            estimator=NaiveReportEstimator(use_dedup=True),
            optimizer_cfg=base_opt_cfg.model_copy(deep=True),
        )
    raise ValueError(f"Unknown method specification: {method}")


def _greedy_epoch_dispatch(
    epoch: int,
    zone_ids: list[str],
    free_unit_ids: list[str],
    tt_mat: np.ndarray,
    backlog_est: np.ndarray,
    urgency: np.ndarray,
    unit_capacity: float,
) -> dict[str, str]:
    """Nearest available unit to highest-priority reported backlog."""
    rem = backlog_est.copy()
    assignments: dict[str, str] = {}
    # Order zones by reported priority (urgency * backlog) descending
    zone_order = list(np.argsort(-(urgency * rem)))
    assigned_units: set[str] = set()

    for zi in zone_order:
        if rem[zi] <= 0.1:
            continue
        while rem[zi] > 0.1 and len(assigned_units) < len(free_unit_ids):
            best_u: str | None = None
            best_tt = float("inf")
            for u_idx, uid in enumerate(free_unit_ids):
                if uid in assigned_units:
                    continue
                tt = float(tt_mat[u_idx, zi])
                if np.isfinite(tt) and tt < best_tt:
                    best_tt = tt
                    best_u = uid
            if best_u is None:
                break
            assignments[best_u] = zone_ids[zi]
            assigned_units.add(best_u)
            rem[zi] = max(0.0, rem[zi] - unit_capacity)
    return assignments


def run_policy_episode(
    spec: MethodSpec,
    sim_res: SimulationResult,
    snapshots_by_epoch: dict[int, OperationalSnapshot],
    unit_capacity_per_epoch: float,
    epoch_min: float = 15.0,
) -> PolicyRunOutput:
    """Execute one full rolling-horizon episode and evaluate against ground truth."""
    gt = sim_res.ground_truth
    zone_ids = gt.zone_ids
    depot_ids = gt.depot_ids
    z_to_i = {z: i for i, z in enumerate(zone_ids)}
    d_to_i = {d: i for i, d in enumerate(depot_ids)}
    n_zones = len(zone_ids)
    n_epochs = len(gt.epoch_times_min)

    rng = np.random.default_rng(sim_res.seed + 99_001)
    zone_meta: pd.DataFrame = sim_res.zone_metadata

    unit_loc: dict[str, str] = dict(gt.unit_home_depots)
    unit_busy_until: dict[str, float] = {uid: 0.0 for uid in gt.unit_home_depots}
    prev_assignments: dict[str, str | None] = {uid: None for uid in gt.unit_home_depots}

    cum_served_est = np.zeros(n_zones, dtype=float)
    cum_demand_est = np.zeros(n_zones, dtype=float)
    backlog_est = np.zeros(n_zones, dtype=float)

    dispatch_log: list[DispatchAction] = []
    all_explanations: list[DispatchExplanation] = []
    solve_times: list[float] = []
    mip_gaps: list[float] = []
    fallback_count = 0
    per_epoch_estimates: dict[int, dict[str, ZoneDemandEstimate]] = {}

    for e in range(n_epochs):
        t_start = float(gt.epoch_times_min[e])
        snap = snapshots_by_epoch[e]

        free_units = sorted(
            uid for uid, busy_t in unit_busy_until.items() if busy_t <= t_start + 1e-6
        )

        # Build travel-time matrix for free units using observable corridor status & network times
        tt_mat = np.full((len(free_units), n_zones), np.inf, dtype=float)
        for u_idx, uid in enumerate(free_units):
            loc = unit_loc[uid]
            if loc in d_to_i:
                tt_mat[u_idx] = gt.depot_to_zone_tt_min[e, d_to_i[loc], :]
            elif loc in z_to_i:
                tt_mat[u_idx] = gt.zone_to_zone_tt_min[e, z_to_i[loc], :]
            if not spec.is_oracle:
                for z_idx, zid in enumerate(zone_ids):
                    if snap.zones[zid].corridor_closed:
                        tt_mat[u_idx, z_idx] = np.inf

        # Obtain demand distribution / true oracle demand
        k_scen = spec.optimizer_cfg.k_scenarios
        if spec.is_oracle:
            new_demand = gt.true_demand_epoch[:, e]
            urgency = gt.true_urgency_epoch[:, e]
            mean_d = new_demand.copy()
            q10_arr = mean_d.copy()
            q90_arr = mean_d.copy()
            eff_demand = backlog_est + new_demand
            scenarios = eff_demand[:, None]
        else:
            assert spec.estimator is not None
            est_map = spec.estimator.predict(snap, zone_meta, gt.zone_connectivity)
            per_epoch_estimates[e] = est_map
            mean_d = np.array([est_map[zid].mean for zid in zone_ids], dtype=float)
            q10_arr = np.array([est_map[zid].q10 for zid in zone_ids], dtype=float)
            q90_arr = np.array([est_map[zid].q90 for zid in zone_ids], dtype=float)
            urgency = np.array(
                [max(1.0, snap.zones[zid].mean_reported_urgency) for zid in zone_ids],
                dtype=float,
            )
            scenarios = np.zeros((n_zones, k_scen), dtype=float)
            for z_idx, zid in enumerate(zone_ids):
                draws = est_map[zid].sample_scenarios(k_scen, rng)
                scenarios[z_idx] = backlog_est[z_idx] + draws

        backlog_before = backlog_est + mean_d
        cum_demand_est += mean_d

        if not free_units:
            assignments: dict[str, str] = {}
        elif spec.is_greedy:
            assignments = _greedy_epoch_dispatch(
                epoch=e,
                zone_ids=zone_ids,
                free_unit_ids=free_units,
                tt_mat=tt_mat,
                backlog_est=backlog_before,
                urgency=urgency,
                unit_capacity=unit_capacity_per_epoch,
            )
        else:
            prob = EpochOptimizationProblem(
                epoch=e,
                zone_ids=zone_ids,
                free_unit_ids=free_units,
                unit_origins={uid: unit_loc[uid] for uid in free_units},
                travel_time_min=tt_mat,
                unit_capacity=unit_capacity_per_epoch,
                demand_scenarios=scenarios,
                urgency_weights=urgency,
                prev_assignments=prev_assignments,
                cum_served_prev=cum_served_est.copy(),
                cum_demand_prev=cum_demand_est.copy(),
                demand_q10=backlog_est + q10_arr,
                demand_q90=backlog_est + q90_arr,
                epoch_min=epoch_min,
            )
            opt_res = solve_epoch_milp(prob, spec.optimizer_cfg)
            assignments = opt_res.assignments
            solve_times.append(opt_res.solve_time_ms)
            mip_gaps.append(opt_res.mip_gap)
            if opt_res.used_fallback:
                fallback_count += 1
            all_explanations.extend(opt_res.explanations)

        # Commit first-stage decisions & update internal rolling state
        planned_cap = np.zeros(n_zones, dtype=float)
        u_to_i = {u: i for i, u in enumerate(free_units)}
        for uid, tgt in assignments.items():
            zi = z_to_i[tgt]
            tt = float(tt_mat[u_to_i[uid], zi])
            if not np.isfinite(tt):
                continue
            dispatch_log.append(
                DispatchAction(
                    epoch=e,
                    unit_id=uid,
                    origin_id=unit_loc[uid],
                    target_zone=tgt,
                    is_synthetic=True,
                )
            )
            unit_loc[uid] = tgt
            unit_busy_until[uid] = max(t_start + epoch_min, t_start + tt)
            prev_assignments[uid] = tgt
            planned_cap[zi] += unit_capacity_per_epoch

        served_est_now = np.minimum(backlog_before, planned_cap)
        cum_served_est += served_est_now
        backlog_est = np.maximum(0.0, backlog_before - served_est_now)

    summary = score_dispatch_log(
        gt, dispatch_log, unit_capacity_per_epoch=unit_capacity_per_epoch, epoch_min=epoch_min
    )
    return PolicyRunOutput(
        method=spec.name,
        seed=sim_res.seed,
        is_oracle=spec.is_oracle,
        summary=summary,
        dispatch_log=dispatch_log,
        explanations=all_explanations,
        solve_times_ms=solve_times,
        mip_gaps=mip_gaps,
        fallback_count=fallback_count,
        per_epoch_estimates=per_epoch_estimates,
    )
