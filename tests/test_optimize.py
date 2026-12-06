"""Unit tests for Phase 5 HiGHS MILP optimizer on hand-solvable and edge-case instances."""

from __future__ import annotations

import numpy as np
import pytest

from floodopt.optimize.config import OptimizerConfig
from floodopt.optimize.milp import EpochOptimizationProblem, solve_epoch_milp


def _tiny_problem(
    demand: np.ndarray,
    tt: np.ndarray,
    urgency: np.ndarray | None = None,
    cum_served: np.ndarray | None = None,
    cum_demand: np.ndarray | None = None,
    prev_assign: dict[str, str | None] | None = None,
    capacity: float = 5.0,
) -> EpochOptimizationProblem:
    n_u, n_z = tt.shape
    return EpochOptimizationProblem(
        epoch=0,
        zone_ids=[f"Z{i + 1:02d}" for i in range(n_z)],
        free_unit_ids=[f"U{i + 1:02d}" for i in range(n_u)],
        unit_origins={f"U{i + 1:02d}": "D1" for i in range(n_u)},
        travel_time_min=tt,
        unit_capacity=capacity,
        demand_scenarios=demand,
        urgency_weights=np.ones(n_z) if urgency is None else urgency,
        prev_assignments={} if prev_assign is None else prev_assign,
        cum_served_prev=np.zeros(n_z) if cum_served is None else cum_served,
        cum_demand_prev=np.zeros(n_z) if cum_demand is None else cum_demand,
        epoch_min=15.0,
    )


def test_hand_solvable_efficiency_vs_fairness() -> None:
    # 2 zones, demand=[10, 10], 2 units capacity=5 each.
    # Z01 has urgency=2.0 (closer tt=2), Z02 has urgency=1.0 (tt=4).
    demand = np.array([[10.0], [10.0]])
    tt = np.array([[2.0, 4.0], [2.0, 4.0]])
    urgency = np.array([2.0, 1.0])
    prob = _tiny_problem(demand=demand, tt=tt, urgency=urgency, capacity=5.0)

    # Zero fairness -> both units go to high-urgency Z01 (unmet cost = 2*0 + 1*10 = 10)
    cfg_conv = OptimizerConfig(
        uncertainty_mode="deterministic", lambda_fair=0.0, lambda_delay=0.04, lambda_switch=0.0
    )
    res_conv = solve_epoch_milp(prob, cfg_conv)
    assert res_conv.solver_status == "optimal"
    assert list(res_conv.assignments.values()) == ["Z01", "Z01"]

    # High max-min fairness -> splits 1 unit to Z01 and 1 unit to Z02 (r1=0.5, r2=0.5)
    cfg_fair = OptimizerConfig(
        uncertainty_mode="deterministic",
        fairness_mode="max_min",
        lambda_fair=1.0,
        lambda_delay=0.04,
        lambda_switch=0.0,
    )
    res_fair = solve_epoch_milp(prob, cfg_fair)
    assert res_fair.solver_status == "optimal"
    assert sorted(res_fair.assignments.values()) == ["Z01", "Z02"]
    assert len(res_fair.explanations) == 2

    # Disparity bound & Gini modes also balance the split
    for mode in ("disparity_bound", "gini"):
        cfg_m = OptimizerConfig(
            uncertainty_mode="deterministic",
            fairness_mode=mode,  # type: ignore[arg-type]
            lambda_fair=1.5,
            disparity_delta=0.10,
            lambda_switch=0.0,
        )
        res_m = solve_epoch_milp(prob, cfg_m)
        assert sorted(res_m.assignments.values()) == ["Z01", "Z02"]


def test_closed_roads_infeasible_and_switching_penalty() -> None:
    # Route to Z01 is closed (inf) for U01 -> U01 MUST NOT be assigned to Z01
    demand = np.array([[10.0, 14.0], [8.0, 10.0]])
    tt = np.array([[np.inf, 5.0], [3.0, 6.0]])
    prob = _tiny_problem(
        demand=demand,
        tt=tt,
        prev_assign={"U01": "Z02", "U02": "Z01"},
        capacity=5.0,
    )
    cfg = OptimizerConfig(
        uncertainty_mode="stochastic_cvar",
        k_scenarios=2,
        lambda_fair=0.5,
        lambda_switch=2.0,
    )
    res = solve_epoch_milp(prob, cfg)
    assert res.assignments.get("U01") == "Z02"
    assert res.assignments.get("U02") == "Z01"
    assert not res.used_fallback


def test_cvar_shifts_allocation_toward_high_tail_variance_zone() -> None:
    # Z01: deterministic demand=5.0 (mean=5.0); Z02: 2.0 baseline + 20% tail spike=15.0 (mean=4.6).
    # With 1 unit of capacity=10.0:
    # - Deterministic mean picks Z01 (5.0 > 4.6).
    # - CVaR (alpha=0.80, beta=1.0) picks Z02 to absorb the 15.0 tail spike (unmet_5=10 vs 15)!
    scenarios = np.array(
        [
            [5.0, 5.0, 5.0, 5.0, 5.0],
            [2.0, 2.0, 2.0, 2.0, 15.0],
        ]
    )
    tt = np.array([[3.0, 3.0]])
    prob = _tiny_problem(demand=scenarios, tt=tt, capacity=10.0)

    cfg_det = OptimizerConfig(
        uncertainty_mode="deterministic",
        lambda_fair=0.0,
        lambda_switch=0.0,
        lambda_delay=0.01,
    )
    res_det = solve_epoch_milp(prob, cfg_det)
    assert res_det.assignments["U01"] == "Z01"

    cfg_cvar = OptimizerConfig(
        uncertainty_mode="stochastic_cvar",
        cvar_alpha=0.80,
        beta_cvar=1.0,
        lambda_fair=0.0,
        lambda_switch=0.0,
        lambda_delay=0.01,
    )
    res_cvar = solve_epoch_milp(prob, cfg_cvar)
    assert res_cvar.assignments["U01"] == "Z02"


def test_no_free_units_returns_cleanly() -> None:
    prob = EpochOptimizationProblem(
        epoch=3,
        zone_ids=["Z01", "Z02"],
        free_unit_ids=[],
        unit_origins={},
        travel_time_min=np.zeros((0, 2)),
        unit_capacity=5.0,
        demand_scenarios=np.array([[4.0], [4.0]]),
        urgency_weights=np.array([1.0, 1.0]),
        prev_assignments={},
        cum_served_prev=np.zeros(2),
        cum_demand_prev=np.zeros(2),
    )
    res = solve_epoch_milp(prob, OptimizerConfig())
    assert res.assignments == {}
    assert res.solver_status == "no_free_units"
    assert pytest.approx(0.0) == res.solve_time_ms
