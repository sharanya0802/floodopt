"""Rolling-horizon stochastic & fairness-aware MILP solver powered by HiGHS."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import structlog
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from floodopt.optimize.config import OptimizerConfig

logger = structlog.get_logger(__name__)


@dataclass
class DispatchExplanation:
    """Human-readable explanation for a single unit assignment decision."""

    epoch: int
    unit_id: str
    origin_id: str
    target_zone: str
    travel_time_min: float
    target_demand_mean: float
    target_demand_q10: float
    target_demand_q90: float
    target_urgency: float
    target_prior_served_ratio: float
    city_avg_served_ratio: float
    rejected_alternative_zone: str | None
    rejection_reason: str
    summary_text: str


@dataclass
class EpochOptimizationProblem:
    """All inputs required to solve one rolling-horizon decision epoch."""

    epoch: int
    zone_ids: list[str]
    free_unit_ids: list[str]
    unit_origins: dict[str, str]
    travel_time_min: np.ndarray  # shape: (n_free_units, n_zones), inf if closed
    unit_capacity: float
    demand_scenarios: np.ndarray  # shape: (n_zones, K), current + backlog demand
    urgency_weights: np.ndarray  # shape: (n_zones,)
    prev_assignments: dict[str, str | None]
    cum_served_prev: np.ndarray  # shape: (n_zones,)
    cum_demand_prev: np.ndarray  # shape: (n_zones,)
    demand_q10: np.ndarray | None = None
    demand_q90: np.ndarray | None = None
    epoch_min: float = 15.0


@dataclass
class EpochOptimizationResult:
    """First-stage committed assignments, solver telemetry, and explanations."""

    epoch: int
    assignments: dict[str, str]  # unit_id -> target_zone
    solve_time_ms: float
    mip_gap: float
    objective_value: float
    solver_status: str
    used_fallback: bool
    explanations: list[DispatchExplanation] = field(default_factory=list)


def _greedy_fallback(prob: EpochOptimizationProblem) -> dict[str, str]:
    """Deterministic greedy-feasible fallback if HiGHS times out or fails."""
    n_z = len(prob.zone_ids)
    mean_d = np.mean(prob.demand_scenarios, axis=1)
    remaining_d = mean_d.copy()
    assignments: dict[str, str] = {}

    for u_idx, uid in enumerate(prob.free_unit_ids):
        best_z: int | None = None
        best_score = -1.0
        for z_idx in range(n_z):
            tt = float(prob.travel_time_min[u_idx, z_idx])
            if not np.isfinite(tt):
                continue
            denom = max(float(prob.cum_demand_prev[z_idx] + mean_d[z_idx]), 1.0)
            ratio = float(prob.cum_served_prev[z_idx]) / denom
            need = max(remaining_d[z_idx], 0.05)
            score = (
                float(prob.urgency_weights[z_idx])
                * need
                * (1.5 - min(ratio, 1.0))
                / (1.0 + 0.05 * tt)
            )
            if score > best_score:
                best_score = score
                best_z = z_idx
        if best_z is not None and mean_d[best_z] > 1e-6:
            assignments[uid] = prob.zone_ids[best_z]
            remaining_d[best_z] = max(0.0, remaining_d[best_z] - prob.unit_capacity)
    return assignments


def _build_explanations(
    prob: EpochOptimizationProblem,
    assignments: dict[str, str],
) -> list[DispatchExplanation]:
    """Generate explainable dispatch rationales including fairness context and runner-up."""
    mean_d = np.mean(prob.demand_scenarios, axis=1)
    q10 = mean_d * 0.6 if prob.demand_q10 is None else prob.demand_q10
    q90 = mean_d * 1.4 if prob.demand_q90 is None else prob.demand_q90

    prior_ratios = np.ones(len(prob.zone_ids), dtype=float)
    active_ratios: list[float] = []
    for z_idx in range(len(prob.zone_ids)):
        denom = float(prob.cum_demand_prev[z_idx] + mean_d[z_idx])
        if denom > 0.2:
            r = min(1.0, float(prob.cum_served_prev[z_idx]) / denom)
            prior_ratios[z_idx] = r
            active_ratios.append(r)
    city_avg = float(np.mean(active_ratios)) if active_ratios else 1.0

    z_to_i = {z: i for i, z in enumerate(prob.zone_ids)}
    explanations: list[DispatchExplanation] = []
    for u_idx, uid in enumerate(prob.free_unit_ids):
        if uid not in assignments:
            continue
        tgt = assignments[uid]
        zi = z_to_i[tgt]
        tt = float(prob.travel_time_min[u_idx, zi])

        # Find best feasible alternative zone not chosen for this unit
        alt_zone: str | None = None
        alt_reason = "no feasible alternative zone with positive demand"
        best_alt_score = -1.0
        for az_i, az_id in enumerate(prob.zone_ids):
            if az_i == zi:
                continue
            att = float(prob.travel_time_min[u_idx, az_i])
            if not np.isfinite(att) or mean_d[az_i] <= 0.1:
                continue
            sc = float(prob.urgency_weights[az_i] * mean_d[az_i]) / (1.0 + 0.05 * att)
            if sc > best_alt_score:
                best_alt_score = sc
                alt_zone = az_id
                if prior_ratios[az_i] > prior_ratios[zi] + 0.05:
                    alt_reason = (
                        f"{az_id} already had higher prior served fraction "
                        f"({prior_ratios[az_i]:.2f} vs {prior_ratios[zi]:.2f})"
                    )
                elif att > tt + 3.0:
                    alt_reason = f"{az_id} required longer travel time ({att:.1f} vs {tt:.1f} min)"
                else:
                    alt_reason = f"{tgt} yielded lower combined unmet-demand, CVaR & fairness cost"

        fairness_note = f"prior served ratio {prior_ratios[zi]:.2f} vs city avg {city_avg:.2f}"
        summary = (
            f"Unit {uid} -> {tgt} ({tt:.1f} min): est. demand {mean_d[zi]:.1f} "
            f"[{q10[zi]:.1f}, {q90[zi]:.1f}], urgency {prob.urgency_weights[zi]:.1f}; "
            f"{fairness_note}. Alternative rejected: {alt_reason}."
        )
        explanations.append(
            DispatchExplanation(
                epoch=prob.epoch,
                unit_id=uid,
                origin_id=prob.unit_origins.get(uid, "DEPOT"),
                target_zone=tgt,
                travel_time_min=round(tt, 2),
                target_demand_mean=round(float(mean_d[zi]), 2),
                target_demand_q10=round(float(q10[zi]), 2),
                target_demand_q90=round(float(q90[zi]), 2),
                target_urgency=round(float(prob.urgency_weights[zi]), 2),
                target_prior_served_ratio=round(float(prior_ratios[zi]), 3),
                city_avg_served_ratio=round(city_avg, 3),
                rejected_alternative_zone=alt_zone,
                rejection_reason=alt_reason,
                summary_text=summary,
            )
        )
    return explanations


def solve_epoch_milp(
    prob: EpochOptimizationProblem,
    cfg: OptimizerConfig,
) -> EpochOptimizationResult:
    """Solve one rolling-horizon epoch MILP via HiGHS with fairness, CVaR, and fallback."""
    t_start = time.perf_counter()
    n_u = len(prob.free_unit_ids)
    n_z = len(prob.zone_ids)
    k_scen = prob.demand_scenarios.shape[1]

    if n_u == 0:
        return EpochOptimizationResult(
            epoch=prob.epoch,
            assignments={},
            solve_time_ms=0.0,
            mip_gap=0.0,
            objective_value=0.0,
            solver_status="no_free_units",
            used_fallback=False,
        )

    mean_d = np.mean(prob.demand_scenarios, axis=1)
    # Use deterministic 1-scenario mean if configured
    if cfg.uncertainty_mode == "deterministic":
        scenarios = mean_d[:, None]
        k_eff = 1
    else:
        scenarios = prob.demand_scenarios
        k_eff = k_scen

    # Variable layout offsets
    n_x = n_u * n_z
    n_s = n_z * k_eff
    n_m = n_z * k_eff
    off_x = 0
    off_s = off_x + n_x
    off_m = off_s + n_s
    cursor = off_m + n_m

    use_cvar = cfg.uncertainty_mode == "stochastic_cvar" and cfg.beta_cvar > 0.0 and k_eff > 1
    off_eta = cursor
    off_xi = off_eta + 1
    if use_cvar:
        cursor += 1 + k_eff

    # Reachable active-need zones for geographic equity (closed zones cannot receive service now)
    total_need = np.maximum(prob.cum_served_prev + mean_d, 0.0)
    active_zones = [
        z
        for z in range(n_z)
        if (prob.cum_demand_prev[z] + mean_d[z]) >= cfg.min_active_zone_demand
        and bool(np.any(np.isfinite(prob.travel_time_min[:, z])))
    ]
    n_act = len(active_zones)
    use_fair = cfg.lambda_fair > 0.0 and n_act > 0

    off_r = cursor
    off_rmin = off_r + n_act
    off_rmax = off_rmin + 1
    off_sigma = off_rmax + 1
    off_gini = off_rmin + 1
    n_pairs = (n_act * (n_act - 1)) // 2

    if use_fair:
        if cfg.fairness_mode == "max_min":
            cursor += n_act + 1
        elif cfg.fairness_mode == "disparity_bound":
            cursor += n_act + 3
        elif cfg.fairness_mode == "gini":
            cursor += n_act + 1 + n_pairs

    n_vars = cursor
    c = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    integrality = np.zeros(n_vars, dtype=int)

    # 1. Assignment variables x[u, z]
    for u in range(n_u):
        uid = prob.free_unit_ids[u]
        prev_z = prob.prev_assignments.get(uid)
        for z in range(n_z):
            idx = off_x + u * n_z + z
            integrality[idx] = 1
            tt = float(prob.travel_time_min[u, z])
            if not np.isfinite(tt):
                ub[idx] = 0.0
            else:
                ub[idx] = 1.0
                switch_cost = (
                    cfg.lambda_switch
                    if (prev_z is not None and prob.zone_ids[z] != prev_z)
                    else 0.0
                )
                c[idx] = cfg.lambda_delay * tt + switch_cost

    # 2. Unmet demand m[z, k] objective: (1/K) * w_z
    for z in range(n_z):
        w_z = float(prob.urgency_weights[z])
        for k in range(k_eff):
            c[off_m + z * k_eff + k] = w_z / float(k_eff)

    # 3. CVaR variables
    if use_cvar:
        lb[off_eta] = -np.inf
        ub[off_eta] = np.inf
        c[off_eta] = cfg.beta_cvar
        cvar_denom = (1.0 - cfg.cvar_alpha) * float(k_eff)
        for k in range(k_eff):
            c[off_xi + k] = cfg.beta_cvar / cvar_denom

    # 4. Fairness variables & objective (scaled by active need magnitude for consistent lambda)
    fair_scale = max(float(np.mean(mean_d[active_zones])) * float(n_act), 1.0) if use_fair else 1.0
    if use_fair:
        for a in range(n_act):
            ub[off_r + a] = 1.0
        ub[off_rmin] = 1.0
        if cfg.fairness_mode == "max_min":
            # Minimize lambda_fair * fair_scale * (1 - r_min)
            c[off_rmin] = -cfg.lambda_fair * fair_scale
        elif cfg.fairness_mode == "disparity_bound":
            ub[off_rmax] = 1.0
            c[off_rmax] = cfg.lambda_fair * fair_scale
            c[off_rmin] = -cfg.lambda_fair * fair_scale
            c[off_sigma] = 5.0 * cfg.lambda_fair * fair_scale
        elif cfg.fairness_mode == "gini":
            c[off_rmin] = -0.5 * cfg.lambda_fair * fair_scale
            gini_denom = max(float(n_act * n_act), 1.0)
            for p in range(n_pairs):
                c[off_gini + p] = cfg.lambda_fair * fair_scale / gini_denom

    # Build sparse constraint matrix
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    def _add_row(entries: list[tuple[int, float]], low: float, high: float) -> None:
        r_idx = len(con_lb)
        for col_i, val in entries:
            rows.append(r_idx)
            cols.append(col_i)
            vals.append(val)
        con_lb.append(low)
        con_ub.append(high)

    # C1: Each free unit assigned to at most one zone
    for u in range(n_u):
        _add_row([(off_x + u * n_z + z, 1.0) for z in range(n_z)], -np.inf, 1.0)

    # C2 & C3: Scenario demand balance and capacity bound
    gamma = np.zeros((n_u, n_z), dtype=float)
    for u in range(n_u):
        for z in range(n_z):
            tt = float(prob.travel_time_min[u, z])
            if np.isfinite(tt):
                if tt <= prob.epoch_min:
                    gamma[u, z] = 1.0
                else:
                    gamma[u, z] = max(0.25, 1.0 - 0.5 * (tt / prob.epoch_min - 1.0))

    for z in range(n_z):
        for k in range(k_eff):
            d_zk = float(max(scenarios[z, k], 0.0))
            s_idx = off_s + z * k_eff + k
            m_idx = off_m + z * k_eff + k
            # s + m == d_zk
            _add_row([(s_idx, 1.0), (m_idx, 1.0)], d_zk, d_zk)
            # s - sum_u (c_u * gamma[u,z] * x[u,z]) <= 0
            cap_entries = [(s_idx, 1.0)]
            for u in range(n_u):
                if gamma[u, z] > 0.0:
                    cap_entries.append((off_x + u * n_z + z, -prob.unit_capacity * gamma[u, z]))
            _add_row(cap_entries, -np.inf, 0.0)

    # C4: CVaR constraints: xi_k + eta - sum_z w_z * m_{z,k} >= 0
    if use_cvar:
        for k in range(k_eff):
            entries = [(off_xi + k, 1.0), (off_eta, 1.0)]
            for z in range(n_z):
                entries.append((off_m + z * k_eff + k, -float(prob.urgency_weights[z])))
            _add_row(entries, 0.0, np.inf)

    # C5: Fairness constraints
    if use_fair:
        for a, z in enumerate(active_zones):
            denom = max(float(total_need[z]), float(prob.cum_demand_prev[z] + mean_d[z]), 1.0)
            # r[a] - (1/(K*denom)) * sum_k s[z,k] == cum_served_prev[z] / denom
            r_entries = [(off_r + a, 1.0)]
            coeff = -1.0 / (float(k_eff) * denom)
            for k in range(k_eff):
                r_entries.append((off_s + z * k_eff + k, coeff))
            rhs = min(1.0, float(prob.cum_served_prev[z]) / denom)
            _add_row(r_entries, rhs, rhs)

            # r[a] - r_min >= 0
            _add_row([(off_r + a, 1.0), (off_rmin, -1.0)], 0.0, np.inf)
            if cfg.fairness_mode == "disparity_bound":
                # r_max - r[a] >= 0
                _add_row([(off_rmax, 1.0), (off_r + a, -1.0)], 0.0, np.inf)

        if cfg.fairness_mode == "disparity_bound":
            _add_row(
                [(off_rmax, 1.0), (off_rmin, -1.0), (off_sigma, -1.0)],
                -np.inf,
                cfg.disparity_delta,
            )
        elif cfg.fairness_mode == "gini":
            p_idx = 0
            for a in range(n_act):
                for b in range(a + 1, n_act):
                    g_col = off_gini + p_idx
                    _add_row([(g_col, 1.0), (off_r + a, -1.0), (off_r + b, 1.0)], 0.0, np.inf)
                    _add_row([(g_col, 1.0), (off_r + a, 1.0), (off_r + b, -1.0)], 0.0, np.inf)
                    p_idx += 1

    a_mat = coo_matrix((vals, (rows, cols)), shape=(len(con_lb), n_vars)).tocsc()
    constraints = LinearConstraint(a_mat, np.asarray(con_lb), np.asarray(con_ub))
    bounds = Bounds(lb, ub)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": cfg.time_limit_s, "mip_rel_gap": cfg.mip_rel_gap},
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    if res.x is None or res.status not in (0, 1):
        logger.warning(
            "highs_fallback_triggered",
            epoch=prob.epoch,
            status=int(res.status),
            message=res.message,
        )
        assignments = _greedy_fallback(prob)
        return EpochOptimizationResult(
            epoch=prob.epoch,
            assignments=assignments,
            solve_time_ms=round(elapsed_ms, 2),
            mip_gap=1.0,
            objective_value=float("nan"),
            solver_status=f"fallback_status_{res.status}",
            used_fallback=True,
            explanations=_build_explanations(prob, assignments),
        )

    assignments = {}
    for u, uid in enumerate(prob.free_unit_ids):
        for z, zid in enumerate(prob.zone_ids):
            val = float(res.x[off_x + u * n_z + z])
            if val > 0.5:
                assignments[uid] = zid
                break

    gap_val = float(getattr(res, "mip_gap", 0.0) or 0.0)
    status_str = "optimal" if res.status == 0 else "time_limit_feasible"
    return EpochOptimizationResult(
        epoch=prob.epoch,
        assignments=assignments,
        solve_time_ms=round(elapsed_ms, 2),
        mip_gap=round(gap_val, 5),
        objective_value=round(float(res.fun), 4),
        solver_status=status_str,
        used_fallback=False,
        explanations=_build_explanations(prob, assignments),
    )
