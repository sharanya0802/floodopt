"""Ground-truth evaluator for dispatch logs with strict feasibility and unit conservation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from floodopt.sim.models import DispatchAction, GroundTruthState, ScorerSummary


def _gini_coefficient(values: list[float]) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative values."""
    arr = np.asarray(values, dtype=float)
    if arr.size <= 1 or np.allclose(arr.sum(), 0.0):
        return 0.0
    arr = np.sort(np.maximum(arr, 0.0))
    n = arr.size
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * arr) / (n * np.sum(arr))) - (n + 1.0) / n)


def score_dispatch_log(
    ground_truth: GroundTruthState,
    dispatch_log: list[DispatchAction],
    unit_capacity_per_epoch: float,
    epoch_min: float = 15.0,
) -> ScorerSummary:
    """Score any method's dispatch log against hidden ground truth.

    Enforces:
    - Unit conservation (at most one assignment per unit per epoch; valid unit & target).
    - Road-closure feasibility (cannot traverse closed depot/zone links).
    - Service bounded by accumulated true demand (never credits serving empty zones).
    """
    zone_to_idx = {zid: i for i, zid in enumerate(ground_truth.zone_ids)}
    depot_to_idx = {did: i for i, did in enumerate(ground_truth.depot_ids)}
    n_zones = len(ground_truth.zone_ids)
    n_epochs = len(ground_truth.epoch_times_min)

    # Group actions by epoch
    actions_by_epoch: dict[int, list[DispatchAction]] = defaultdict(list)
    for act in dispatch_log:
        actions_by_epoch[act.epoch].append(act)

    # Build per-zone FIFO queues of true incidents: [event_time_min, remaining_units]
    incidents_by_zone_epoch: dict[tuple[int, int], list[list[float]]] = defaultdict(list)
    for inc in sorted(ground_truth.true_incidents, key=lambda x: x.event_time_min):
        z_idx = zone_to_idx[inc.zone_id]
        incidents_by_zone_epoch[(z_idx, inc.epoch)].append(
            [float(inc.event_time_min), float(inc.demand_units)]
        )

    zone_queues: list[list[list[float]]] = [[] for _ in range(n_zones)]

    # Track unit locations, availability, and previous target for reassignment counting
    unit_loc: dict[str, str] = dict(ground_truth.unit_home_depots)
    unit_busy_until: dict[str, float] = {uid: 0.0 for uid in ground_truth.unit_home_depots}
    unit_prev_target: dict[str, str | None] = {uid: None for uid in ground_truth.unit_home_depots}

    served_per_zone = np.zeros(n_zones, dtype=float)
    response_times: list[float] = []
    reassignment_count = 0
    infeasible_count = 0
    conservation_violations = 0

    # Scheduled arrivals: epoch -> list of (dst_idx, arrival_time_min)
    pending_arrivals: dict[int, list[tuple[int, float]]] = defaultdict(list)

    for e in range(n_epochs):
        t_start = float(ground_truth.epoch_times_min[e])
        t_end = t_start + epoch_min

        # Add newly arriving true incidents for this epoch into zone FIFO queues
        for z_idx in range(n_zones):
            for item in incidents_by_zone_epoch.get((z_idx, e), []):
                zone_queues[z_idx].append([item[0], item[1]])

        seen_units_in_epoch: set[str] = set()
        for act in actions_by_epoch.get(e, []):
            if act.unit_id not in unit_loc or act.target_zone not in zone_to_idx:
                conservation_violations += 1
                continue
            if act.unit_id in seen_units_in_epoch:
                conservation_violations += 1
                continue
            seen_units_in_epoch.add(act.unit_id)

            # Skip if unit is still in transit from an earlier multi-epoch move
            if unit_busy_until[act.unit_id] > t_start + 1e-6:
                conservation_violations += 1
                continue

            cur_loc = unit_loc[act.unit_id]
            dst_idx = zone_to_idx[act.target_zone]
            if cur_loc in depot_to_idx:
                src_idx = depot_to_idx[cur_loc]
                tt_min = float(ground_truth.depot_to_zone_tt_min[e, src_idx, dst_idx])
            elif cur_loc in zone_to_idx:
                src_idx = zone_to_idx[cur_loc]
                tt_min = float(ground_truth.zone_to_zone_tt_min[e, src_idx, dst_idx])
            else:
                conservation_violations += 1
                continue

            if not np.isfinite(tt_min):
                infeasible_count += 1
                continue

            prev_tgt = unit_prev_target[act.unit_id]
            if prev_tgt is not None and prev_tgt != act.target_zone:
                reassignment_count += 1
            unit_prev_target[act.unit_id] = act.target_zone

            arrival_time = t_start + tt_min
            unit_loc[act.unit_id] = act.target_zone
            unit_busy_until[act.unit_id] = max(t_end, arrival_time)

            arrive_epoch = int(arrival_time // epoch_min)
            if arrive_epoch < n_epochs:
                pending_arrivals[arrive_epoch].append((dst_idx, arrival_time))

        # Execute service for all units arriving in this epoch (sorted by arrival time)
        for dst_idx, arrival_time in sorted(pending_arrivals.get(e, []), key=lambda x: x[1]):
            cap_left = float(unit_capacity_per_epoch)
            queue = zone_queues[dst_idx]
            idx_q = 0
            while idx_q < len(queue) and cap_left > 1e-9:
                inc_t, rem = queue[idx_q]
                if inc_t > t_end:
                    idx_q += 1
                    continue
                served_now = min(rem, cap_left)
                queue[idx_q][1] -= served_now
                cap_left -= served_now
                served_per_zone[dst_idx] += served_now
                service_time = max(arrival_time, inc_t)
                resp = service_time - inc_t
                for _ in range(max(1, int(round(served_now)))):
                    response_times.append(resp)
                if queue[idx_q][1] <= 1e-9:
                    queue.pop(idx_q)
                else:
                    idx_q += 1

    true_per_zone = ground_truth.true_demand_epoch.sum(axis=1)
    total_true = float(np.sum(true_per_zone))
    total_served = float(np.sum(served_per_zone))
    unmet = max(0.0, total_true - total_served)
    unmet_fraction = unmet / total_true if total_true > 0.0 else 0.0

    per_zone_true_dict: dict[str, float] = {}
    per_zone_served_dict: dict[str, float] = {}
    per_zone_frac_dict: dict[str, float] = {}
    positive_need_fracs: list[float] = []

    for i, zid in enumerate(ground_truth.zone_ids):
        t_val = float(true_per_zone[i])
        s_val = float(served_per_zone[i])
        per_zone_true_dict[zid] = t_val
        per_zone_served_dict[zid] = s_val
        if t_val > 0.0:
            frac = min(1.0, s_val / t_val)
            per_zone_frac_dict[zid] = frac
            positive_need_fracs.append(frac)
        else:
            per_zone_frac_dict[zid] = 1.0

    if positive_need_fracs:
        worst_frac = float(min(positive_need_fracs))
        gap = float(max(positive_need_fracs) - worst_frac)
        gini = _gini_coefficient(positive_need_fracs)
    else:
        worst_frac = 1.0
        gap = 0.0
        gini = 0.0

    mean_rt = float(np.mean(response_times)) if response_times else 0.0
    p90_rt = float(np.percentile(response_times, 90)) if response_times else 0.0

    return ScorerSummary(
        total_true_demand=total_true,
        total_served_demand=total_served,
        unmet_demand=unmet,
        unmet_fraction=unmet_fraction,
        max_min_served_gap=gap,
        worst_zone_served_fraction=worst_frac,
        gini_served_fraction=gini,
        mean_response_time_min=mean_rt,
        p90_response_time_min=p90_rt,
        reassignment_count=reassignment_count,
        infeasible_dispatch_count=infeasible_count,
        conservation_violations=conservation_violations,
        per_zone_true_demand=per_zone_true_dict,
        per_zone_served_demand=per_zone_served_dict,
        per_zone_served_fraction=per_zone_frac_dict,
        is_synthetic=True,
    )
