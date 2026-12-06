"""Unit and property-based tests for `floodopt.sim`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from floodopt.sim.config import load_sim_config
from floodopt.sim.models import DispatchAction
from floodopt.sim.observation_process import compute_zone_reporting_prob
from floodopt.sim.runner import export_simulation_artifacts, run_simulation
from floodopt.sim.scorer import score_dispatch_log
from floodopt.sim.validation import validate_stylized_facts


def _has_processed_geo() -> bool:
    return Path("data/processed/zones.parquet").exists()


pytestmark = pytest.mark.skipif(
    not _has_processed_geo(),
    reason="Processed Chennai geo artifacts required (run make geo first)",
)


def test_simulation_determinism() -> None:
    cfg = load_sim_config(Path("configs/sim/default.yaml"))
    res_a = run_simulation(cfg, seed=101)
    res_b = run_simulation(cfg, seed=101)
    res_c = run_simulation(cfg, seed=202)

    assert res_a.config_hash == res_b.config_hash
    assert res_a.config_hash != res_c.config_hash
    assert np.array_equal(
        res_a.ground_truth.true_demand_epoch, res_b.ground_truth.true_demand_epoch
    )
    assert np.array_equal(
        res_a.ground_truth.zone_closed_epoch, res_b.ground_truth.zone_closed_epoch
    )
    assert [e.model_dump() for e in res_a.stream_events] == [
        e.model_dump() for e in res_b.stream_events
    ]
    assert not np.array_equal(
        res_a.ground_truth.true_demand_epoch, res_c.ground_truth.true_demand_epoch
    )


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    report_loss=st.floats(min_value=0.0, max_value=0.8),
    spatial_skew=st.floats(min_value=0.0, max_value=1.5),
    surge_mag=st.floats(min_value=1.0, max_value=3.0),
    fleet_size=st.integers(min_value=4, max_value=24),
)
def test_simulator_and_scorer_properties(
    seed: int,
    report_loss: float,
    spatial_skew: float,
    surge_mag: float,
    fleet_size: int,
) -> None:
    cfg = load_sim_config(Path("configs/sim/default.yaml"))
    cfg.knobs.report_loss_rate = report_loss
    cfg.knobs.loss_spatial_skew = spatial_skew
    cfg.knobs.surge_magnitude = surge_mag
    cfg.knobs.fleet_size = fleet_size

    res = run_simulation(cfg, seed=seed)
    gt = res.ground_truth

    # Non-negativity & synthetic flags
    assert np.all(gt.rainfall_mm_hr >= 0.0)
    assert np.all(gt.flood_depth_m >= 0.0)
    assert np.all(gt.true_demand_epoch >= 0.0)
    assert gt.is_synthetic is True

    # Event timestamps and zero ground-truth leakage
    for ev in res.stream_events:
        assert ev.is_synthetic is True
        assert ev.processing_time_min >= ev.event_time_min
        assert "is_false_positive" not in ev.payload
        assert "true_demand" not in ev.payload

    # Dispatch each free unit to a feasible open zone in epoch 0 and score
    actions: list[DispatchAction] = []
    open_zones = [zid for z_i, zid in enumerate(gt.zone_ids) if not gt.zone_closed_epoch[z_i, 0]]
    if open_zones:
        for u_idx, uid in enumerate(sorted(gt.unit_home_depots.keys())):
            actions.append(
                DispatchAction(
                    epoch=0,
                    unit_id=uid,
                    origin_id=gt.unit_home_depots[uid],
                    target_zone=open_zones[u_idx % len(open_zones)],
                )
            )
    summary = score_dispatch_log(
        gt,
        actions,
        unit_capacity_per_epoch=cfg.knobs.unit_capacity_per_epoch,
        epoch_min=cfg.epoch_min,
    )
    assert 0.0 <= summary.total_served_demand <= summary.total_true_demand + 1e-9
    assert np.isclose(summary.unmet_demand, summary.total_true_demand - summary.total_served_demand)
    assert 0.0 <= summary.worst_zone_served_fraction <= 1.0
    assert 0.0 <= summary.gini_served_fraction <= 1.0
    assert summary.infeasible_dispatch_count == 0
    assert summary.conservation_violations == 0


def test_scorer_enforces_road_closures_and_unit_conservation() -> None:
    cfg = load_sim_config(Path("configs/sim/default.yaml"))
    res = run_simulation(cfg, seed=42)
    gt = res.ground_truth

    # Pick an epoch and zone that is actually closed
    closed_pairs = np.argwhere(gt.zone_closed_epoch)
    assert len(closed_pairs) > 0, "Expected at least one closed zone-epoch in baseline scenario"
    z_idx, e_idx = int(closed_pairs[0, 0]), int(closed_pairs[0, 1])
    closed_zid = gt.zone_ids[z_idx]
    units = sorted(gt.unit_home_depots.keys())

    # 1. Dispatching to closed zone -> infeasible, zero served
    closed_action = [
        DispatchAction(
            epoch=e_idx,
            unit_id=units[0],
            origin_id=gt.unit_home_depots[units[0]],
            target_zone=closed_zid,
        )
    ]
    s_closed = score_dispatch_log(
        gt, closed_action, cfg.knobs.unit_capacity_per_epoch, cfg.epoch_min
    )
    assert s_closed.infeasible_dispatch_count == 1
    assert s_closed.total_served_demand == 0.0

    # 2. Double-assigning same unit in epoch 0 -> conservation violation
    open_zones = [zid for zi, zid in enumerate(gt.zone_ids) if not gt.zone_closed_epoch[zi, 0]]
    dup_actions = [
        DispatchAction(
            epoch=0,
            unit_id=units[0],
            origin_id=gt.unit_home_depots[units[0]],
            target_zone=open_zones[0],
        ),
        DispatchAction(
            epoch=0,
            unit_id=units[0],
            origin_id=gt.unit_home_depots[units[0]],
            target_zone=open_zones[-1],
        ),
    ]
    s_dup = score_dispatch_log(gt, dup_actions, cfg.knobs.unit_capacity_per_epoch, cfg.epoch_min)
    assert s_dup.conservation_violations == 1


def test_reporting_skew_and_artifacts(tmp_path: Path) -> None:
    p_high = compute_zone_reporting_prob(0.9, 0.9, report_loss_rate=0.25, loss_spatial_skew=1.0)
    p_low = compute_zone_reporting_prob(0.35, 0.9, report_loss_rate=0.25, loss_spatial_skew=1.0)
    assert p_high > p_low

    cfg = load_sim_config(Path("configs/sim/default.yaml"))
    res = run_simulation(cfg, seed=7)
    stream_path, gt_path = export_simulation_artifacts(res, tmp_path)
    assert stream_path.exists()
    assert gt_path.exists()
    assert stream_path.read_text(encoding="utf-8").count("\n") == len(res.stream_events)

    # Stylized-fact validation over 5 seeds
    stats = validate_stylized_facts(cfg, seeds=[42, 43, 44, 45, 46], out_dir=tmp_path / "figs")
    assert stats["corr_depth_demand"] > 0.5
    assert stats["corr_conn_report_skew_125"] > stats["corr_conn_report_skew_0"]
    assert stats["out_of_order_frac"] > 0.0
    assert (tmp_path / "figs" / "phase2_simulator_validation.png").exists()
