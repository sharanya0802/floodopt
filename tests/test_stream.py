"""Unit and mode-equivalence tests for `floodopt.state` and `floodopt.stream`."""

from __future__ import annotations

from pathlib import Path

import pytest

from floodopt.sim.config import load_sim_config
from floodopt.sim.models import StreamEvent
from floodopt.sim.runner import run_simulation
from floodopt.state.config import load_stream_config
from floodopt.state.engine import OperationalStateEngine
from floodopt.stream.kafka_io import run_serialized_envelope_stream
from floodopt.stream.lite import load_events_jsonl, run_lite_stream


def _inc(
    eid: str,
    zone_id: str,
    ev_t: float,
    proc_t: float,
    units: float = 2.0,
    hint: str = "h1",
    text: str = "trapped household alert",
    lat: float = 13.08,
    lon: float = 80.25,
) -> StreamEvent:
    return StreamEvent(
        event_id=eid,
        topic="incidents",
        event_time_min=ev_t,
        processing_time_min=proc_t,
        zone_id=zone_id,
        payload={
            "report_text": text,
            "category": "trapped_household",
            "reported_units": units,
            "reported_urgency": 2,
            "lat": lat,
            "lon": lon,
            "cluster_hint": hint,
            "source_channel": "helpline",
        },
        is_synthetic=True,
    )


def test_late_and_out_of_order_events() -> None:
    cfg = load_stream_config(Path("configs/stream/default.yaml"))
    # watermark = max_event_time - 10; allowed_lateness = 15 -> cutoff = max_event_time - 25
    engine = OperationalStateEngine(zone_ids=["Z01", "Z02"], cfg=cfg)

    # Advance event time to 40.0 -> watermark = 30.0, cutoff = 15.0
    engine.process_event(_inc("E1", "Z01", ev_t=40.0, proc_t=41.0, hint="c1"))
    assert engine.watermark_min == pytest.approx(30.0)

    # Late event at ev_t=20.0 (within [15.0, 30.0)) -> accepted into epoch 1
    engine.process_event(_inc("E2", "Z01", ev_t=20.0, proc_t=42.0, units=3.0, hint="c2"))
    # Very late event at ev_t=5.0 (< 15.0 cutoff) -> dropped
    engine.process_event(_inc("E3", "Z01", ev_t=5.0, proc_t=43.0, units=5.0, hint="c3"))
    engine.finalize(total_epochs=3)

    metrics = engine.get_metrics()
    assert metrics.late_accepted == 1
    assert metrics.late_dropped == 1
    snap_ep1 = engine.snapshot_for_epoch(1)
    snap_ep0 = engine.snapshot_for_epoch(0)
    assert snap_ep1.zones["Z01"].dedup_reported_units == pytest.approx(3.0)
    assert snap_ep0.zones["Z01"].dedup_reported_units == pytest.approx(0.0)


def test_dedup_and_triggers() -> None:
    cfg = load_stream_config(Path("configs/stream/default.yaml"))
    cfg.triggers.demand_shift_threshold = 4.0
    engine = OperationalStateEngine(zone_ids=["Z01"], cfg=cfg)

    # Two duplicate reports for same cluster + one distinct incident
    t1 = engine.process_event(_inc("E1", "Z01", 5.0, 6.0, units=3.0, hint="dup-1"))
    t2 = engine.process_event(_inc("E2", "Z01", 6.0, 7.0, units=3.0, hint="dup-1"))
    t3 = engine.process_event(
        _inc(
            "E3",
            "Z01",
            9.0,
            10.0,
            units=4.5,
            hint="distinct-2",
            lat=13.12,
            lon=80.29,
            text="medical rescue flood",
        )
    )
    # Road closure triggers immediately
    t4 = engine.process_event(
        StreamEvent(
            event_id="R1",
            topic="road_status",
            event_time_min=11.0,
            processing_time_min=11.5,
            zone_id="Z01",
            payload={"corridor_closed": True, "epoch": 0},
        )
    )
    engine.finalize(total_epochs=1)

    metrics = engine.get_metrics()
    assert metrics.duplicates_collapsed == 1
    snap = engine.snapshot_for_epoch(0)
    assert snap.zones["Z01"].raw_incident_count == 3
    assert snap.zones["Z01"].dedup_incident_count == 2
    assert snap.zones["Z01"].dedup_reported_units == pytest.approx(7.5)
    assert snap.zones["Z01"].corridor_closed is True
    reasons = [tr.reason for tr in (t1 + t2 + t3 + t4)]
    assert "demand_shift" in reasons
    assert "road_status_change" in reasons


@pytest.mark.skipif(
    not Path("data/processed/zones.parquet").exists(),
    reason="Processed Chennai geo artifacts required",
)
def test_lite_vs_serialized_stream_equivalence(tmp_path: Path) -> None:
    sim_cfg = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    sim_res = run_simulation(sim_cfg, seed=42)

    # Round-trip JSONL replay file for lite mode
    jsonl_path = tmp_path / "events.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ev in sim_res.stream_events:
            fh.write(ev.model_dump_json() + "\n")
    loaded_events = load_events_jsonl(jsonl_path)

    n_epochs = len(sim_res.ground_truth.epoch_times_min)
    lite_res = run_lite_stream(
        loaded_events, zone_ids=sim_res.ground_truth.zone_ids, cfg=stream_cfg, total_epochs=n_epochs
    )
    ser_res = run_serialized_envelope_stream(
        sim_res.stream_events,
        zone_ids=sim_res.ground_truth.zone_ids,
        cfg=stream_cfg,
        total_epochs=n_epochs,
    )

    assert len(lite_res.snapshots_by_epoch) == n_epochs
    assert lite_res.snapshots_by_epoch.keys() == ser_res.snapshots_by_epoch.keys()
    assert lite_res.metrics.events_processed == ser_res.metrics.events_processed
    assert lite_res.metrics.duplicates_collapsed == ser_res.metrics.duplicates_collapsed
    assert lite_res.metrics.late_accepted == ser_res.metrics.late_accepted
    assert lite_res.metrics.late_dropped == ser_res.metrics.late_dropped
    assert lite_res.metrics.triggers_fired == ser_res.metrics.triggers_fired
    assert lite_res.metrics.throughput_eps > 0.0

    for ep in range(n_epochs):
        s_lite = lite_res.snapshots_by_epoch[ep]
        s_ser = ser_res.snapshots_by_epoch[ep]
        for zid in sim_res.ground_truth.zone_ids:
            assert s_lite.zones[zid].model_dump() == s_ser.zones[zid].model_dump()
