"""Event-time keyed operational state engine shared by lite and streaming modes."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from floodopt.sim.models import StreamEvent
from floodopt.state.config import StreamConfig
from floodopt.state.dedup import IncidentDeduplicator


class ZoneOperationalState(BaseModel):
    """Per-zone state snapshot for a specific decision epoch."""

    zone_id: str
    epoch: int
    raw_incident_count: int = 0
    raw_reported_units: float = 0.0
    dedup_incident_count: int = 0
    dedup_reported_units: float = 0.0
    social_media_reports: int = 0
    mean_reported_urgency: float = 1.0
    rainfall_mm_hr: float = 0.0
    flood_depth_proxy_m: float = 0.0
    corridor_closed: bool = False


class OperationalSnapshot(BaseModel):
    """Complete operational view across all zones at a decision trigger."""

    trigger_id: int
    epoch: int
    watermark_min: float
    reason: str
    zones: dict[str, ZoneOperationalState]
    fleet_available: dict[str, str] = Field(default_factory=dict)
    is_synthetic: bool = True


class DecisionTrigger(BaseModel):
    """Decision trigger emitted onto the `decisions` topic or lite-mode callback."""

    trigger_id: int
    epoch: int
    watermark_min: float
    reason: str
    changed_zones: list[str]
    snapshot: OperationalSnapshot
    is_synthetic: bool = True


class StreamMetrics(BaseModel):
    """End-to-end streaming performance and data-quality counters."""

    events_received: int = 0
    events_processed: int = 0
    late_accepted: int = 0
    late_dropped: int = 0
    duplicates_collapsed: int = 0
    triggers_fired: int = 0
    p50_process_latency_ms: float = 0.0
    p95_process_latency_ms: float = 0.0
    throughput_eps: float = 0.0


@dataclass
class _ZoneEpochAccum:
    """Mutable keyed accumulator per (zone_id, epoch)."""

    raw_incident_count: int = 0
    raw_reported_units: float = 0.0
    dedup_incident_count: int = 0
    dedup_reported_units: float = 0.0
    social_media_reports: int = 0
    urgency_sum: float = 0.0


@dataclass
class _ZoneTelemetry:
    """Latest environmental and road state per zone."""

    rainfall_mm_hr: float = 0.0
    flood_depth_proxy_m: float = 0.0
    corridor_closed: bool = False


class OperationalStateEngine:
    """Deterministic event-time state engine with watermarks, allowed lateness, and triggers."""

    def __init__(self, zone_ids: list[str], cfg: StreamConfig) -> None:
        self._zone_ids = list(zone_ids)
        self._cfg = cfg
        self._dedup = IncidentDeduplicator(
            cfg.dedup, retention_min=cfg.allowed_lateness_min + cfg.dedup.window_min * 2.0
        )

        self._max_event_time_min = 0.0
        self._watermark_min = 0.0
        self._last_emitted_epoch = -1
        self._trigger_counter = 0

        self._accum: dict[tuple[str, int], _ZoneEpochAccum] = defaultdict(_ZoneEpochAccum)
        self._telemetry: dict[str, _ZoneTelemetry] = {z: _ZoneTelemetry() for z in self._zone_ids}
        self._telemetry_by_epoch: dict[tuple[str, int], _ZoneTelemetry] = {}
        self._fleet_available: dict[str, str] = {}

        # Track last triggered dedup demand per zone to detect mid-epoch surges
        self._last_triggered_units: dict[str, float] = {z: 0.0 for z in self._zone_ids}

        self._events_received = 0
        self._events_processed = 0
        self._late_accepted = 0
        self._late_dropped = 0
        self._duplicates_collapsed = 0
        self._latencies_ms: list[float] = []
        self._start_ns: int | None = None
        self._end_ns: int | None = None
        self._snapshots_by_epoch: dict[int, OperationalSnapshot] = {}

    @property
    def watermark_min(self) -> float:
        """Current event-time watermark in minutes."""
        return self._watermark_min

    def process_event(self, event: StreamEvent) -> list[DecisionTrigger]:
        """Ingest one `StreamEvent` (in arrival order) and return any fired triggers."""
        t0 = time.perf_counter_ns()
        if self._start_ns is None:
            self._start_ns = t0

        self._events_received += 1
        triggers: list[DecisionTrigger] = []

        # Advance event-time watermark monotonically
        if event.event_time_min > self._max_event_time_min:
            self._max_event_time_min = event.event_time_min
            self._watermark_min = max(
                0.0, self._max_event_time_min - self._cfg.max_out_of_orderness_min
            )

        # Allowed-lateness gate
        lateness_cutoff = self._watermark_min - self._cfg.allowed_lateness_min
        if event.event_time_min < lateness_cutoff:
            self._late_dropped += 1
            self._record_latency(t0)
            return triggers

        if event.event_time_min < self._watermark_min:
            self._late_accepted += 1

        self._events_processed += 1
        epoch = max(0, int(event.event_time_min // self._cfg.epoch_min))
        changed_zones: set[str] = set()
        immediate_reason: str | None = None

        if event.topic == "incidents" and event.zone_id in self._telemetry:
            acc = self._accum[(event.zone_id, epoch)]
            p = event.payload
            rep_units = float(p.get("reported_units", 1.0))
            rep_urg = float(p.get("reported_urgency", 1.0))
            acc.raw_incident_count += 1
            acc.raw_reported_units += rep_units
            acc.urgency_sum += rep_urg
            if str(p.get("source_channel", "")) == "social_media":
                acc.social_media_reports += 1

            is_dup, _, delta_units = self._dedup.process(
                zone_id=event.zone_id,
                epoch=epoch,
                event_time_min=event.event_time_min,
                lat=float(p.get("lat", 0.0)),
                lon=float(p.get("lon", 0.0)),
                reported_units=rep_units,
                category=str(p.get("category", "")),
                cluster_hint=str(p.get("cluster_hint", "")),
                report_text=str(p.get("report_text", "")),
                watermark_min=self._watermark_min,
            )
            if is_dup:
                self._duplicates_collapsed += 1
            else:
                acc.dedup_incident_count += 1
                acc.dedup_reported_units += delta_units

            changed_zones.add(event.zone_id)
            delta_since_trigger = (
                acc.dedup_reported_units - self._last_triggered_units[event.zone_id]
            )
            if delta_since_trigger >= self._cfg.triggers.demand_shift_threshold:
                immediate_reason = "demand_shift"

        elif event.topic == "hazard" and event.zone_id in self._telemetry:
            p = event.payload
            tel = self._telemetry[event.zone_id]
            tel.rainfall_mm_hr = float(p.get("rainfall_mm_hr", tel.rainfall_mm_hr))
            tel.flood_depth_proxy_m = float(p.get("flood_depth_proxy_m", tel.flood_depth_proxy_m))
            self._telemetry_by_epoch[(event.zone_id, epoch)] = _ZoneTelemetry(
                rainfall_mm_hr=tel.rainfall_mm_hr,
                flood_depth_proxy_m=tel.flood_depth_proxy_m,
                corridor_closed=tel.corridor_closed,
            )

        elif event.topic == "road_status" and event.zone_id in self._telemetry:
            p = event.payload
            closed_new = bool(p.get("corridor_closed", False))
            tel = self._telemetry[event.zone_id]
            prev_closed = tel.corridor_closed
            tel.corridor_closed = closed_new
            self._telemetry_by_epoch[(event.zone_id, epoch)] = _ZoneTelemetry(
                rainfall_mm_hr=tel.rainfall_mm_hr,
                flood_depth_proxy_m=tel.flood_depth_proxy_m,
                corridor_closed=closed_new,
            )
            if closed_new != prev_closed and self._cfg.triggers.emit_on_road_change:
                changed_zones.add(event.zone_id)
                immediate_reason = "road_status_change"

        elif event.topic == "fleet":
            p = event.payload
            uid = str(p.get("unit_id", ""))
            if uid and str(p.get("status", "")) == "available":
                self._fleet_available[uid] = str(p.get("location_id", event.zone_id))
                if event.event_time_min > 0.0:
                    immediate_reason = "unit_free"

        # Epoch boundary trigger when watermark advances past an epoch end
        if self._cfg.triggers.emit_on_epoch_boundary:
            completed_epoch = int(self._watermark_min // self._cfg.epoch_min) - 1
            while self._last_emitted_epoch < completed_epoch:
                next_ep = self._last_emitted_epoch + 1
                self._last_emitted_epoch = next_ep
                triggers.append(self._emit_trigger(next_ep, "epoch_boundary", self._zone_ids))

        if immediate_reason is not None:
            triggers.append(self._emit_trigger(epoch, immediate_reason, sorted(changed_zones)))

        self._record_latency(t0)
        return triggers

    def finalize(self, total_epochs: int | None = None) -> list[DecisionTrigger]:
        """Flush remaining open epochs up to `max_event_time` or `total_epochs`."""
        final_triggers: list[DecisionTrigger] = []
        max_ep = (
            total_epochs - 1
            if total_epochs is not None
            else max(
                [self._last_emitted_epoch]
                + [ep for _, ep in self._accum]
                + [ep for _, ep in self._telemetry_by_epoch]
            )
        )
        while self._last_emitted_epoch < max_ep:
            next_ep = self._last_emitted_epoch + 1
            self._last_emitted_epoch = next_ep
            final_triggers.append(self._emit_trigger(next_ep, "epoch_finalize", self._zone_ids))
        return final_triggers

    def snapshot_for_epoch(self, epoch: int) -> OperationalSnapshot:
        """Build an `OperationalSnapshot` reflecting all state observed up through `epoch`."""
        zones_dict: dict[str, ZoneOperationalState] = {}
        for zid in self._zone_ids:
            acc = self._accum.get((zid, epoch), _ZoneEpochAccum())
            tel = self._telemetry_by_epoch.get((zid, epoch), self._telemetry[zid])
            mean_urg = (
                acc.urgency_sum / acc.raw_incident_count if acc.raw_incident_count > 0 else 1.0
            )
            zones_dict[zid] = ZoneOperationalState(
                zone_id=zid,
                epoch=epoch,
                raw_incident_count=acc.raw_incident_count,
                raw_reported_units=round(acc.raw_reported_units, 3),
                dedup_incident_count=acc.dedup_incident_count,
                dedup_reported_units=round(acc.dedup_reported_units, 3),
                social_media_reports=acc.social_media_reports,
                mean_reported_urgency=round(mean_urg, 4),
                rainfall_mm_hr=round(tel.rainfall_mm_hr, 3),
                flood_depth_proxy_m=round(tel.flood_depth_proxy_m, 4),
                corridor_closed=tel.corridor_closed,
            )
        return OperationalSnapshot(
            trigger_id=self._trigger_counter,
            epoch=epoch,
            watermark_min=round(self._watermark_min, 3),
            reason="snapshot",
            zones=zones_dict,
            fleet_available=dict(sorted(self._fleet_available.items())),
            is_synthetic=True,
        )

    def get_epoch_snapshots(self) -> dict[int, OperationalSnapshot]:
        """Return canonical finalized snapshots keyed by epoch index."""
        return dict(self._snapshots_by_epoch)

    def get_metrics(self) -> StreamMetrics:
        """Return end-to-end processing latency and throughput metrics."""
        if self._latencies_ms:
            arr = np.asarray(self._latencies_ms, dtype=float)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
        else:
            p50 = 0.0
            p95 = 0.0

        elapsed_s = (
            max((self._end_ns - self._start_ns) / 1e9, 1e-6)
            if self._start_ns is not None and self._end_ns is not None
            else 1e-6
        )
        return StreamMetrics(
            events_received=self._events_received,
            events_processed=self._events_processed,
            late_accepted=self._late_accepted,
            late_dropped=self._late_dropped,
            duplicates_collapsed=self._duplicates_collapsed,
            triggers_fired=self._trigger_counter,
            p50_process_latency_ms=round(p50, 4),
            p95_process_latency_ms=round(p95, 4),
            throughput_eps=round(self._events_received / elapsed_s, 1),
        )

    def _emit_trigger(self, epoch: int, reason: str, changed_zones: list[str]) -> DecisionTrigger:
        self._trigger_counter += 1
        snap = self.snapshot_for_epoch(epoch)
        snap.reason = reason
        if reason in ("epoch_boundary", "epoch_finalize"):
            self._snapshots_by_epoch[epoch] = snap
            for zid in self._zone_ids:
                self._last_triggered_units[zid] = 0.0
        else:
            for zid in changed_zones:
                if zid in snap.zones:
                    self._last_triggered_units[zid] = snap.zones[zid].dedup_reported_units

        return DecisionTrigger(
            trigger_id=self._trigger_counter,
            epoch=epoch,
            watermark_min=round(self._watermark_min, 3),
            reason=reason,
            changed_zones=changed_zones,
            snapshot=snap,
            is_synthetic=True,
        )

    def _record_latency(self, start_ns: int) -> None:
        now_ns = time.perf_counter_ns()
        self._end_ns = now_ns
        self._latencies_ms.append((now_ns - start_ns) / 1e6)
