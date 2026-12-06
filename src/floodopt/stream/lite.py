"""In-process lite-mode stream execution engine sharing `floodopt.state`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from floodopt.sim.models import StreamEvent
from floodopt.state.config import StreamConfig
from floodopt.state.engine import (
    DecisionTrigger,
    OperationalSnapshot,
    OperationalStateEngine,
    StreamMetrics,
)


@dataclass
class StreamRunResult:
    """Outputs and metrics from executing a stream run (lite or broker-backed)."""

    mode: str
    snapshots_by_epoch: dict[int, OperationalSnapshot]
    triggers: list[DecisionTrigger]
    metrics: StreamMetrics


def load_events_jsonl(path: Path) -> list[StreamEvent]:
    """Load `StreamEvent` records from a JSONL replay file."""
    events: list[StreamEvent] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(StreamEvent.model_validate_json(line))
    return events


def run_lite_stream(
    events: list[StreamEvent],
    zone_ids: list[str],
    cfg: StreamConfig,
    total_epochs: int | None = None,
) -> StreamRunResult:
    """Execute the shared operational state engine in-process without Kafka/Flink."""
    engine = OperationalStateEngine(zone_ids=zone_ids, cfg=cfg)
    all_triggers: list[DecisionTrigger] = []
    for ev in events:
        all_triggers.extend(engine.process_event(ev))
    all_triggers.extend(engine.finalize(total_epochs=total_epochs))
    return StreamRunResult(
        mode="lite",
        snapshots_by_epoch=engine.get_epoch_snapshots(),
        triggers=all_triggers,
        metrics=engine.get_metrics(),
    )
