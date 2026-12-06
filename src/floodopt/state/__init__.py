"""Shared operational state, event-time watermarks, deduplication, and decision triggers."""

from floodopt.state.config import StreamConfig, load_stream_config
from floodopt.state.dedup import IncidentDeduplicator
from floodopt.state.engine import (
    DecisionTrigger,
    OperationalSnapshot,
    OperationalStateEngine,
    StreamMetrics,
    ZoneOperationalState,
)

__all__ = [
    "DecisionTrigger",
    "IncidentDeduplicator",
    "OperationalSnapshot",
    "OperationalStateEngine",
    "StreamConfig",
    "StreamMetrics",
    "ZoneOperationalState",
    "load_stream_config",
]
