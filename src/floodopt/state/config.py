"""Configuration schemas for Phase 3 stream processing and operational state."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DedupConfig(BaseModel):
    """Parameters for sliding-window incident deduplication."""

    window_min: float = Field(gt=0.0, default=12.0)
    spatial_radius_m: float = Field(gt=0.0, default=950.0)
    min_text_similarity: float = Field(ge=0.0, le=1.0, default=0.45)


class TriggerConfig(BaseModel):
    """Thresholds controlling when operational state emits a decision trigger."""

    demand_shift_threshold: float = Field(gt=0.0, default=4.0)
    surge_rate_multiplier: float = Field(gt=1.0, default=1.8)
    emit_on_epoch_boundary: bool = True
    emit_on_road_change: bool = True


class KafkaTopicsConfig(BaseModel):
    """Kafka topic names."""

    incidents: str = "incidents"
    hazard: str = "hazard"
    road_status: str = "road_status"
    fleet: str = "fleet"
    decisions: str = "decisions"


class KafkaConfig(BaseModel):
    """Kafka / Redpanda connection settings."""

    bootstrap_servers: str = "localhost:19092"
    group_id: str = "floodopt-state-engine"
    topics: KafkaTopicsConfig = Field(default_factory=KafkaTopicsConfig)


class StreamConfig(BaseModel):
    """Top-level stream processing configuration shared by lite and streaming modes."""

    epoch_min: float = Field(gt=0.0, default=15.0)
    max_out_of_orderness_min: float = Field(ge=0.0, default=10.0)
    allowed_lateness_min: float = Field(ge=0.0, default=15.0)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    triggers: TriggerConfig = Field(default_factory=TriggerConfig)
    kafka: KafkaConfig = Field(default_factory=KafkaConfig)


def load_stream_config(path: Path = Path("configs/stream/default.yaml")) -> StreamConfig:
    """Load and validate stream configuration from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return StreamConfig.model_validate(raw)
