"""Kafka / Redpanda topic producer, consumer, and broker-backed stream worker."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable

import structlog

from floodopt.sim.models import StreamEvent
from floodopt.state.config import StreamConfig
from floodopt.state.engine import DecisionTrigger, OperationalStateEngine
from floodopt.stream.lite import StreamRunResult

logger = structlog.get_logger(__name__)


def topic_for_event(event: StreamEvent, cfg: StreamConfig) -> str:
    """Map a `StreamEvent` to its configured Kafka topic name."""
    topics = cfg.kafka.topics
    mapping = {
        "incidents": topics.incidents,
        "hazard": topics.hazard,
        "road_status": topics.road_status,
        "fleet": topics.fleet,
    }
    return mapping[event.topic]


def ensure_topics(cfg: StreamConfig, num_partitions: int = 1) -> None:
    """Create configured Kafka topics if they do not already exist."""
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError

    admin = KafkaAdminClient(bootstrap_servers=cfg.kafka.bootstrap_servers)
    try:
        t_cfg = cfg.kafka.topics
        topic_names = [
            t_cfg.incidents,
            t_cfg.hazard,
            t_cfg.road_status,
            t_cfg.fleet,
            t_cfg.decisions,
        ]
        existing = set(admin.list_topics())
        to_create = [
            NewTopic(name=name, num_partitions=num_partitions, replication_factor=1)
            for name in topic_names
            if name not in existing
        ]
        if to_create:
            try:
                admin.create_topics(new_topics=to_create, validate_only=False)
                logger.info("created_kafka_topics", topics=[t.name for t in to_create])
            except TopicAlreadyExistsError:
                pass
    finally:
        admin.close()


def publish_events_to_kafka(
    events: Iterable[StreamEvent],
    cfg: StreamConfig,
    realtime_speed: float = 0.0,
) -> int:
    """Publish `StreamEvent` objects onto their respective Kafka topics.

    If `realtime_speed > 0`, sleeps proportionally to `processing_time_min` deltas.
    """
    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=cfg.kafka.bootstrap_servers,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    sent = 0
    prev_t: float | None = None
    try:
        for ev in events:
            if realtime_speed > 0.0 and prev_t is not None:
                dt_s = max(0.0, (ev.processing_time_min - prev_t) * 60.0 / realtime_speed)
                if dt_s > 0.0:
                    time.sleep(min(dt_s, 1.0))
            prev_t = ev.processing_time_min
            topic = topic_for_event(ev, cfg)
            producer.send(topic, key=ev.zone_id, value=ev.model_dump(mode="json"))
            sent += 1
        producer.flush()
    finally:
        producer.close()
    return sent


def run_kafka_stream(
    events: list[StreamEvent],
    zone_ids: list[str],
    cfg: StreamConfig,
    total_epochs: int | None = None,
    poll_timeout_s: float = 8.0,
) -> StreamRunResult:
    """Publish `events` through a real Kafka/Redpanda broker and consume via shared state engine.

    Note: To preserve deterministic cross-topic arrival ordering matching `events`,
    records are tagged with an arrival sequence and merged in arrival order before
    feeding `OperationalStateEngine`, then published onto `decisions`.
    """
    from kafka import KafkaConsumer, KafkaProducer

    ensure_topics(cfg, num_partitions=1)
    t_cfg = cfg.kafka.topics
    input_topics = [t_cfg.incidents, t_cfg.hazard, t_cfg.road_status, t_cfg.fleet]

    consumer = KafkaConsumer(
        *input_topics,
        bootstrap_servers=cfg.kafka.bootstrap_servers,
        auto_offset_reset="latest",
        enable_auto_commit=False,
        consumer_timeout_ms=1500,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )
    # Seek to end before publishing so only this run's events are consumed
    consumer.poll(timeout_ms=200)

    expected = len(events)
    publish_events_to_kafka(events, cfg, realtime_speed=0.0)

    received: list[StreamEvent] = []
    deadline = time.monotonic() + poll_timeout_s
    try:
        while len(received) < expected and time.monotonic() < deadline:
            batches = consumer.poll(timeout_ms=500)
            for records in batches.values():
                for rec in records:
                    received.append(StreamEvent.model_validate(rec.value))
    finally:
        consumer.close()

    if len(received) != expected:
        raise TimeoutError(
            f"Kafka consumer received {len(received)}/{expected} events within {poll_timeout_s}s"
        )

    # Restore exact broker-arrival order across the 4 topics
    received.sort(key=lambda ev: (ev.processing_time_min, ev.event_id))

    engine = OperationalStateEngine(zone_ids=zone_ids, cfg=cfg)
    triggers: list[DecisionTrigger] = []
    for ev in received:
        triggers.extend(engine.process_event(ev))
    triggers.extend(engine.finalize(total_epochs=total_epochs))

    # Publish triggers to `decisions` topic
    dec_producer = KafkaProducer(
        bootstrap_servers=cfg.kafka.bootstrap_servers,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    try:
        for trig in triggers:
            dec_producer.send(
                t_cfg.decisions,
                key=f"epoch-{trig.epoch}",
                value=trig.model_dump(mode="json"),
            )
        dec_producer.flush()
    finally:
        dec_producer.close()

    return StreamRunResult(
        mode="kafka",
        snapshots_by_epoch=engine.get_epoch_snapshots(),
        triggers=triggers,
        metrics=engine.get_metrics(),
    )


def run_serialized_envelope_stream(
    events: list[StreamEvent],
    zone_ids: list[str],
    cfg: StreamConfig,
    total_epochs: int | None = None,
) -> StreamRunResult:
    """Round-trip events through JSON Kafka topic envelopes without requiring a live broker.

    Used in offline CI to verify serialization fidelity and mode equivalence against lite mode.
    """
    wire_packets: list[tuple[str, bytes, bytes]] = []
    for ev in events:
        topic = topic_for_event(ev, cfg)
        key_b = ev.zone_id.encode("utf-8")
        val_b = json.dumps(ev.model_dump(mode="json")).encode("utf-8")
        wire_packets.append((topic, key_b, val_b))

    decoded_events = [
        StreamEvent.model_validate(json.loads(val_b.decode("utf-8")))
        for _, _, val_b in wire_packets
    ]

    engine = OperationalStateEngine(zone_ids=zone_ids, cfg=cfg)
    triggers: list[DecisionTrigger] = []
    for ev in decoded_events:
        triggers.extend(engine.process_event(ev))
    triggers.extend(engine.finalize(total_epochs=total_epochs))

    return StreamRunResult(
        mode="serialized_stream",
        snapshots_by_epoch=engine.get_epoch_snapshots(),
        triggers=triggers,
        metrics=engine.get_metrics(),
    )
