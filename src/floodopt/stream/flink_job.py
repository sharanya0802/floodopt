"""PyFlink streaming job entrypoint and standalone Docker stream worker."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import structlog

from floodopt.sim.config import load_sim_config
from floodopt.sim.models import StreamEvent
from floodopt.sim.runner import run_simulation
from floodopt.state.config import StreamConfig, load_stream_config
from floodopt.state.engine import OperationalStateEngine
from floodopt.stream.kafka_io import ensure_topics, publish_events_to_kafka

logger = structlog.get_logger(__name__)


def run_pyflink_pipeline(stream_cfg: StreamConfig, zone_ids: list[str]) -> None:
    """Execute the PyFlink DataStream job if `pyflink` is installed in the runtime."""
    from pyflink.common import Types, WatermarkStrategy
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.datastream import StreamExecutionEnvironment
    from pyflink.datastream.connectors.kafka import (
        KafkaOffsetsInitializer,
        KafkaRecordSerializationSchema,
        KafkaSink,
        KafkaSource,
    )

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    t_cfg = stream_cfg.kafka.topics
    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(stream_cfg.kafka.bootstrap_servers)
        .set_topics(t_cfg.incidents, t_cfg.hazard, t_cfg.road_status, t_cfg.fleet)
        .set_group_id(stream_cfg.kafka.group_id)
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )
    sink = (
        KafkaSink.builder()
        .set_bootstrap_servers(stream_cfg.kafka.bootstrap_servers)
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(t_cfg.decisions)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .build()
    )

    engine = OperationalStateEngine(zone_ids=zone_ids, cfg=stream_cfg)

    def _process_raw(raw_json: str) -> list[str]:
        ev = StreamEvent.model_validate(json.loads(raw_json))
        triggers = engine.process_event(ev)
        return [t.model_dump_json() for t in triggers]

    ds = env.from_source(source, WatermarkStrategy.no_watermarks(), "floodopt-kafka-source")
    ds.flat_map(_process_raw, output_type=Types.STRING()).sink_to(sink)
    env.execute("FloodOpt PyFlink Operational State Job")


def run_worker_service(
    stream_cfg: StreamConfig,
    sim_cfg_path: Path,
    seed: int = 42,
    bootstrap_override: str | None = None,
) -> None:
    """Run an end-to-end streaming worker in Docker Compose (or fallback when PyFlink absent)."""
    if bootstrap_override:
        stream_cfg.kafka.bootstrap_servers = bootstrap_override

    sim_cfg = load_sim_config(sim_cfg_path)
    zones_df = pd.read_parquet(sim_cfg.geo_processed_dir / "zones.parquet")
    zone_ids = sorted(str(z) for z in zones_df["zone_id"].tolist())

    # Wait briefly for broker readiness inside Docker Compose
    for attempt in range(20):
        try:
            ensure_topics(stream_cfg, num_partitions=1)
            break
        except Exception as exc:
            logger.info("waiting_for_kafka", attempt=attempt + 1, error=str(exc))
            time.sleep(2.0)

    try:
        import pyflink  # noqa: F401

        logger.info("starting_pyflink_job", bootstrap=stream_cfg.kafka.bootstrap_servers)
        run_pyflink_pipeline(stream_cfg, zone_ids)
    except ImportError:
        logger.info("pyflink_unavailable_running_python_kafka_worker")
        from floodopt.stream.kafka_io import run_kafka_stream

        sim_res = run_simulation(sim_cfg, seed=seed)
        res = run_kafka_stream(
            sim_res.stream_events,
            zone_ids=zone_ids,
            cfg=stream_cfg,
            total_epochs=len(sim_res.ground_truth.epoch_times_min),
        )
        logger.info(
            "kafka_demo_replay_complete",
            triggers=len(res.triggers),
            metrics=res.metrics.model_dump(),
        )


def main() -> None:
    """CLI entrypoint for streaming replay / worker."""
    parser = argparse.ArgumentParser(description="FloodOpt streaming worker / demo replayer.")
    parser.add_argument("--stream-config", type=Path, default=Path("configs/stream/default.yaml"))
    parser.add_argument("--sim-config", type=Path, default=Path("configs/sim/default.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=str, default=None)
    parser.add_argument("--produce-only", action="store_true")
    args = parser.parse_args()

    s_cfg = load_stream_config(args.stream_config)
    if args.bootstrap:
        s_cfg.kafka.bootstrap_servers = args.bootstrap

    if args.produce_only:
        sim_cfg = load_sim_config(args.sim_config)
        res = run_simulation(sim_cfg, seed=args.seed)
        ensure_topics(s_cfg)
        sent = publish_events_to_kafka(res.stream_events, s_cfg, realtime_speed=30.0)
        logger.info("produced_demo_events", count=sent)
    else:
        run_worker_service(
            s_cfg, args.sim_config, seed=args.seed, bootstrap_override=args.bootstrap
        )


if __name__ == "__main__":
    main()
