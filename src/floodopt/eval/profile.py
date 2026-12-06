"""Phase 8 performance profiling: solve latency percentiles and scaling with fleet/zones."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from floodopt.optimize.config import OptimizerConfig
from floodopt.optimize.milp import EpochOptimizationProblem, solve_epoch_milp
from floodopt.sim.config import load_sim_config
from floodopt.sim.runner import run_simulation
from floodopt.state.config import load_stream_config
from floodopt.stream.lite import run_lite_stream


def run_performance_profile(
    out_path: Path = Path("results/performance_profile.json"),
) -> dict[str, object]:
    """Profile stream ingestion throughput and HiGHS MILP solve scaling."""
    sim_cfg = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    sim_res = run_simulation(sim_cfg, seed=42)
    st_res = run_lite_stream(
        sim_res.stream_events,
        sim_res.ground_truth.zone_ids,
        stream_cfg,
        len(sim_res.ground_truth.epoch_times_min),
    )

    opt_cfg = OptimizerConfig()
    rng = np.random.default_rng(42)

    fleet_scaling: list[dict[str, float | int]] = []
    for fleet in (8, 16, 24, 32):
        times_ms: list[float] = []
        for rep in range(10):
            n_z = 15
            demands = np.maximum(0.0, rng.gamma(2.5, 2.0, size=(n_z, opt_cfg.k_scenarios)))
            tt = rng.uniform(4.0, 35.0, size=(fleet, n_z))
            prob = EpochOptimizationProblem(
                epoch=rep,
                zone_ids=[f"Z{i + 1:02d}" for i in range(n_z)],
                free_unit_ids=[f"U{i + 1:02d}" for i in range(fleet)],
                unit_origins={f"U{i + 1:02d}": "D1" for i in range(fleet)},
                travel_time_min=tt,
                unit_capacity=3.2,
                demand_scenarios=demands,
                urgency_weights=np.ones(n_z),
                prev_assignments={},
                cum_served_prev=np.zeros(n_z),
                cum_demand_prev=np.full(n_z, 10.0),
            )
            t0 = time.perf_counter()
            res = solve_epoch_milp(prob, opt_cfg)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert not res.used_fallback
        fleet_scaling.append(
            {
                "fleet_size": fleet,
                "n_zones": 15,
                "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
                "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                "max_ms": round(float(np.max(times_ms)), 2),
            }
        )

    zone_scaling: list[dict[str, float | int]] = []
    for n_z in (10, 15, 30, 50):
        times_ms = []
        fleet = 16
        for rep in range(8):
            demands = np.maximum(0.0, rng.gamma(2.5, 2.0, size=(n_z, opt_cfg.k_scenarios)))
            tt = rng.uniform(4.0, 35.0, size=(fleet, n_z))
            prob = EpochOptimizationProblem(
                epoch=rep,
                zone_ids=[f"Z{i + 1:02d}" for i in range(n_z)],
                free_unit_ids=[f"U{i + 1:02d}" for i in range(fleet)],
                unit_origins={f"U{i + 1:02d}": "D1" for i in range(fleet)},
                travel_time_min=tt,
                unit_capacity=3.2,
                demand_scenarios=demands,
                urgency_weights=np.ones(n_z),
                prev_assignments={},
                cum_served_prev=np.zeros(n_z),
                cum_demand_prev=np.full(n_z, 10.0),
            )
            t0 = time.perf_counter()
            solve_epoch_milp(prob, opt_cfg)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        zone_scaling.append(
            {
                "fleet_size": fleet,
                "n_zones": n_z,
                "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
                "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                "max_ms": round(float(np.max(times_ms)), 2),
            }
        )

    payload: dict[str, object] = {
        "stream_metrics": st_res.metrics.model_dump(),
        "fleet_scaling": fleet_scaling,
        "zone_scaling": zone_scaling,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for Phase 8 profiling."""
    res = run_performance_profile()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
