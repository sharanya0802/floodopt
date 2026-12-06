"""End-to-end deterministic simulator runner and replay artifact exporter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from floodopt.sim.config import SimConfig, load_sim_config
from floodopt.sim.demand_process import simulate_true_demand
from floodopt.sim.hazard_process import simulate_rainfall_and_depth, simulate_road_dynamics
from floodopt.sim.models import GroundTruthState, SimulationResult
from floodopt.sim.observation_process import generate_observed_stream


def _allocate_units_to_depots(depots_df: pd.DataFrame, fleet_size: int) -> dict[str, str]:
    """Deterministically assign `fleet_size` rescue units across configured depots."""
    depot_ids = [str(d) for d in depots_df["depot_id"].tolist()]
    caps = depots_df["capacity_units"].to_numpy(dtype=int)
    weighted_pool: list[str] = []
    max_rounds = max(int(caps.max()), 1)
    for r in range(max_rounds):
        for did, cap in zip(depot_ids, caps.tolist(), strict=True):
            if r < cap:
                weighted_pool.append(did)
    if not weighted_pool:
        weighted_pool = depot_ids

    unit_home: dict[str, str] = {}
    for u_idx in range(fleet_size):
        unit_id = f"U{u_idx + 1:02d}"
        unit_home[unit_id] = weighted_pool[u_idx % len(weighted_pool)]
    return unit_home


def _config_hash(cfg: SimConfig, seed: int) -> str:
    """Compute a stable SHA-256 short digest of simulation configuration and seed."""
    payload = cfg.model_dump(mode="json")
    payload["effective_seed"] = seed
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def run_simulation(cfg: SimConfig, seed: int | None = None) -> SimulationResult:
    """Run a deterministic flood simulation given configuration and explicit seed."""
    eff_seed = cfg.seed if seed is None else seed
    rng = np.random.default_rng(eff_seed)

    geo_dir = cfg.geo_processed_dir
    zones_df = (
        pd.read_parquet(geo_dir / "zones.parquet").sort_values("zone_num").reset_index(drop=True)
    )
    depots_df = (
        pd.read_parquet(geo_dir / "depots.parquet").sort_values("depot_id").reset_index(drop=True)
    )
    dz_base = pd.read_parquet(geo_dir / "depot_to_zone_normal_min.parquet")
    zz_base = pd.read_parquet(geo_dir / "zone_to_zone_normal_min.parquet")

    zone_ids = [str(z) for z in zones_df["zone_id"].tolist()]
    depot_ids = [str(d) for d in depots_df["depot_id"].tolist()]
    dz_mat = dz_base.loc[depot_ids, zone_ids].to_numpy(dtype=float)
    zz_mat = zz_base.loc[zone_ids, zone_ids].to_numpy(dtype=float)

    unit_home_depots = _allocate_units_to_depots(depots_df, cfg.knobs.fleet_size)
    conn_map = {zid: float(cfg.zone_connectivity.get(zid, 0.65)) for zid in zone_ids}

    tick_times, rainfall, depth = simulate_rainfall_and_depth(zones_df, cfg, rng)
    epoch_times, closed_epoch, dz_tt, zz_tt = simulate_road_dynamics(
        zones_df, dz_mat, zz_mat, depth, tick_times, cfg
    )
    true_demand, true_urgency, true_incidents = simulate_true_demand(
        zones_df, depth, tick_times, cfg, rng
    )
    stream_events = generate_observed_stream(
        zones_df=zones_df,
        true_incidents=true_incidents,
        rainfall_mm_hr=rainfall,
        flood_depth_m=depth,
        zone_closed_epoch=closed_epoch,
        tick_times_min=tick_times,
        epoch_times_min=epoch_times,
        unit_home_depots=unit_home_depots,
        cfg=cfg,
        rng=rng,
    )

    gt = GroundTruthState(
        seed=eff_seed,
        profile_name=cfg.profile_name,
        zone_ids=zone_ids,
        depot_ids=depot_ids,
        tick_times_min=tick_times,
        epoch_times_min=epoch_times,
        rainfall_mm_hr=rainfall,
        flood_depth_m=depth,
        zone_closed_epoch=closed_epoch,
        depot_to_zone_tt_min=dz_tt,
        zone_to_zone_tt_min=zz_tt,
        true_demand_epoch=true_demand,
        true_urgency_epoch=true_urgency,
        true_incidents=true_incidents,
        zone_connectivity=conn_map,
        unit_home_depots=unit_home_depots,
        is_synthetic=True,
    )

    return SimulationResult(
        seed=eff_seed,
        config_hash=_config_hash(cfg, eff_seed),
        zone_metadata=zones_df,
        ground_truth=gt,
        stream_events=stream_events,
        is_synthetic=True,
    )


def export_simulation_artifacts(result: SimulationResult, out_dir: Path) -> tuple[Path, Path]:
    """Write replay stream (`events.jsonl`) and ground-truth table (`ground_truth.parquet`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_path = out_dir / "events.jsonl"
    with stream_path.open("w", encoding="utf-8") as fh:
        for ev in result.stream_events:
            fh.write(ev.model_dump_json() + "\n")

    gt = result.ground_truth
    rows: list[dict[str, float | int | str | bool]] = []
    for z_idx, zid in enumerate(gt.zone_ids):
        for e_idx, e_time in enumerate(gt.epoch_times_min.tolist()):
            rows.append(
                {
                    "seed": gt.seed,
                    "config_hash": result.config_hash,
                    "profile_name": gt.profile_name,
                    "zone_id": zid,
                    "epoch": e_idx,
                    "epoch_time_min": float(e_time),
                    "true_demand": float(gt.true_demand_epoch[z_idx, e_idx]),
                    "true_urgency": float(gt.true_urgency_epoch[z_idx, e_idx]),
                    "corridor_closed": bool(gt.zone_closed_epoch[z_idx, e_idx]),
                    "connectivity": float(gt.zone_connectivity[zid]),
                    "is_synthetic": True,
                }
            )
    gt_path = out_dir / "ground_truth.parquet"
    pd.DataFrame(rows).to_parquet(gt_path, index=False)
    return stream_path, gt_path


def main() -> None:
    """CLI entrypoint to run a single simulation and export replay artifacts."""
    import argparse

    parser = argparse.ArgumentParser(description="Run deterministic Phase 2 flood simulation.")
    parser.add_argument("--config", type=Path, default=Path("configs/sim/default.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/sim_sample"))
    args = parser.parse_args()

    cfg = load_sim_config(args.config)
    res = run_simulation(cfg, seed=args.seed)
    stream_path, gt_path = export_simulation_artifacts(res, args.out_dir)
    print(
        f"[SYNTHETIC] seed={res.seed} hash={res.config_hash} "
        f"true_incidents={len(res.ground_truth.true_incidents)} "
        f"true_demand={res.ground_truth.true_demand_epoch.sum():.1f} "
        f"stream_events={len(res.stream_events)} -> {stream_path}, {gt_path}"
    )


if __name__ == "__main__":
    main()
