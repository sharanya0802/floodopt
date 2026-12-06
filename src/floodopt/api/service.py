"""Backend simulation, comparison timeline builder, and Parquet results reader."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from floodopt.baselines.policies import build_method_spec, run_policy_episode
from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    EstimatorConfig,
    load_estimator_config,
)
from floodopt.eval.runner import GridConfig, _apply_scenario_overrides
from floodopt.optimize.config import OptimizerConfig, load_optimizer_config
from floodopt.sim.config import SimConfig, load_sim_config
from floodopt.sim.models import DispatchAction
from floodopt.sim.runner import run_simulation
from floodopt.sim.scorer import score_dispatch_log
from floodopt.state.config import StreamConfig, load_stream_config
from floodopt.stream.lite import run_lite_stream


class SimulateRequest(BaseModel):
    """Parameters sent from the React UI to execute an interactive comparison run."""

    scenario: str = "baseline"
    seed: int = 42
    fleet_size: int = Field(ge=4, le=32, default=16)
    report_loss_rate: float = Field(ge=0.0, le=0.85, default=0.25)
    loss_spatial_skew: float = Field(ge=0.0, le=2.0, default=0.75)
    inject_surge: bool = False
    inject_closure: bool = False
    method_left: str = "greedy"
    method_right: str = "proposed"
    demo_mode: bool = False


class CachedContext:
    """In-memory cached geography, configs, and pre-fitted Bayesian estimator."""

    def __init__(self) -> None:
        self.sim_cfg: SimConfig = load_sim_config(Path("configs/sim/default.yaml"))
        self.stream_cfg: StreamConfig = load_stream_config(Path("configs/stream/default.yaml"))
        self.est_cfg: EstimatorConfig = load_estimator_config(
            Path("configs/estimator/default.yaml")
        )
        self.opt_cfg: OptimizerConfig = load_optimizer_config(
            Path("configs/optimizer/default.yaml")
        )
        grid_raw = yaml.safe_load(Path("configs/eval/grid.yaml").read_text(encoding="utf-8"))
        self.grid_cfg: GridConfig = GridConfig.model_validate(grid_raw)

        self.zones_gdf: gpd.GeoDataFrame = gpd.read_file("data/processed/zones.geojson")
        self.depots_gdf: gpd.GeoDataFrame = gpd.read_file("data/processed/depots.geojson")
        water_path = Path("data/raw/chennai_waterways.geojson")
        self.waterways_geojson: dict[str, Any] = (
            json.loads(water_path.read_text(encoding="utf-8"))
            if water_path.exists()
            else {"type": "FeatureCollection", "features": []}
        )

        self.zone_coords: dict[str, tuple[float, float]] = {
            str(r["zone_id"]): (float(r["centroid_lon"]), float(r["centroid_lat"]))
            for _, r in self.zones_gdf.iterrows()
        }
        self.depot_coords: dict[str, tuple[float, float]] = {
            str(r["depot_id"]): (float(r["lon"]), float(r["lat"]))
            for _, r in self.depots_gdf.iterrows()
        }

        # Pre-fit Bayesian estimator once on disjoint calibration seeds
        cal_runs = []
        zone_meta = None
        for s in self.est_cfg.calibration_seeds[:6]:
            sr = run_simulation(self.sim_cfg, seed=s)
            zone_meta = sr.zone_metadata
            st_r = run_lite_stream(
                sr.stream_events,
                sr.ground_truth.zone_ids,
                self.stream_cfg,
                len(sr.ground_truth.epoch_times_min),
            )
            cal_runs.append((st_r.snapshots_by_epoch, sr.ground_truth))
        assert zone_meta is not None
        self.bayes = BayesianBiasCorrectedEstimator(self.est_cfg, use_dedup=True)
        self.bayes.fit(cal_runs, zone_meta)


@lru_cache(maxsize=1)
def get_context() -> CachedContext:
    """Return singleton cached API context."""
    return CachedContext()


def _coord_for_loc(ctx: CachedContext, loc_id: str) -> tuple[float, float]:
    if loc_id in ctx.depot_coords:
        return ctx.depot_coords[loc_id]
    return ctx.zone_coords.get(loc_id, (80.25, 13.06))


def _build_method_frames(
    ctx: CachedContext,
    method_name: str,
    sim_res: Any,
    snaps: dict[int, Any],
    unit_cap: float,
    epoch_min: float,
) -> list[dict[str, Any]]:
    spec = build_method_spec(method_name, ctx.opt_cfg, ctx.est_cfg, ctx.bayes)
    out = run_policy_episode(spec, sim_res, snaps, unit_cap, epoch_min)
    gt = sim_res.ground_truth
    n_epochs = len(gt.epoch_times_min)

    actions_by_ep: dict[int, list[DispatchAction]] = defaultdict(list)
    for act in out.dispatch_log:
        actions_by_ep[act.epoch].append(act)

    expl_by_ep_unit: dict[tuple[int, str], dict[str, Any]] = {}
    for ex in out.explanations:
        expl_by_ep_unit[(ex.epoch, ex.unit_id)] = {
            "unit_id": ex.unit_id,
            "origin_id": ex.origin_id,
            "target_zone": ex.target_zone,
            "travel_time_min": ex.travel_time_min,
            "demand_mean": ex.target_demand_mean,
            "demand_q10": ex.target_demand_q10,
            "demand_q90": ex.target_demand_q90,
            "urgency": ex.target_urgency,
            "prior_served_ratio": ex.target_prior_served_ratio,
            "city_avg_served_ratio": ex.city_avg_served_ratio,
            "rejected_alternative": ex.rejected_alternative_zone,
            "rejection_reason": ex.rejection_reason,
            "summary_text": ex.summary_text,
        }

    # Pre-compute cumulative prefix scores at each epoch cleanly
    frames: list[dict[str, Any]] = []
    unit_positions = {uid: _coord_for_loc(ctx, did) for uid, did in gt.unit_home_depots.items()}
    cum_actions: list[DispatchAction] = []

    for e in range(n_epochs):
        ep_actions = actions_by_ep.get(e, [])
        cum_actions.extend(ep_actions)
        # Prefix ground-truth slice up to epoch e
        ep_gt = _slice_gt_through_epoch(gt, e)
        sc_sum = score_dispatch_log(ep_gt, cum_actions, unit_cap, epoch_min)

        unit_states: list[dict[str, Any]] = []
        dispatches_payload: list[dict[str, Any]] = []
        act_by_unit = {a.unit_id: a for a in ep_actions}
        for uid in sorted(gt.unit_home_depots.keys()):
            if uid in act_by_unit:
                a = act_by_unit[uid]
                from_lon, from_lat = _coord_for_loc(ctx, a.origin_id)
                to_lon, to_lat = _coord_for_loc(ctx, a.target_zone)
                unit_positions[uid] = (to_lon, to_lat)
                unit_states.append(
                    {
                        "unit_id": uid,
                        "lon": to_lon,
                        "lat": to_lat,
                        "from_lon": from_lon,
                        "from_lat": from_lat,
                        "target_zone": a.target_zone,
                        "active": True,
                    }
                )
                expl = expl_by_ep_unit.get(
                    (e, uid),
                    {
                        "unit_id": uid,
                        "origin_id": a.origin_id,
                        "target_zone": a.target_zone,
                        "travel_time_min": 0.0,
                        "demand_mean": 0.0,
                        "demand_q10": 0.0,
                        "demand_q90": 0.0,
                        "urgency": 1.0,
                        "prior_served_ratio": sc_sum.per_zone_served_fraction.get(
                            a.target_zone, 0.0
                        ),
                        "city_avg_served_ratio": float(
                            np.mean(list(sc_sum.per_zone_served_fraction.values()))
                        ),
                        "rejected_alternative": None,
                        "rejection_reason": "Greedy nearest-unit priority dispatch",
                        "summary_text": (
                            f"Greedy dispatch assigned {uid} from {a.origin_id} to {a.target_zone}."
                        ),
                    },
                )
                dispatches_payload.append(expl)
            else:
                cur_lon, cur_lat = unit_positions[uid]
                unit_states.append(
                    {
                        "unit_id": uid,
                        "lon": cur_lon,
                        "lat": cur_lat,
                        "from_lon": cur_lon,
                        "from_lat": cur_lat,
                        "target_zone": None,
                        "active": False,
                    }
                )

        solve_ms = out.solve_times_ms[e] if e < len(out.solve_times_ms) else 0.0
        mip_gap = out.mip_gaps[e] if e < len(out.mip_gaps) else 0.0
        frames.append(
            {
                "method": method_name,
                "metrics": {
                    "unmet_demand": round(sc_sum.unmet_demand, 1),
                    "unmet_fraction": round(sc_sum.unmet_fraction, 4),
                    "total_true_demand": round(sc_sum.total_true_demand, 1),
                    "gini": round(sc_sum.gini_served_fraction, 4),
                    "worst_zone_served": round(sc_sum.worst_zone_served_fraction, 4),
                    "max_min_gap": round(sc_sum.max_min_served_gap, 4),
                    "mean_response_time_min": round(sc_sum.mean_response_time_min, 2),
                    "reassignment_count": sc_sum.reassignment_count,
                    "solve_time_ms": round(solve_ms, 2),
                    "mip_gap": round(mip_gap, 4),
                },
                "per_zone_served_fraction": {
                    k: round(v, 4) for k, v in sc_sum.per_zone_served_fraction.items()
                },
                "units": unit_states,
                "dispatches": dispatches_payload,
            }
        )
    return frames


def _slice_gt_through_epoch(gt: Any, max_epoch: int) -> Any:
    """Create a shallow view of GroundTruthState truncated through `max_epoch`."""
    from copy import copy

    sliced = copy(gt)
    sliced.epoch_times_min = gt.epoch_times_min[: max_epoch + 1]
    sliced.true_demand_epoch = gt.true_demand_epoch[:, : max_epoch + 1]
    sliced.true_urgency_epoch = gt.true_urgency_epoch[:, : max_epoch + 1]
    sliced.zone_closed_epoch = gt.zone_closed_epoch[:, : max_epoch + 1]
    sliced.depot_to_zone_tt_min = gt.depot_to_zone_tt_min[: max_epoch + 1]
    sliced.zone_to_zone_tt_min = gt.zone_to_zone_tt_min[: max_epoch + 1]
    sliced.true_incidents = [inc for inc in gt.true_incidents if inc.epoch <= max_epoch]
    return sliced


def run_interactive_simulation(req: SimulateRequest) -> dict[str, Any]:
    """Execute simulation + side-by-side comparison and return timeline frames."""
    ctx = get_context()
    if req.demo_mode:
        # Scripted 3-minute story: surge + northern report skew + mid-storm road closure
        sim_cfg = _apply_scenario_overrides(
            ctx.sim_cfg,
            {
                "report_loss_rate": 0.42,
                "loss_spatial_skew": 1.35,
                "surge_magnitude": 2.8,
                "surge_start_min": 90.0,
                "surge_duration_min": 75.0,
                "surge_zones": ["Z01", "Z02", "Z06"],
                "closure_count": 3,
                "closure_start_min": 135.0,
                "closure_duration_min": 60.0,
                "fleet_size": 14,
            },
        )
        seed = 42
    else:
        overrides = (
            dict(ctx.grid_cfg.scenarios[req.scenario].overrides)
            if req.scenario in ctx.grid_cfg.scenarios
            else {}
        )
        overrides.update(
            {
                "fleet_size": req.fleet_size,
                "report_loss_rate": req.report_loss_rate,
                "loss_spatial_skew": req.loss_spatial_skew,
            }
        )
        if req.inject_surge:
            overrides["surge_magnitude"] = 3.2
            overrides["surge_duration_min"] = 90.0
        if req.inject_closure:
            overrides["closure_count"] = 4
            overrides["closure_duration_min"] = 120.0
        sim_cfg = _apply_scenario_overrides(ctx.sim_cfg, overrides)
        seed = req.seed

    sim_res = run_simulation(sim_cfg, seed=seed)
    gt = sim_res.ground_truth
    n_epochs = len(gt.epoch_times_min)
    st_res = run_lite_stream(
        sim_res.stream_events, gt.zone_ids, ctx.stream_cfg, total_epochs=n_epochs
    )

    left_frames = _build_method_frames(
        ctx,
        req.method_left,
        sim_res,
        st_res.snapshots_by_epoch,
        sim_cfg.knobs.unit_capacity_per_epoch,
        sim_cfg.epoch_min,
    )
    right_frames = _build_method_frames(
        ctx,
        req.method_right,
        sim_res,
        st_res.snapshots_by_epoch,
        sim_cfg.knobs.unit_capacity_per_epoch,
        sim_cfg.epoch_min,
    )

    # Group observed incidents by epoch for map markers
    inc_by_epoch: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in sim_res.stream_events:
        if ev.topic == "incidents":
            ep = min(n_epochs - 1, max(0, int(ev.event_time_min // sim_cfg.epoch_min)))
            inc_by_epoch[ep].append(
                {
                    "event_id": ev.event_id,
                    "zone_id": ev.zone_id,
                    "lat": float(ev.payload.get("lat", 13.06)),
                    "lon": float(ev.payload.get("lon", 80.25)),
                    "urgency": int(ev.payload.get("reported_urgency", 1)),
                    "units": float(ev.payload.get("reported_units", 1.0)),
                    "channel": str(ev.payload.get("source_channel", "helpline")),
                }
            )

    story_beats = {
        0: "Phase 1/4: Normal monsoon onset — units staged across Chennai depots.",
        6: "Phase 2/4: Demand surge hits northern low-connectivity zones (Z01, Z02, Z06).",
        9: (
            "Phase 3/4: Road closures sever flooded corridors; "
            "northern reports are heavily under-counted."
        ),
        14: "Phase 4/4: Proposed estimator + CVaR fairness recovers northern equity vs Greedy.",
    }

    frames: list[dict[str, Any]] = []
    for e in range(n_epochs):
        snap = st_res.snapshots_by_epoch[e]
        est_map = ctx.bayes.predict(snap, sim_res.zone_metadata, gt.zone_connectivity)
        zone_states: dict[str, dict[str, Any]] = {}
        for z_idx, zid in enumerate(gt.zone_ids):
            est = est_map[zid]
            zst = snap.zones[zid]
            zone_states[zid] = {
                "zone_id": zid,
                "estimated_demand": round(est.mean, 2),
                "q10": round(est.q10, 2),
                "q90": round(est.q90, 2),
                "interval_width": round(est.q90 - est.q10, 2),
                "reporting_coverage_hat": round(est.reporting_rate_hat, 3),
                "connectivity": round(gt.zone_connectivity[zid], 3),
                "true_demand": round(float(gt.true_demand_epoch[z_idx, e]), 2),
                "flood_depth_m": round(zst.flood_depth_proxy_m, 3),
                "rainfall_mm_hr": round(zst.rainfall_mm_hr, 1),
                "corridor_closed": bool(zst.corridor_closed),
                "raw_reports": zst.raw_incident_count,
                "dedup_reports": zst.dedup_incident_count,
            }

        frames.append(
            {
                "epoch": e,
                "time_min": float(gt.epoch_times_min[e]),
                "watermark_min": snap.watermark_min,
                "story_caption": story_beats.get(e) if req.demo_mode else None,
                "zones": zone_states,
                "incidents": inc_by_epoch.get(e, [])[:80],
                "left": left_frames[e],
                "right": right_frames[e],
            }
        )

    return {
        "is_synthetic": True,
        "scenario": "demo_story" if req.demo_mode else req.scenario,
        "seed": seed,
        "config_hash": sim_res.config_hash,
        "stream_metrics": st_res.metrics.model_dump(),
        "method_left": req.method_left,
        "method_right": req.method_right,
        "frames": frames,
    }


def load_saved_results() -> dict[str, Any]:
    """Load real generated Parquet results from `results/` for the Results and Audit pages."""
    res_dir = Path("results")
    payload: dict[str, Any] = {"is_synthetic": True, "available": False}
    if not (res_dir / "main_summary.parquet").exists():
        return payload

    payload["available"] = True
    payload["main_summary"] = pd.read_parquet(res_dir / "main_summary.parquet").to_dict(
        orient="records"
    )
    if (res_dir / "paired_tests.parquet").exists():
        payload["paired_tests"] = pd.read_parquet(res_dir / "paired_tests.parquet").to_dict(
            orient="records"
        )
    if (res_dir / "ablation_summary.parquet").exists():
        payload["ablation_summary"] = pd.read_parquet(res_dir / "ablation_summary.parquet").to_dict(
            orient="records"
        )
    if (res_dir / "phase5_pareto.parquet").exists():
        pareto_df = pd.read_parquet(res_dir / "phase5_pareto.parquet")
        payload["pareto"] = (
            pareto_df.groupby(["uncertainty_mode", "lambda_fair"], as_index=False)
            .mean(numeric_only=True)
            .to_dict(orient="records")
        )
    if (res_dir / "run_metadata.json").exists():
        payload["metadata"] = json.loads(
            (res_dir / "run_metadata.json").read_text(encoding="utf-8")
        )
    return payload


def load_saved_audit() -> dict[str, Any]:
    """Load Phase 4 estimation & fairness audit outputs from `results/`."""
    res_dir = Path("results")
    payload: dict[str, Any] = {"is_synthetic": True, "available": False}
    if not (res_dir / "phase4_audit_summary.parquet").exists():
        return payload
    payload["available"] = True
    payload["summary"] = pd.read_parquet(res_dir / "phase4_audit_summary.parquet").to_dict(
        orient="records"
    )
    if (res_dir / "phase4_audit_by_zone.parquet").exists():
        payload["by_zone"] = pd.read_parquet(res_dir / "phase4_audit_by_zone.parquet").to_dict(
            orient="records"
        )
    return payload
