"""Experiment harness executing full/quick scenario grids and ablations."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
import yaml
from pydantic import BaseModel

from floodopt.baselines.policies import (
    ABLATION_NAMES,
    METHOD_NAMES,
    build_method_spec,
    run_policy_episode,
)
from floodopt.estimation.estimators import (
    BayesianBiasCorrectedEstimator,
    load_estimator_config,
)
from floodopt.eval.plotting import generate_all_paper_figures
from floodopt.eval.stats import compute_paired_tests, compute_summary_with_ci
from floodopt.eval.tables import generate_all_latex_tables
from floodopt.optimize.config import load_optimizer_config
from floodopt.sim.config import SimConfig, load_sim_config
from floodopt.sim.runner import run_simulation
from floodopt.state.config import load_stream_config
from floodopt.stream.lite import run_lite_stream

logger = structlog.get_logger(__name__)

PRIMARY_AND_SECONDARY_METRICS = [
    "unmet_demand",
    "unmet_fraction",
    "max_min_gap",
    "gini",
    "worst_zone_served",
    "mean_rt_min",
    "p90_rt_min",
    "reassignment_count",
    "mean_solve_ms",
    "p95_solve_ms",
    "stream_p95_ms",
    "stream_throughput_eps",
]


class ScenarioSpec(BaseModel):
    """Scenario label and knob overrides."""

    label: str
    overrides: dict[str, Any] = {}


class GridConfig(BaseModel):
    """Experiment grid YAML schema."""

    full_seeds: list[int]
    quick_seeds: list[int]
    ablation_scenarios: list[str]
    scenarios: dict[str, ScenarioSpec]


def _git_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except Exception:
        return "uncommitted"


def _package_versions() -> dict[str, str]:
    pkgs = ["floodopt", "numpy", "scipy", "pandas", "scikit-learn", "pydantic", "geopandas"]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except Exception:
            out[p] = "unknown"
    return out


def _apply_scenario_overrides(base_cfg: SimConfig, overrides: dict[str, Any]) -> SimConfig:
    cfg = base_cfg.model_copy(deep=True)
    for k, v in overrides.items():
        if hasattr(cfg.knobs, k):
            setattr(cfg.knobs, k, v)
        elif k == "profile_name":
            cfg.profile_name = str(v)
            if cfg.profile_name in cfg.profiles:
                preset = cfg.profiles[cfg.profile_name]
                cfg.rainfall.peak_intensity_mm_hr = preset.peak_intensity_mm_hr
                if preset.surge_zones:
                    cfg.knobs.surge_zones = list(preset.surge_zones)
    return cfg


def _collect_run_row(
    scenario: str,
    scenario_label: str,
    seed: int,
    method: str,
    sim_hash: str,
    stream_p95_ms: float,
    stream_eps: float,
    is_oracle: bool,
    out_summary: Any,
    solve_times_ms: list[float],
    mip_gaps: list[float],
    fallback_count: int,
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "scenario_label": scenario_label,
        "seed": seed,
        "method": method,
        "is_oracle": is_oracle,
        "is_synthetic": True,
        "config_hash": sim_hash,
        "total_true_demand": out_summary.total_true_demand,
        "total_served_demand": out_summary.total_served_demand,
        "unmet_demand": out_summary.unmet_demand,
        "unmet_fraction": out_summary.unmet_fraction,
        "max_min_gap": out_summary.max_min_served_gap,
        "worst_zone_served": out_summary.worst_zone_served_fraction,
        "gini": out_summary.gini_served_fraction,
        "mean_rt_min": out_summary.mean_response_time_min,
        "p90_rt_min": out_summary.p90_response_time_min,
        "reassignment_count": float(out_summary.reassignment_count),
        "infeasible_dispatches": out_summary.infeasible_dispatch_count,
        "conservation_violations": out_summary.conservation_violations,
        "mean_solve_ms": float(np.mean(solve_times_ms)) if solve_times_ms else 0.0,
        "p95_solve_ms": float(np.percentile(solve_times_ms, 95)) if solve_times_ms else 0.0,
        "mean_mip_gap": float(np.mean(mip_gaps)) if mip_gaps else 0.0,
        "fallback_count": fallback_count,
        "stream_p95_ms": stream_p95_ms,
        "stream_throughput_eps": stream_eps,
    }


def run_experiments(
    quick: bool = False,
    grid_path: Path = Path("configs/eval/grid.yaml"),
    results_dir: Path = Path("results"),
    paper_fig_dir: Path = Path("paper/figures"),
    paper_table_dir: Path = Path("paper/tables"),
) -> dict[str, Path]:
    """Run main scenario grid, ablations, statistics, figures, and LaTeX tables."""
    t_wall0 = time.perf_counter()
    grid_raw = yaml.safe_load(grid_path.read_text(encoding="utf-8"))
    grid = GridConfig.model_validate(grid_raw)
    seeds = grid.quick_seeds if quick else grid.full_seeds

    sim_base = load_sim_config(Path("configs/sim/default.yaml"))
    stream_cfg = load_stream_config(Path("configs/stream/default.yaml"))
    est_cfg = load_estimator_config(Path("configs/estimator/default.yaml"))
    opt_cfg = load_optimizer_config(Path("configs/optimizer/default.yaml"))

    # Fit estimators strictly on calibration seeds (disjoint from full_seeds/quick_seeds)
    cal_runs = []
    zone_meta = None
    for s in est_cfg.calibration_seeds:
        sr = run_simulation(sim_base, seed=s)
        zone_meta = sr.zone_metadata
        st_res = run_lite_stream(
            sr.stream_events,
            sr.ground_truth.zone_ids,
            stream_cfg,
            len(sr.ground_truth.epoch_times_min),
        )
        cal_runs.append((st_res.snapshots_by_epoch, sr.ground_truth))
    assert zone_meta is not None

    bayes_dedup = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=True)
    bayes_dedup.fit(cal_runs, zone_meta)
    bayes_nodedup = BayesianBiasCorrectedEstimator(est_cfg, use_dedup=False)
    bayes_nodedup.fit(cal_runs, zone_meta)

    method_specs = {
        m: build_method_spec(m, opt_cfg, est_cfg, bayes_dedup, bayes_nodedup)
        for m in set(METHOD_NAMES) | set(ABLATION_NAMES)
    }

    main_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []

    for sc_name, sc_spec in grid.scenarios.items():
        sc_sim_cfg = _apply_scenario_overrides(sim_base, sc_spec.overrides)
        is_ablation_sc = sc_name in grid.ablation_scenarios
        logger.info("running_scenario", scenario=sc_name, n_seeds=len(seeds), quick=quick)

        for seed in seeds:
            sim_res = run_simulation(sc_sim_cfg, seed=seed)
            st_res = run_lite_stream(
                sim_res.stream_events,
                sim_res.ground_truth.zone_ids,
                stream_cfg,
                len(sim_res.ground_truth.epoch_times_min),
            )

            # Main 5 methods on identical (scenario, seed) realization
            for m_name in METHOD_NAMES:
                out = run_policy_episode(
                    method_specs[m_name],
                    sim_res,
                    st_res.snapshots_by_epoch,
                    sc_sim_cfg.knobs.unit_capacity_per_epoch,
                    sc_sim_cfg.epoch_min,
                )
                assert out.summary.conservation_violations == 0
                assert out.summary.infeasible_dispatch_count == 0
                row = _collect_run_row(
                    sc_name,
                    sc_spec.label,
                    seed,
                    m_name,
                    sim_res.config_hash,
                    st_res.metrics.p95_process_latency_ms,
                    st_res.metrics.throughput_eps,
                    out.is_oracle,
                    out.summary,
                    out.solve_times_ms,
                    out.mip_gaps,
                    out.fallback_count,
                )
                main_rows.append(row)
                if is_ablation_sc and m_name == "proposed":
                    ablation_rows.append(row)

            # Ablations (reuse `proposed` row already captured above)
            if is_ablation_sc:
                for ab_name in ABLATION_NAMES:
                    if ab_name == "proposed":
                        continue
                    out_ab = run_policy_episode(
                        method_specs[ab_name],
                        sim_res,
                        st_res.snapshots_by_epoch,
                        sc_sim_cfg.knobs.unit_capacity_per_epoch,
                        sc_sim_cfg.epoch_min,
                    )
                    ablation_rows.append(
                        _collect_run_row(
                            sc_name,
                            sc_spec.label,
                            seed,
                            ab_name,
                            sim_res.config_hash,
                            st_res.metrics.p95_process_latency_ms,
                            st_res.metrics.throughput_eps,
                            False,
                            out_ab.summary,
                            out_ab.solve_times_ms,
                            out_ab.mip_gaps,
                            out_ab.fallback_count,
                        )
                    )

    results_dir.mkdir(parents=True, exist_ok=True)
    main_df = pd.DataFrame(main_rows)
    ablation_df = pd.DataFrame(ablation_rows)

    main_summary = compute_summary_with_ci(
        main_df,
        ["scenario", "scenario_label", "method", "is_oracle"],
        PRIMARY_AND_SECONDARY_METRICS,
    )
    paired_tests = compute_paired_tests(main_df)
    ablation_summary = compute_summary_with_ci(
        ablation_df, ["scenario", "scenario_label", "method"], PRIMARY_AND_SECONDARY_METRICS
    )

    main_df.to_parquet(results_dir / "main_runs.parquet", index=False)
    ablation_df.to_parquet(results_dir / "ablation_runs.parquet", index=False)
    main_summary.to_parquet(results_dir / "main_summary.parquet", index=False)
    paired_tests.to_parquet(results_dir / "paired_tests.parquet", index=False)
    ablation_summary.to_parquet(results_dir / "ablation_summary.parquet", index=False)

    meta = {
        "mode": "quick" if quick else "full",
        "seeds": seeds,
        "git_hash": _git_hash(),
        "grid_sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest()[:12],
        "versions": _package_versions(),
        "wall_time_s": round(time.perf_counter() - t_wall0, 2),
        "n_main_runs": len(main_df),
        "n_ablation_runs": len(ablation_df),
        "is_synthetic": True,
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Generate publication figures and LaTeX tables strictly from results/*.parquet
    generate_all_paper_figures(results_dir, paper_fig_dir)
    generate_all_latex_tables(results_dir, paper_table_dir)

    logger.info(
        "experiments_complete",
        mode=meta["mode"],
        wall_time_s=meta["wall_time_s"],
        main_runs=len(main_df),
        ablation_runs=len(ablation_df),
    )
    return {
        "main_runs": results_dir / "main_runs.parquet",
        "main_summary": results_dir / "main_summary.parquet",
        "paired_tests": results_dir / "paired_tests.parquet",
        "ablation_summary": results_dir / "ablation_summary.parquet",
        "metadata": results_dir / "run_metadata.json",
    }


def main() -> None:
    """CLI entrypoint for reproducible experiment suite."""
    parser = argparse.ArgumentParser(description="Run FloodOpt experiment harness.")
    parser.add_argument("--quick", action="store_true", help="Run fast 5-seed quick mode.")
    parser.add_argument("--grid", type=Path, default=Path("configs/eval/grid.yaml"))
    args = parser.parse_args()
    run_experiments(quick=args.quick, grid_path=args.grid)


if __name__ == "__main__":
    main()
