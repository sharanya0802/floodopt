"""Typed configuration schemas and loader for the Phase 2 flood simulator."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RainfallConfig(BaseModel):
    """Parameters governing rainfall hyetograph and flood-depth hydrology."""

    peak_intensity_mm_hr: float = Field(gt=0.0, default=50.0)
    baseline_intensity_mm_hr: float = Field(ge=0.0, default=8.0)
    peak1_center_min: float = Field(ge=0.0, default=110.0)
    peak1_width_min: float = Field(gt=0.0, default=45.0)
    peak2_center_min: float = Field(ge=0.0, default=230.0)
    peak2_width_min: float = Field(gt=0.0, default=55.0)
    spatial_corr_length_km: float = Field(gt=0.0, default=8.5)
    spatial_noise_std: float = Field(ge=0.0, default=0.18)
    runoff_coeff: float = Field(gt=0.0, default=0.0042)
    drainage_rate_per_hr: float = Field(ge=0.0, default=0.065)


class DemandConfig(BaseModel):
    """Parameters governing the non-homogeneous rescue demand arrival process."""

    base_rate_per_tick: float = Field(ge=0.0, default=0.55)
    depth_threshold_m: float = Field(ge=0.0, default=0.12)
    depth_exponent: float = Field(gt=0.0, default=1.35)
    demand_units_mean: float = Field(gt=0.0, default=2.2)
    spatial_demand_corr_std: float = Field(ge=0.0, default=0.15)


class RoadDynamicsConfig(BaseModel):
    """Thresholds and inflation factors for dynamic flooded road networks."""

    closure_depth_m: float = Field(gt=0.0, default=0.45)
    reopen_depth_m: float = Field(gt=0.0, default=0.30)
    max_travel_inflation: float = Field(ge=1.0, default=3.2)
    depth_inflation_alpha: float = Field(ge=0.0, default=2.4)
    depth_inflation_beta: float = Field(gt=0.0, default=1.3)


class ScenarioKnobs(BaseModel):
    """Experimental knobs for stress scenarios and sensitivity analyses."""

    report_loss_rate: float = Field(ge=0.0, le=0.95, default=0.25)
    loss_spatial_skew: float = Field(ge=0.0, le=2.0, default=0.75)
    delay_mean_min: float = Field(ge=0.0, default=6.0)
    delay_std_min: float = Field(ge=0.0, default=4.5)
    out_of_order_prob: float = Field(ge=0.0, le=1.0, default=0.20)
    duplicate_prob: float = Field(ge=0.0, le=1.0, default=0.30)
    false_positive_rate_per_hr: float = Field(ge=0.0, default=0.6)
    location_noise_m: float = Field(ge=0.0, default=350.0)
    surge_magnitude: float = Field(ge=1.0, default=2.2)
    surge_start_min: float = Field(ge=0.0, default=150.0)
    surge_duration_min: float = Field(ge=0.0, default=60.0)
    surge_zones: list[str] = Field(default_factory=lambda: ["Z01", "Z06", "Z14"])
    closure_count: int = Field(ge=0, default=2)
    closure_start_min: float = Field(ge=0.0, default=120.0)
    closure_duration_min: float = Field(ge=0.0, default=90.0)
    fleet_size: int = Field(ge=1, default=16)
    unit_capacity_per_epoch: float = Field(gt=0.0, default=6.0)


class ProfilePreset(BaseModel):
    """Historical calibration override profile (e.g., michaung_2023 or flood_2015)."""

    peak_intensity_mm_hr: float = Field(gt=0.0)
    north_central_boost: float = Field(gt=0.0, default=1.0)
    south_boost: float = Field(gt=0.0, default=1.0)
    surge_zones: list[str] = Field(default_factory=list)


class SimConfig(BaseModel):
    """Top-level configuration for a discrete-event flood simulation."""

    seed: int = 42
    is_synthetic: bool = True
    geo_processed_dir: Path = Path("data/processed")
    profile_name: str = "michaung_2023"
    horizon_min: float = Field(gt=0.0, default=360.0)
    tick_min: float = Field(gt=0.0, default=5.0)
    epoch_min: float = Field(gt=0.0, default=15.0)
    rainfall: RainfallConfig = Field(default_factory=RainfallConfig)
    demand: DemandConfig = Field(default_factory=DemandConfig)
    roads: RoadDynamicsConfig = Field(default_factory=RoadDynamicsConfig)
    zone_connectivity: dict[str, float] = Field(default_factory=dict)
    knobs: ScenarioKnobs = Field(default_factory=ScenarioKnobs)
    profiles: dict[str, ProfilePreset] = Field(default_factory=dict)


def load_sim_config(path: Path = Path("configs/sim/default.yaml")) -> SimConfig:
    """Load and validate simulator configuration from YAML, applying active profile preset."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = SimConfig.model_validate(raw)
    if cfg.profile_name in cfg.profiles:
        preset = cfg.profiles[cfg.profile_name]
        cfg.rainfall.peak_intensity_mm_hr = preset.peak_intensity_mm_hr
        if preset.surge_zones:
            cfg.knobs.surge_zones = list(preset.surge_zones)
    return cfg
