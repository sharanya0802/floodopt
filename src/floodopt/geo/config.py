"""Typed configuration schemas and loader for geographic data processing."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DepotConfig(BaseModel):
    """Candidate rescue depot location and capacity."""

    depot_id: str
    name: str
    region: str
    lat: float
    lon: float
    capacity_units: int = Field(ge=1)


class HazardWeightsConfig(BaseModel):
    """Weights for the composite zone flood susceptibility score."""

    very_low_lying_frac: float = Field(ge=0.0)
    low_lying_frac: float = Field(ge=0.0)
    inverse_elevation: float = Field(ge=0.0)
    waterway_proximity: float = Field(ge=0.0)


class HazardConfig(BaseModel):
    """Parameters governing DEM and waterway flood susceptibility scoring."""

    low_lying_threshold_m: float = 5.0
    very_low_lying_threshold_m: float = 3.0
    waterway_decay_m: float = Field(gt=0.0, default=1500.0)
    weights: HazardWeightsConfig


class FloodBaselineConfig(BaseModel):
    """Reference flood conditions for baseline flooded travel-time matrices."""

    edge_close_elevation_m: float = 2.2
    max_waterway_close_dist_m: float = 250.0
    speed_penalty_factor: float = Field(ge=1.0, default=2.5)


class NetworkConfig(BaseModel):
    """Road graph and travel-time estimation configuration."""

    network_type: str = "drive"
    fallback_speed_kph: dict[str, float]
    flood_baseline: FloodBaselineConfig


class SourcesConfig(BaseModel):
    """Open data source URLs."""

    zones_url: str
    wards_url: str
    dem_urls: list[str]
    worldpop_url: str


class PathsConfig(BaseModel):
    """Workspace-relative paths for geographic artifacts."""

    raw_dir: Path
    processed_dir: Path
    figure_dir: Path


class GeoConfig(BaseModel):
    """Top-level geographic configuration."""

    seed: int = 42
    place_name: str
    crs_geographic: str = "EPSG:4326"
    crs_projected: str = "EPSG:32644"
    bbox: tuple[float, float, float, float]
    paths: PathsConfig
    sources: SourcesConfig
    depots: list[DepotConfig]
    hazard: HazardConfig
    network: NetworkConfig


def load_geo_config(path: Path = Path("configs/geo/chennai.yaml")) -> GeoConfig:
    """Load and validate geographic configuration from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GeoConfig.model_validate(raw)
