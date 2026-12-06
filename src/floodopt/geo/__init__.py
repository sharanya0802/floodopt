"""Geographic foundation for Chennai flood-response optimization."""

from floodopt.geo.config import GeoConfig, load_geo_config
from floodopt.geo.hazard import compute_zone_hazard
from floodopt.geo.network import (
    compute_travel_time_matrices,
    load_or_build_road_graph,
    load_or_fetch_waterways,
)
from floodopt.geo.population import compute_zone_population
from floodopt.geo.zones import load_depots, load_wards, load_zones

__all__ = [
    "GeoConfig",
    "compute_travel_time_matrices",
    "compute_zone_hazard",
    "compute_zone_population",
    "load_depots",
    "load_geo_config",
    "load_or_build_road_graph",
    "load_or_fetch_waterways",
    "load_wards",
    "load_zones",
]
