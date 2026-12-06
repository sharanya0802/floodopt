"""Unit and processed-artifact validation tests for `floodopt.geo`."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

from floodopt.geo.config import (
    DepotConfig,
    FloodBaselineConfig,
    GeoConfig,
    HazardConfig,
    HazardWeightsConfig,
    NetworkConfig,
    PathsConfig,
    SourcesConfig,
    load_geo_config,
)
from floodopt.geo.hazard import compute_zone_hazard
from floodopt.geo.network import annotate_graph_flood_baseline, compute_travel_time_matrices
from floodopt.geo.population import compute_zone_population
from floodopt.geo.zones import load_depots, load_zones


def _make_test_config(tmp_path: Path) -> GeoConfig:
    """Create a self-contained GeoConfig pointing to temporary directories."""
    return GeoConfig(
        seed=42,
        place_name="Test City",
        crs_geographic="EPSG:4326",
        crs_projected="EPSG:32644",
        bbox=(80.10, 13.00, 80.20, 13.10),
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            processed_dir=tmp_path / "processed",
            figure_dir=tmp_path / "figures",
        ),
        sources=SourcesConfig(
            zones_url="https://example.com/zones.geojson",
            wards_url="https://example.com/wards.geojson",
            dem_urls=[],
            worldpop_url="https://example.com/worldpop.tif",
        ),
        depots=[
            DepotConfig(
                depot_id="D1",
                name="Hub 1",
                region="North",
                lat=13.02,
                lon=80.12,
                capacity_units=2,
            )
        ],
        hazard=HazardConfig(
            low_lying_threshold_m=5.0,
            very_low_lying_threshold_m=3.0,
            waterway_decay_m=1500.0,
            weights=HazardWeightsConfig(
                very_low_lying_frac=0.35,
                low_lying_frac=0.25,
                inverse_elevation=0.20,
                waterway_proximity=0.20,
            ),
        ),
        network=NetworkConfig(
            network_type="drive",
            fallback_speed_kph={"default": 20.0},
            flood_baseline=FloodBaselineConfig(
                edge_close_elevation_m=2.2,
                max_waterway_close_dist_m=300.0,
                speed_penalty_factor=2.5,
            ),
        ),
    )


def _write_synthetic_geotiff(path: Path, array: np.ndarray, nodata: float = -9999.0) -> None:
    """Write a single-band float32 GeoTIFF over [80.10..80.20, 13.00..13.10]."""
    height, width = array.shape
    pixel_w = 0.10 / width
    pixel_h = 0.10 / height
    transform = from_origin(80.10, 13.10, pixel_w, pixel_h)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array.astype(np.float32), 1)


def test_load_zones_and_depots(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    z1 = Polygon([(80.10, 13.00), (80.15, 13.00), (80.15, 13.10), (80.10, 13.10)])
    z2 = Polygon([(80.15, 13.00), (80.20, 13.00), (80.20, 13.10), (80.15, 13.10)])
    raw_gdf = gpd.GeoDataFrame(
        {"Zone_No": [2, 1], "Zone_Name": ["Zone Two", "Zone One"], "geometry": [z2, z1]},
        crs="EPSG:4326",
    )
    zones_file = tmp_path / "zones.geojson"
    raw_gdf.to_file(zones_file, driver="GeoJSON")

    loaded = load_zones(zones_file, cfg)
    assert list(loaded["zone_id"]) == ["Z01", "Z02"]
    assert (loaded["area_km2"] > 40.0).all()
    assert loaded["centroid_lon"].between(80.10, 80.20).all()

    depots = load_depots(cfg)
    assert len(depots) == 1
    assert depots.iloc[0]["depot_id"] == "D1"


def test_hazard_and_population_synthetic(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    z1 = Polygon([(80.10, 13.00), (80.15, 13.00), (80.15, 13.10), (80.10, 13.10)])
    z2 = Polygon([(80.15, 13.00), (80.20, 13.00), (80.20, 13.10), (80.15, 13.10)])
    zones_file = tmp_path / "zones.geojson"
    gpd.GeoDataFrame(
        {"Zone_No": [1, 2], "Zone_Name": ["LowZone", "HighZone"], "geometry": [z1, z2]},
        crs="EPSG:4326",
    ).to_file(zones_file, driver="GeoJSON")
    zones = load_zones(zones_file, cfg)

    # Left half (Z01) elevation = 1.5m (very low), Right half (Z02) elevation = 15.0m (high)
    dem = np.zeros((20, 20), dtype=np.float32)
    dem[:, :10] = 1.5
    dem[:, 10:] = 15.0
    dem_path = tmp_path / "dem.tif"
    _write_synthetic_geotiff(dem_path, dem)

    # Waterway running right through Z01
    waterways = gpd.GeoDataFrame(
        {"name": ["Test Canal"], "waterway": ["canal"]},
        geometry=[LineString([(80.125, 13.00), (80.125, 13.10)])],
        crs="EPSG:4326",
    )

    hazard_df = compute_zone_hazard(zones, dem_path, waterways, cfg)
    assert set(hazard_df["zone_id"]) == {"Z01", "Z02"}
    z1_susc = float(hazard_df.loc[hazard_df["zone_id"] == "Z01", "susceptibility"].iloc[0])
    z2_susc = float(hazard_df.loc[hazard_df["zone_id"] == "Z02", "susceptibility"].iloc[0])
    assert 0.0 <= z2_susc < z1_susc <= 1.0

    # Population raster: 100 people per pixel in Z01, 200 in Z02, plus negative nodata guard
    pop = np.zeros((10, 10), dtype=np.float32)
    pop[:, :5] = 100.0
    pop[:, 5:] = 200.0
    pop[0, 0] = -9999.0
    pop_path = tmp_path / "pop.tif"
    _write_synthetic_geotiff(pop_path, pop, nodata=-9999.0)

    pop_df = compute_zone_population(zones, pop_path)
    z1_pop = float(pop_df.loc[pop_df["zone_id"] == "Z01", "population"].iloc[0])
    z2_pop = float(pop_df.loc[pop_df["zone_id"] == "Z02", "population"].iloc[0])
    assert z1_pop > 0.0
    assert z2_pop > z1_pop


def test_network_travel_times_and_closures(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    z1 = Polygon([(80.10, 13.00), (80.15, 13.00), (80.15, 13.10), (80.10, 13.10)])
    z2 = Polygon([(80.15, 13.00), (80.20, 13.00), (80.20, 13.10), (80.15, 13.10)])
    zones_file = tmp_path / "zones.geojson"
    gpd.GeoDataFrame(
        {"Zone_No": [1, 2], "Zone_Name": ["Z1", "Z2"], "geometry": [z1, z2]},
        crs="EPSG:4326",
    ).to_file(zones_file, driver="GeoJSON")
    zones = load_zones(zones_file, cfg)
    depots = load_depots(cfg)

    # 3-node graph: depot near node 1 (Z01 centroid), detour via node 3 to node 2 (Z02 centroid)
    g = nx.MultiDiGraph(crs="EPSG:4326")
    g.add_node(1, x=80.125, y=13.05)
    g.add_node(2, x=80.175, y=13.05)
    g.add_node(3, x=80.150, y=13.08)

    # Direct fast edge 1 <-> 2 (will be flooded/closed), detour 1 <-> 3 <-> 2 (high ground)
    edges = [
        (1, 2, 60.0),
        (2, 1, 60.0),
        (1, 3, 180.0),
        (3, 1, 180.0),
        (3, 2, 180.0),
        (2, 3, 180.0),
    ]
    for u, v, tt in edges:
        g.add_edge(u, v, key=0, travel_time=tt, length=1000.0)

    # Elevation: 1 and 2 at 1.5m (close if near waterway), 3 at 10m
    dem = np.full((10, 10), 1.5, dtype=np.float32)
    dem[:3, :] = 10.0  # northern strip (y ~ 13.07..13.10, covering node 3) is high ground
    dem_path = tmp_path / "dem.tif"
    _write_synthetic_geotiff(dem_path, dem)

    # Waterway only near southern strip (y = 13.05)
    waterways = gpd.GeoDataFrame(
        {"name": ["River"], "waterway": ["river"]},
        geometry=[LineString([(80.10, 13.05), (80.20, 13.05)])],
        crs="EPSG:4326",
    )

    annotated = annotate_graph_flood_baseline(g, dem_path, waterways, cfg)
    assert annotated[1][2][0]["flood_closed"] is True
    assert annotated[1][3][0]["flood_closed"] is False

    mats = compute_travel_time_matrices(annotated, zones, depots)
    norm_zz = mats["zone_to_zone_normal_min"]
    flood_zz = mats["zone_to_zone_flooded_min"]

    assert norm_zz.shape == (2, 2)
    assert mats["depot_to_zone_normal_min"].shape == (1, 2)
    assert np.isclose(norm_zz.loc["Z01", "Z02"], 1.0)  # 60s = 1 min
    assert flood_zz.loc["Z01", "Z02"] > norm_zz.loc["Z01", "Z02"]  # forced onto detour


@pytest.mark.skipif(
    not Path("data/processed/zones.parquet").exists(),
    reason="Processed Chennai geo artifacts not generated yet",
)
def test_processed_chennai_artifacts() -> None:
    cfg = load_geo_config(Path("configs/geo/chennai.yaml"))
    zones_df = pd.read_parquet(cfg.paths.processed_dir / "zones.parquet")
    depots_df = pd.read_parquet(cfg.paths.processed_dir / "depots.parquet")
    norm_dz = pd.read_parquet(cfg.paths.processed_dir / "depot_to_zone_normal_min.parquet")
    flood_dz = pd.read_parquet(cfg.paths.processed_dir / "depot_to_zone_flooded_min.parquet")

    assert len(zones_df) == 15
    assert len(depots_df) == 6
    assert 350.0 <= float(zones_df["area_km2"].sum()) <= 500.0
    assert 4_000_000.0 <= float(zones_df["population"].sum()) <= 12_000_000.0
    assert zones_df["susceptibility"].between(0.0, 1.0).all()
    assert norm_dz.shape == (6, 15)
    assert np.isfinite(norm_dz.to_numpy()).all()
    assert (flood_dz.to_numpy() >= norm_dz.to_numpy() - 1e-9).all()
    assert (cfg.paths.figure_dir / "phase1_chennai_geography.png").exists()
    assert (cfg.paths.figure_dir / "phase1_chennai_geography.pdf").exists()
