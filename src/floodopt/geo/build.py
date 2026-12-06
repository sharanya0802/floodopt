"""End-to-end Phase 1 geographic data pipeline CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import structlog

from floodopt.geo.config import load_geo_config
from floodopt.geo.fetch import fetch_boundaries, fetch_dem_crop, fetch_worldpop_crop
from floodopt.geo.hazard import compute_zone_hazard
from floodopt.geo.network import (
    annotate_graph_flood_baseline,
    compute_travel_time_matrices,
    load_or_build_road_graph,
    load_or_fetch_waterways,
)
from floodopt.geo.plotting import plot_chennai_geography
from floodopt.geo.population import compute_zone_population
from floodopt.geo.zones import load_depots, load_wards, load_zones

logger = structlog.get_logger(__name__)


def build_geo_artifacts(
    config_path: Path, force_fetch: bool = False, skip_fetch: bool = False
) -> gpd.GeoDataFrame:
    """Fetch open Chennai datasets, compute geo features & matrices, and save artifacts."""
    cfg = load_geo_config(config_path)
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.figure_dir.mkdir(parents=True, exist_ok=True)

    if skip_fetch:
        zones_raw = cfg.paths.raw_dir / "Zones.geojson"
        wards_raw = cfg.paths.raw_dir / "Wards.geojson"
        dem_path = cfg.paths.raw_dir / "chennai_dem_30m.tif"
        worldpop_path = cfg.paths.raw_dir / "chennai_worldpop_1km.tif"
    else:
        zones_raw, wards_raw = fetch_boundaries(cfg, force=force_fetch)
        dem_path = fetch_dem_crop(cfg, force=force_fetch)
        worldpop_path = fetch_worldpop_crop(cfg, force=force_fetch)
    waterways_gdf = load_or_fetch_waterways(cfg, force_fetch=force_fetch and not skip_fetch)

    zones_gdf = load_zones(zones_raw, cfg)
    wards_gdf = load_wards(wards_raw, cfg)
    depots_gdf = load_depots(cfg)

    hazard_df = compute_zone_hazard(zones_gdf, dem_path, waterways_gdf, cfg)
    pop_df = compute_zone_population(zones_gdf, worldpop_path)

    zones_enriched = zones_gdf.merge(hazard_df, on="zone_id", how="left").merge(
        pop_df, on="zone_id", how="left"
    )
    zones_enriched = gpd.GeoDataFrame(zones_enriched, geometry="geometry", crs=cfg.crs_geographic)

    graph = load_or_build_road_graph(cfg, force_fetch=force_fetch)
    graph = annotate_graph_flood_baseline(graph, dem_path, waterways_gdf, cfg)
    matrices = compute_travel_time_matrices(graph, zones_enriched, depots_gdf)

    # Save processed vector & tabular outputs
    zones_enriched.to_file(cfg.paths.processed_dir / "zones.geojson", driver="GeoJSON")
    zones_enriched.drop(columns=["geometry"]).to_parquet(
        cfg.paths.processed_dir / "zones.parquet", index=False
    )
    wards_gdf.to_file(cfg.paths.processed_dir / "wards.geojson", driver="GeoJSON")
    depots_gdf.to_file(cfg.paths.processed_dir / "depots.geojson", driver="GeoJSON")
    depots_gdf.drop(columns=["geometry"]).to_parquet(
        cfg.paths.processed_dir / "depots.parquet", index=False
    )
    ox.save_graphml(graph, filepath=cfg.paths.processed_dir / "chennai_drive_annotated.graphml")

    for name, df in matrices.items():
        df.to_parquet(cfg.paths.processed_dir / f"{name}.parquet")

    png_path, pdf_path = plot_chennai_geography(
        zones_enriched, depots_gdf, waterways_gdf, graph, cfg.paths.figure_dir
    )
    logger.info(
        "phase1_geo_complete",
        zones=len(zones_enriched),
        wards=len(wards_gdf),
        depots=len(depots_gdf),
        total_population=int(zones_enriched["population"].sum()),
        figure_png=str(png_path),
        figure_pdf=str(pdf_path),
    )
    return zones_enriched


def main() -> None:
    """CLI entrypoint for building Phase 1 geographic artifacts."""
    parser = argparse.ArgumentParser(description="Build Phase 1 Chennai geographic layers.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/geo/chennai.yaml"),
        help="Path to geo YAML config.",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Re-download raw datasets even if cached.",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Build strictly from locally cached data/raw/ artifacts.",
    )
    args = parser.parse_args()
    build_geo_artifacts(args.config, force_fetch=args.force_fetch, skip_fetch=args.skip_fetch)


if __name__ == "__main__":
    main()
