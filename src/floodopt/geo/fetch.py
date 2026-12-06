"""Download and cache open geographic datasets for Chennai."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import osmnx as ox
import rasterio
import requests
import structlog
from rasterio.mask import mask
from rasterio.merge import merge
from shapely.geometry import box

from floodopt.geo.config import GeoConfig

logger = structlog.get_logger(__name__)

_HTTP_TIMEOUT_S = 120


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download a file to `dest` if not already cached."""
    if dest.exists() and not force:
        logger.info("cache_hit", path=str(dest))
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading", url=url, dest=str(dest))
    resp = requests.get(url, timeout=_HTTP_TIMEOUT_S, stream=True)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_boundaries(cfg: GeoConfig, force: bool = False) -> tuple[Path, Path]:
    """Fetch GCC Zones and Wards GeoJSON files from DataMeet."""
    zones_path = _download_file(cfg.sources.zones_url, cfg.paths.raw_dir / "Zones.geojson", force)
    wards_path = _download_file(cfg.sources.wards_url, cfg.paths.raw_dir / "Wards.geojson", force)
    return zones_path, wards_path


def fetch_dem_crop(cfg: GeoConfig, force: bool = False) -> Path:
    """Fetch Copernicus GLO-30 DEM tiles and clip/mosaic to the Chennai bounding box."""
    out_path = cfg.paths.raw_dir / "chennai_dem_30m.tif"
    if out_path.exists() and not force:
        logger.info("cache_hit", path=str(out_path))
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bbox_geom = box(*cfg.bbox)
    minx, miny, maxx, maxy = cfg.bbox

    # Read clipped windows directly from remote COGs via /vsicurl/
    clipped_paths: list[Path] = []
    for idx, url in enumerate(cfg.sources.dem_urls):
        vsicurl_url = f"/vsicurl/{url}"
        logger.info("reading_remote_dem_cog", url=url)
        with rasterio.open(vsicurl_url) as src:
            tile_box = box(*src.bounds)
            if not tile_box.intersects(bbox_geom):
                continue
            inter = tile_box.intersection(bbox_geom)
            out_img, out_transform = mask(src, [inter], crop=True)
            meta = src.meta.copy()
            meta.update(
                {
                    "driver": "GTiff",
                    "height": out_img.shape[1],
                    "width": out_img.shape[2],
                    "transform": out_transform,
                    "compress": "deflate",
                }
            )
            part_path = cfg.paths.raw_dir / f"_dem_part_{idx}.tif"
            with rasterio.open(part_path, "w", **meta) as dst:
                dst.write(out_img)
            clipped_paths.append(part_path)

    if not clipped_paths:
        raise RuntimeError(f"No DEM tiles intersected bbox {(minx, miny, maxx, maxy)}")

    datasets = [rasterio.open(p) for p in clipped_paths]
    try:
        mosaic, mosaic_transform = merge(datasets)
        meta = datasets[0].meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": mosaic_transform,
                "compress": "deflate",
            }
        )
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(mosaic)
    finally:
        for ds in datasets:
            ds.close()
        for p in clipped_paths:
            p.unlink(missing_ok=True)

    logger.info("saved_dem_crop", path=str(out_path))
    return out_path


def fetch_worldpop_crop(cfg: GeoConfig, force: bool = False) -> Path:
    """Download WorldPop India 1km raster and clip to the Chennai bounding box."""
    out_path = cfg.paths.raw_dir / "chennai_worldpop_1km.tif"
    if out_path.exists() and not force:
        logger.info("cache_hit", path=str(out_path))
        return out_path

    raw_full = _download_file(
        cfg.sources.worldpop_url,
        cfg.paths.raw_dir / "_ind_ppp_2020_1km_Aggregated.tif",
        force=force,
    )
    # Pad bbox slightly so edge cells touching GCC boundaries are fully included
    minx, miny, maxx, maxy = cfg.bbox
    padded_box = box(minx - 0.05, miny - 0.05, maxx + 0.05, maxy + 0.05)

    with rasterio.open(raw_full) as src:
        out_img, out_transform = mask(src, [padded_box], crop=True)
        meta = src.meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": out_img.shape[1],
                "width": out_img.shape[2],
                "transform": out_transform,
                "compress": "deflate",
            }
        )
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(out_img)

    raw_full.unlink(missing_ok=True)
    logger.info("saved_worldpop_crop", path=str(out_path))
    return out_path


def fetch_osm_layers(cfg: GeoConfig, force: bool = False) -> tuple[Path, Path]:
    """Fetch Chennai drivable road graph and major waterways from OpenStreetMap."""
    graph_path = cfg.paths.raw_dir / "chennai_drive.graphml"
    water_path = cfg.paths.raw_dir / "chennai_waterways.geojson"
    cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)

    minx, miny, maxx, maxy = cfg.bbox
    if not graph_path.exists() or force:
        logger.info("fetching_osm_road_graph", bbox=cfg.bbox, network_type=cfg.network.network_type)
        ox.settings.use_cache = True
        ox.settings.cache_folder = str(cfg.paths.raw_dir / "osmnx_cache")
        graph = ox.graph_from_bbox(
            bbox=(minx, miny, maxx, maxy),
            network_type=cfg.network.network_type,
            simplify=True,
        )
        ox.save_graphml(graph, filepath=graph_path)
        logger.info(
            "saved_road_graph",
            path=str(graph_path),
            nodes=graph.number_of_nodes(),
            edges=graph.number_of_edges(),
        )
    else:
        logger.info("cache_hit", path=str(graph_path))

    if not water_path.exists() or force:
        import time

        logger.info("fetching_osm_waterways", bbox=cfg.bbox)
        tags: dict[str, bool | str | list[str]] = {"waterway": ["river", "canal"]}
        ox.settings.requests_timeout = 180
        gdf = None
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                gdf = ox.features_from_bbox(bbox=(minx, miny, maxx, maxy), tags=tags)
                break
            except Exception as exc:
                last_err = exc
                logger.warning("overpass_waterways_retry", attempt=attempt + 1, error=str(exc))
                time.sleep(5 * (attempt + 1))
        if gdf is None:
            raise RuntimeError("Failed to fetch OSM waterways from Overpass") from last_err
        if not gdf.empty:
            gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
            keep_cols = [c for c in ["name", "waterway", "geometry"] if c in gdf.columns]
            gdf = gdf[keep_cols].reset_index(drop=True)
        else:
            gdf = gpd.GeoDataFrame(columns=["name", "waterway", "geometry"], crs=cfg.crs_geographic)
        gdf.to_file(water_path, driver="GeoJSON")
        logger.info("saved_waterways", path=str(water_path), count=len(gdf))
    else:
        logger.info("cache_hit", path=str(water_path))

    return graph_path, water_path


def fetch_all(cfg: GeoConfig, force: bool = False) -> None:
    """Download and cache all raw Phase 1 geographic datasets."""
    fetch_boundaries(cfg, force=force)
    fetch_dem_crop(cfg, force=force)
    fetch_worldpop_crop(cfg, force=force)
    fetch_osm_layers(cfg, force=force)


def main() -> None:
    """CLI entrypoint for fetching raw Phase 1 geographic datasets."""
    import argparse

    from floodopt.geo.config import load_geo_config

    parser = argparse.ArgumentParser(description="Fetch raw open Chennai geographic datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/geo/chennai.yaml"),
        help="Path to geo YAML config.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download cached raw datasets.")
    args = parser.parse_args()
    cfg = load_geo_config(args.config)
    fetch_all(cfg, force=args.force)


if __name__ == "__main__":
    main()
