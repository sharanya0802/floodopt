"""Elevation, waterway proximity, and flood susceptibility scoring per zone."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.ops import unary_union

from floodopt.geo.config import GeoConfig


def _minmax_normalize(series: pd.Series[float]) -> pd.Series[float]:
    """Normalize series to [0, 1]; return 0.5 if constant."""
    min_val = float(series.min())
    max_val = float(series.max())
    if np.isclose(max_val, min_val):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (series - min_val) / (max_val - min_val)


def compute_zone_hazard(
    zones_gdf: gpd.GeoDataFrame,
    dem_path: Path,
    waterways_gdf: gpd.GeoDataFrame,
    cfg: GeoConfig,
) -> pd.DataFrame:
    """Compute per-zone DEM elevation stats, waterway proximity, and susceptibility score.

    Susceptibility is a transparent weighted sum in [0, 1] combining:
    - fraction of DEM pixels below `very_low_lying_threshold_m` (default 3m),
    - fraction of DEM pixels below `low_lying_threshold_m` (default 5m),
    - normalized inverse mean elevation, and
    - exponential decay of distance to nearest mapped river/canal.
    """
    zones_proj = zones_gdf.to_crs(cfg.crs_projected)
    if waterways_gdf.empty:
        water_union = None
    else:
        water_proj = waterways_gdf.to_crs(cfg.crs_projected)
        water_union = unary_union(water_proj.geometry.values)

    rows: list[dict[str, float | str]] = []
    with rasterio.open(dem_path) as src:
        zones_dem_crs = zones_gdf.to_crs(src.crs)
        nodata = src.nodata
        for idx, row in zones_dem_crs.iterrows():
            zone_id = str(zones_gdf.loc[idx, "zone_id"])
            out_img, _ = mask(src, [row.geometry], crop=True, filled=True)
            vals = out_img[0].astype(float)
            valid_mask = np.isfinite(vals)
            if nodata is not None:
                valid_mask &= vals != float(nodata)
            # Filter sentinel ocean/nodata values below -50m
            valid_mask &= vals > -50.0
            valid_vals = vals[valid_mask]

            if valid_vals.size == 0:
                raise ValueError(f"No valid DEM pixels found inside zone {zone_id}")

            # Treat ocean/sub-sea artifacts carefully: clamp min elevation at 0m for land stats
            land_vals = np.maximum(valid_vals, 0.0)
            elev_mean = float(np.mean(land_vals))
            elev_min = float(np.min(land_vals))
            elev_p10 = float(np.percentile(land_vals, 10))
            low_lying_frac = float(np.mean(land_vals < cfg.hazard.low_lying_threshold_m))
            very_low_lying_frac = float(np.mean(land_vals < cfg.hazard.very_low_lying_threshold_m))

            if water_union is not None:
                # Distance from zone centroid and boundary; blend so coastal/canal adjacency shows
                centroid_dist = float(zones_proj.loc[idx].geometry.centroid.distance(water_union))
                boundary_dist = float(zones_proj.loc[idx].geometry.distance(water_union))
                water_dist_m = 0.5 * centroid_dist + 0.5 * boundary_dist
            else:
                water_dist_m = cfg.hazard.waterway_decay_m

            rows.append(
                {
                    "zone_id": zone_id,
                    "elev_mean_m": elev_mean,
                    "elev_min_m": elev_min,
                    "elev_p10_m": elev_p10,
                    "low_lying_frac": low_lying_frac,
                    "very_low_lying_frac": very_low_lying_frac,
                    "waterway_dist_m": water_dist_m,
                }
            )

    df = pd.DataFrame(rows)
    inv_elev = 1.0 - _minmax_normalize(df["elev_mean_m"])
    water_prox = np.exp(-df["waterway_dist_m"] / cfg.hazard.waterway_decay_m)

    w = cfg.hazard.weights
    total_w = w.very_low_lying_frac + w.low_lying_frac + w.inverse_elevation + w.waterway_proximity
    if total_w <= 0.0:
        raise ValueError("Hazard susceptibility weights must sum to > 0")

    raw_score = (
        w.very_low_lying_frac * df["very_low_lying_frac"]
        + w.low_lying_frac * df["low_lying_frac"]
        + w.inverse_elevation * inv_elev
        + w.waterway_proximity * water_prox
    ) / total_w

    df["waterway_prox_score"] = water_prox
    df["susceptibility"] = np.clip(raw_score, 0.0, 1.0)
    return df
