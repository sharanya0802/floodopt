"""Zone-level population aggregation from WorldPop raster."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask


def compute_zone_population(
    zones_gdf: gpd.GeoDataFrame,
    worldpop_path: Path,
) -> pd.DataFrame:
    """Aggregate WorldPop population counts to each GCC zone polygon.

    Uses fractional pixel-center containment (`all_touched=False`, falling back to
    `all_touched=True` if a zone is smaller than one pixel) and filters negative
    nodata values cleanly.
    """
    rows: list[dict[str, float | str]] = []
    with rasterio.open(worldpop_path) as src:
        data = src.read(1).astype(float)
        nodata = src.nodata
        valid = np.isfinite(data) & (data >= 0.0)
        if nodata is not None:
            valid &= data != float(nodata)

        zones_pop_crs = zones_gdf.to_crs(src.crs)
        for idx, row in zones_pop_crs.iterrows():
            zone_id = str(zones_gdf.loc[idx, "zone_id"])
            area_km2 = float(zones_gdf.loc[idx, "area_km2"])

            inside = ~geometry_mask(
                [row.geometry],
                out_shape=data.shape,
                transform=src.transform,
                invert=False,
                all_touched=False,
            )
            mask_valid = inside & valid
            if not np.any(mask_valid):
                inside = ~geometry_mask(
                    [row.geometry],
                    out_shape=data.shape,
                    transform=src.transform,
                    invert=False,
                    all_touched=True,
                )
                mask_valid = inside & valid

            pop = float(np.sum(data[mask_valid]))
            density = pop / max(area_km2, 1e-6)
            rows.append(
                {
                    "zone_id": zone_id,
                    "population": pop,
                    "pop_density_per_km2": density,
                }
            )

    return pd.DataFrame(rows)
