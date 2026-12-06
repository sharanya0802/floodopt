"""Zone, ward, and depot geometry loading and normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from floodopt.geo.config import GeoConfig

# Official 15 GCC Zone names (Zone 1..15) for fallback normalization
GCC_ZONE_NAMES: dict[int, str] = {
    1: "Thiruvottiyur",
    2: "Manali",
    3: "Madhavaram",
    4: "Tondiarpet",
    5: "Royapuram",
    6: "Thiru-Vi-Ka Nagar",
    7: "Ambattur",
    8: "Anna Nagar",
    9: "Teynampet",
    10: "Kodambakkam",
    11: "Valasaravakkam",
    12: "Alandur",
    13: "Adyar",
    14: "Perungudi",
    15: "Sholinganallur",
}

_ROMAN_TO_INT: dict[str, int] = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
}


def _extract_zone_number(row: pd.Series[Any]) -> int | None:
    """Extract numeric GCC zone number (1..15) from heterogeneous GeoJSON attributes."""
    candidate_cols = [
        "zone_no",
        "Zone_No",
        "ZONE_NO",
        "zone_id",
        "Zone_ID",
        "ZONE_ID",
        "Zone",
        "zone",
        "Zone Name",
        "Name",
        "name",
        "ZONE_NAME",
        "Zone_Name",
    ]
    for col in candidate_cols:
        if col in row.index and pd.notna(row[col]):
            val = str(row[col]).strip()
            if val in ("", "-", "NA", "N/A"):
                continue
            if val.upper() in _ROMAN_TO_INT:
                return _ROMAN_TO_INT[val.upper()]
            if val.isdigit():
                num = int(val)
                if 1 <= num <= 15:
                    return num
            match = re.search(r"\b(\d{1,2})\b", val)
            if match:
                num = int(match.group(1))
                if 1 <= num <= 15:
                    return num
    # Try matching official zone name
    for col in candidate_cols:
        if col in row.index and pd.notna(row[col]):
            val_lower = str(row[col]).strip().lower()
            for zno, zname in GCC_ZONE_NAMES.items():
                if zname.lower() in val_lower or val_lower in zname.lower():
                    return zno
    return None


def _extract_zone_name(row: pd.Series[Any], zone_num: int) -> str:
    """Extract readable zone name, preferring official GCC names over generic 'Zone N' labels."""
    if zone_num in GCC_ZONE_NAMES:
        return GCC_ZONE_NAMES[zone_num]
    for col in ["Zone_Name", "ZONE_NAME", "zone_name", "Zone Name", "Name", "name", "Zone", "zone"]:
        if col in row.index and pd.notna(row[col]):
            text = str(row[col]).strip()
            if text and not text.isdigit() and not re.fullmatch(r"zone\s*\d+", text, re.I):
                return text
    return f"Zone {zone_num}"


def load_zones(zones_path: Path, cfg: GeoConfig) -> gpd.GeoDataFrame:
    """Load GCC zone boundaries, filter non-GCC enclaves, and compute areas/centroids."""
    gdf = gpd.read_file(zones_path)
    if gdf.empty:
        raise ValueError(f"Empty zones GeoJSON at {zones_path}")
    gdf = gdf.set_crs(cfg.crs_geographic) if gdf.crs is None else gdf.to_crs(cfg.crs_geographic)

    # Fix invalid geometries if any
    gdf["geometry"] = gdf["geometry"].make_valid()

    keep_indices: list[Any] = []
    zone_nums: list[int] = []
    zone_names: list[str] = []
    for idx, row in gdf.iterrows():
        znum = _extract_zone_number(row)
        if znum is None:
            # Skip non-GCC enclaves such as St. Thomas Mount Cantonment (Zone_No == '-')
            continue
        keep_indices.append(idx)
        zone_nums.append(znum)
        zone_names.append(_extract_zone_name(row, znum))

    if not keep_indices:
        raise ValueError(f"No valid GCC zones extracted from {zones_path}")

    gdf = gdf.loc[keep_indices].copy()
    gdf["zone_num"] = zone_nums
    gdf["zone_name"] = zone_names
    gdf["zone_id"] = [f"Z{n:02d}" for n in zone_nums]

    # Dissolve if a zone spans multiple raw features
    if gdf["zone_id"].duplicated().any():
        gdf = gdf.dissolve(by="zone_id", as_index=False, aggfunc="first")

    gdf = gdf.sort_values("zone_num").reset_index(drop=True)

    # Projected metrics in UTM 44N
    proj = gdf.to_crs(cfg.crs_projected)
    gdf["area_km2"] = proj.geometry.area / 1_000_000.0
    centroids_wgs84 = gpd.GeoSeries(proj.geometry.centroid, crs=cfg.crs_projected).to_crs(
        cfg.crs_geographic
    )
    gdf["centroid_lon"] = centroids_wgs84.x
    gdf["centroid_lat"] = centroids_wgs84.y

    cols = [
        "zone_id",
        "zone_num",
        "zone_name",
        "area_km2",
        "centroid_lon",
        "centroid_lat",
        "geometry",
    ]
    return gpd.GeoDataFrame(gdf[cols], geometry="geometry", crs=cfg.crs_geographic)


def load_wards(wards_path: Path, cfg: GeoConfig) -> gpd.GeoDataFrame:
    """Load GCC ward boundaries, filter non-GCC enclaves, and standardize CRS."""
    gdf = gpd.read_file(wards_path)
    if gdf.empty:
        raise ValueError(f"Empty wards GeoJSON at {wards_path}")
    gdf = gdf.set_crs(cfg.crs_geographic) if gdf.crs is None else gdf.to_crs(cfg.crs_geographic)
    if "Zone_No" in gdf.columns:
        gdf = gdf[gdf["Zone_No"].astype(str).str.strip() != "-"].copy()
    if "Ward_No" in gdf.columns:
        gdf = gdf[pd.to_numeric(gdf["Ward_No"], errors="coerce").fillna(0) > 0].copy()
    gdf["geometry"] = gdf["geometry"].make_valid()
    proj = gdf.to_crs(cfg.crs_projected)
    gdf["area_km2"] = proj.geometry.area / 1_000_000.0
    return gdf.reset_index(drop=True)


def load_depots(cfg: GeoConfig) -> gpd.GeoDataFrame:
    """Create a GeoDataFrame of candidate rescue depots from configuration."""
    records = [
        {
            "depot_id": d.depot_id,
            "name": d.name,
            "region": d.region,
            "lat": d.lat,
            "lon": d.lon,
            "capacity_units": d.capacity_units,
            "geometry": Point(d.lon, d.lat),
        }
        for d in cfg.depots
    ]
    return gpd.GeoDataFrame(records, geometry="geometry", crs=cfg.crs_geographic)
