"""Road network loading, flood edge annotation, and travel-time matrix computation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
import structlog
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.ops import unary_union

from floodopt.geo.config import GeoConfig
from floodopt.geo.fetch import fetch_osm_layers

logger = structlog.get_logger(__name__)


def load_or_fetch_waterways(cfg: GeoConfig, force_fetch: bool = False) -> gpd.GeoDataFrame:
    """Load cached OSM waterways GeoJSON, fetching if missing."""
    _, water_path = fetch_osm_layers(cfg, force=force_fetch)
    gdf = gpd.read_file(water_path)
    return gdf.set_crs(cfg.crs_geographic) if gdf.crs is None else gdf.to_crs(cfg.crs_geographic)


def load_or_build_road_graph(cfg: GeoConfig, force_fetch: bool = False) -> nx.MultiDiGraph:
    """Load cached OSMnx road graph, extract largest SCC, and compute base travel times."""
    graph_path, _ = fetch_osm_layers(cfg, force=force_fetch)
    logger.info("loading_road_graph", path=str(graph_path))
    graph = ox.load_graphml(graph_path)
    graph = ox.truncate.largest_component(graph, strongly=True)

    fallback = cfg.network.fallback_speed_kph.get("default", 20.0)
    hwy_speeds = {k: v for k, v in cfg.network.fallback_speed_kph.items() if k != "default"}
    graph = ox.routing.add_edge_speeds(graph, hwy_speeds=hwy_speeds, fallback=fallback)
    graph = ox.routing.add_edge_travel_times(graph)
    return graph


def annotate_graph_flood_baseline(
    graph: nx.MultiDiGraph,
    dem_path: Path,
    waterways_gdf: gpd.GeoDataFrame,
    cfg: GeoConfig,
) -> nx.MultiDiGraph:
    """Attach DEM elevation and baseline flooded travel times to graph edges."""
    g = graph.copy()
    edges = list(g.edges(keys=True, data=True))
    if not edges:
        return g

    mid_coords = [
        (
            0.5 * (float(g.nodes[u]["x"]) + float(g.nodes[v]["x"])),
            0.5 * (float(g.nodes[u]["y"]) + float(g.nodes[v]["y"])),
        )
        for u, v, _, _ in edges
    ]

    with rasterio.open(dem_path) as src:
        nodata = src.nodata
        sampled = list(src.sample(mid_coords))
        edge_elevs: list[float] = []
        for val_arr in sampled:
            val = float(val_arr[0])
            if not np.isfinite(val) or (nodata is not None and val == float(nodata)) or val < -50.0:
                val = 5.0
            edge_elevs.append(max(val, 0.0))

    if not waterways_gdf.empty:
        mids_gdf = gpd.GeoDataFrame(
            geometry=[Point(x, y) for x, y in mid_coords],
            crs=cfg.crs_geographic,
        ).to_crs(cfg.crs_projected)
        water_union = unary_union(waterways_gdf.to_crs(cfg.crs_projected).geometry.values)
        edge_wdists = [float(d) for d in mids_gdf.geometry.distance(water_union).to_numpy()]
    else:
        edge_wdists = [9999.0] * len(edges)

    fb = cfg.network.flood_baseline
    closed_count = 0
    for (_, _, _, data), elev_edge, wdist_edge in zip(edges, edge_elevs, edge_wdists, strict=True):
        base_tt = float(data.get("travel_time", 1.0))
        is_closed = bool(
            elev_edge <= fb.edge_close_elevation_m and wdist_edge <= fb.max_waterway_close_dist_m
        )
        risk = float(np.exp(-elev_edge / 5.0))
        data["elev_m"] = float(elev_edge)
        data["water_dist_m"] = float(wdist_edge)
        data["flood_closed"] = is_closed
        if is_closed:
            closed_count += 1
            data["flood_travel_time"] = float("inf")
        else:
            data["flood_travel_time"] = float(
                base_tt * (1.0 + (fb.speed_penalty_factor - 1.0) * risk)
            )

    logger.info(
        "annotated_flood_edges",
        total_edges=len(edges),
        closed_edges=closed_count,
        closed_pct=round(100.0 * closed_count / max(len(edges), 1), 2),
    )
    return g


def _nearest_nodes(
    graph: nx.MultiDiGraph,
    lons: list[float],
    lats: list[float],
    crs_geographic: str = "EPSG:4326",
    crs_projected: str = "EPSG:32644",
) -> list[Any]:
    """Snap lon/lat coordinates to nearest road graph nodes in projected meters."""
    node_ids = list(graph.nodes())
    node_lons = [float(graph.nodes[n]["x"]) for n in node_ids]
    node_lats = [float(graph.nodes[n]["y"]) for n in node_ids]

    transformer = Transformer.from_crs(crs_geographic, crs_projected, always_xy=True)
    nx_m, ny_m = transformer.transform(node_lons, node_lats)
    px_m, py_m = transformer.transform(lons, lats)

    tree = cKDTree(np.column_stack([nx_m, ny_m]))
    _, indices = tree.query(np.column_stack([px_m, py_m]), k=1)
    return [node_ids[int(idx)] for idx in indices]


def _shortest_path_matrix_min(
    graph: nx.Graph,
    origin_nodes: list[Any],
    origin_ids: list[str],
    dest_nodes: list[Any],
    dest_ids: list[str],
    weight: str,
) -> pd.DataFrame:
    """Compute origin-by-destination shortest-path matrix in minutes."""
    matrix = np.full((len(origin_ids), len(dest_ids)), np.inf, dtype=float)
    for i, orig in enumerate(origin_nodes):
        lengths = nx.single_source_dijkstra_path_length(graph, orig, weight=weight)
        for j, dst in enumerate(dest_nodes):
            if dst in lengths:
                matrix[i, j] = float(lengths[dst]) / 60.0
    return pd.DataFrame(matrix, index=origin_ids, columns=dest_ids)


def compute_travel_time_matrices(
    graph: nx.MultiDiGraph,
    zones_gdf: gpd.GeoDataFrame,
    depots_gdf: gpd.GeoDataFrame,
) -> dict[str, pd.DataFrame]:
    """Compute depot-to-zone and zone-to-zone travel-time matrices (normal and flooded).

    Returns a dictionary with keys:
    - `depot_to_zone_normal_min`
    - `depot_to_zone_flooded_min`
    - `zone_to_zone_normal_min`
    - `zone_to_zone_flooded_min`
    """
    zone_ids = [str(z) for z in zones_gdf["zone_id"].tolist()]
    zone_lons = [float(x) for x in zones_gdf["centroid_lon"].tolist()]
    zone_lats = [float(y) for y in zones_gdf["centroid_lat"].tolist()]
    zone_nodes = _nearest_nodes(graph, zone_lons, zone_lats)

    depot_ids = [str(d) for d in depots_gdf["depot_id"].tolist()]
    depot_lons = [float(x) for x in depots_gdf["lon"].tolist()]
    depot_lats = [float(y) for y in depots_gdf["lat"].tolist()]
    depot_nodes = _nearest_nodes(graph, depot_lons, depot_lats)

    # Normal DiGraph (min parallel edge travel_time)
    g_normal = ox.convert.to_digraph(graph, weight="travel_time")

    # Flooded DiGraph excluding closed edges
    g_flood_multi = graph.copy()
    closed_edges = [
        (u, v, k)
        for u, v, k, d in g_flood_multi.edges(keys=True, data=True)
        if bool(d.get("flood_closed", False))
    ]
    g_flood_multi.remove_edges_from(closed_edges)
    g_flood = ox.convert.to_digraph(g_flood_multi, weight="flood_travel_time")

    return {
        "depot_to_zone_normal_min": _shortest_path_matrix_min(
            g_normal, depot_nodes, depot_ids, zone_nodes, zone_ids, weight="travel_time"
        ),
        "depot_to_zone_flooded_min": _shortest_path_matrix_min(
            g_flood, depot_nodes, depot_ids, zone_nodes, zone_ids, weight="flood_travel_time"
        ),
        "zone_to_zone_normal_min": _shortest_path_matrix_min(
            g_normal, zone_nodes, zone_ids, zone_nodes, zone_ids, weight="travel_time"
        ),
        "zone_to_zone_flooded_min": _shortest_path_matrix_min(
            g_flood, zone_nodes, zone_ids, zone_nodes, zone_ids, weight="flood_travel_time"
        ),
    }
