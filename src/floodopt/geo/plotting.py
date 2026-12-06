"""Publication-grade geographic map visualizations for Phase 1."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import osmnx as ox


def plot_chennai_geography(
    zones_enriched: gpd.GeoDataFrame,
    depots_gdf: gpd.GeoDataFrame,
    waterways_gdf: gpd.GeoDataFrame,
    graph: nx.MultiDiGraph | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Render a 4-panel Phase 1 map figure (zones/depots, elevation, susceptibility, population)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        }
    )

    minx, miny, maxx, maxy = zones_enriched.total_bounds
    pad_x = (maxx - minx) * 0.06
    pad_y = (maxy - miny) * 0.04
    xlim = (float(minx - pad_x), float(maxx + pad_x))
    ylim = (float(miny - pad_y), float(maxy + pad_y))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 13.5), constrained_layout=True)
    ax_net, ax_elev, ax_susc, ax_pop = axes.flat

    # Panel A: Zones, major arterials, waterways, and candidate depots
    zones_enriched.plot(ax=ax_net, color="#f3f5f7", edgecolor="#475569", linewidth=0.9, zorder=1)
    if graph is not None:
        edges_gdf = ox.graph_to_gdfs(graph, nodes=False, edges=True)
        if "highway" in edges_gdf.columns:
            major_mask = (
                edges_gdf["highway"]
                .astype(str)
                .str.contains("motorway|trunk|primary|secondary", regex=True)
            )
            edges_gdf[major_mask].plot(
                ax=ax_net, color="#94a3b8", linewidth=0.45, alpha=0.6, zorder=2
            )
    if not waterways_gdf.empty:
        waterways_gdf.plot(ax=ax_net, color="#0284c7", linewidth=1.2, alpha=0.85, zorder=3)

    depots_gdf.plot(
        ax=ax_net,
        color="#d97706",
        edgecolor="#1e293b",
        markersize=85,
        marker="^",
        zorder=5,
        label="Candidate Rescue Depots",
    )
    for _, row in zones_enriched.iterrows():
        ax_net.annotate(
            str(row["zone_id"]),
            xy=(float(row["centroid_lon"]), float(row["centroid_lat"])),
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#334155",
            zorder=4,
        )
    for _, row in depots_gdf.iterrows():
        ax_net.annotate(
            str(row["depot_id"]),
            xy=(float(row["lon"]), float(row["lat"])),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#92400e",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#d97706", "alpha": 0.85},
            zorder=6,
        )
    ax_net.set_title("(a) GCC Zones, Road Arterials, Waterways & Depots")
    ax_net.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Mean elevation (colorblind-safe cividis)
    zones_enriched.plot(
        column="elev_mean_m",
        ax=ax_elev,
        cmap="cividis",
        edgecolor="#334155",
        linewidth=0.8,
        legend=True,
        legend_kwds={"label": "Mean Elevation (m)", "shrink": 0.72},
    )
    if not waterways_gdf.empty:
        waterways_gdf.plot(ax=ax_elev, color="#38bdf8", linewidth=0.95, alpha=0.8)
    ax_elev.set_title("(b) Copernicus GLO-30 Mean Elevation & Waterways")

    # Panel C: Composite flood susceptibility score
    zones_enriched.plot(
        column="susceptibility",
        ax=ax_susc,
        cmap="YlOrRd",
        edgecolor="#334155",
        linewidth=0.8,
        vmin=0.0,
        vmax=1.0,
        legend=True,
        legend_kwds={"label": "Flood Susceptibility [0-1]", "shrink": 0.72},
    )
    ax_susc.set_title("(c) Composite Flood Susceptibility Score")

    # Panel D: Population density (colorblind-safe viridis)
    zones_enriched.plot(
        column="pop_density_per_km2",
        ax=ax_pop,
        cmap="viridis",
        edgecolor="#1e293b",
        linewidth=0.8,
        legend=True,
        legend_kwds={"label": "Population Density (persons / km²)", "shrink": 0.72},
    )
    ax_pop.set_title("(d) WorldPop 2020 Population Density by Zone")

    for ax in axes.flat:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, linestyle=":", alpha=0.35)

    fig.suptitle(
        "Chennai Study Area: GCC Administrative Zones, Hazard Layer, Population & Depots",
        fontsize=12.5,
        fontweight="bold",
    )

    png_path = out_dir / "phase1_chennai_geography.png"
    pdf_path = out_dir / "phase1_chennai_geography.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path
