"""Rainfall hyetograph, flood-depth accumulation, and dynamic road closure simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from floodopt.sim.config import SimConfig


def _zone_distance_matrix_km(zones_df: pd.DataFrame) -> np.ndarray:
    """Compute approximate pairwise centroid distance matrix in kilometers."""
    lats = zones_df["centroid_lat"].to_numpy(dtype=float)
    lons = zones_df["centroid_lon"].to_numpy(dtype=float)
    lat_km = (lats[:, None] - lats[None, :]) * 111.0
    mean_lat_rad = np.deg2rad(float(np.mean(lats)))
    lon_km = (lons[:, None] - lons[None, :]) * 111.32 * np.cos(mean_lat_rad)
    return np.asarray(np.sqrt(lat_km**2 + lon_km**2), dtype=float)


def _spatial_cholesky(dist_km: np.ndarray, corr_length_km: float) -> np.ndarray:
    """Compute Cholesky factor of exponential spatial correlation kernel."""
    corr = np.exp(-dist_km / max(corr_length_km, 0.1))
    corr += np.eye(len(dist_km)) * 1e-6
    return np.linalg.cholesky(corr)


def _regional_boost(zones_df: pd.DataFrame, cfg: SimConfig) -> np.ndarray:
    """Apply calibrated regional rainfall/inundation multipliers (e.g., 2015 vs. 2023)."""
    boosts = np.ones(len(zones_df), dtype=float)
    if cfg.profile_name not in cfg.profiles:
        return boosts
    preset = cfg.profiles[cfg.profile_name]
    for i, znum in enumerate(zones_df["zone_num"].tolist()):
        if int(znum) <= 10:
            boosts[i] = preset.north_central_boost
        else:
            boosts[i] = preset.south_boost
    return boosts


def simulate_rainfall_and_depth(
    zones_df: pd.DataFrame,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate spatially correlated rainfall (mm/hr) and flood depth (m) per zone and tick.

    Returns:
        tick_times_min: 1D array of tick timestamps in minutes.
        rainfall_mm_hr: Array of shape `(n_zones, n_ticks)`.
        flood_depth_m: Array of shape `(n_zones, n_ticks)`.
    """
    n_zones = len(zones_df)
    n_ticks = int(round(cfg.horizon_min / cfg.tick_min))
    tick_times_min = np.arange(n_ticks, dtype=float) * cfg.tick_min

    rc = cfg.rainfall
    # Dual-peak Gaussian storm hyetograph
    g1 = np.exp(-0.5 * ((tick_times_min - rc.peak1_center_min) / rc.peak1_width_min) ** 2)
    g2 = 0.85 * np.exp(-0.5 * ((tick_times_min - rc.peak2_center_min) / rc.peak2_width_min) ** 2)
    hyetograph = rc.baseline_intensity_mm_hr + rc.peak_intensity_mm_hr * np.maximum(g1, g2)

    dist_km = _zone_distance_matrix_km(zones_df)
    chol = _spatial_cholesky(dist_km, rc.spatial_corr_length_km)
    reg_boost = _regional_boost(zones_df, cfg)

    # AR(1) spatially correlated multiplicative rainfall noise
    rainfall = np.zeros((n_zones, n_ticks), dtype=float)
    state_noise = np.zeros(n_zones, dtype=float)
    rho = 0.82
    innov_scale = np.sqrt(1.0 - rho**2) * rc.spatial_noise_std
    for t in range(n_ticks):
        z_indep = rng.standard_normal(n_zones)
        state_noise = rho * state_noise + innov_scale * (chol @ z_indep)
        mult = np.clip(np.exp(state_noise), 0.35, 2.2) * reg_boost
        rainfall[:, t] = np.maximum(0.0, hyetograph[t] * mult)

    # Flood depth dynamics: urban runoff concentration minus susceptibility-weighted drainage
    susceptibility = zones_df["susceptibility"].to_numpy(dtype=float)
    concentration_factor = (rc.runoff_coeff / 0.0028) * (0.75 + 2.15 * susceptibility)
    drain_per_tick = rc.drainage_rate_per_hr * (cfg.tick_min / 60.0)

    depth = np.zeros((n_zones, n_ticks), dtype=float)
    dt_hr = cfg.tick_min / 60.0
    for t in range(n_ticks):
        prev = depth[:, t - 1] if t > 0 else np.zeros(n_zones, dtype=float)
        # rainfall (mm/hr) * dt_hr * 0.001 -> meters of rain, amplified by local concentration
        inflow = rainfall[:, t] * dt_hr * 0.001 * concentration_factor
        # Higher susceptibility (low-lying) zones drain slower
        drain = drain_per_tick * (1.20 - 0.65 * susceptibility)
        depth[:, t] = np.maximum(0.0, prev + inflow - drain)

    return tick_times_min, rainfall, depth


def simulate_road_dynamics(
    zones_df: pd.DataFrame,
    depot_to_zone_base_min: np.ndarray,
    zone_to_zone_base_min: np.ndarray,
    flood_depth_m: np.ndarray,
    tick_times_min: np.ndarray,
    cfg: SimConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate dynamic road closures (with hysteresis) and travel-time matrices per epoch.

    Returns:
        epoch_times_min: 1D array of epoch start times in minutes.
        zone_closed_epoch: Boolean array `(n_zones, n_epochs)` indicating closed zone access.
        depot_to_zone_tt_min: Array `(n_epochs, n_depots, n_zones)` with `np.inf` on closed links.
        zone_to_zone_tt_min: Array `(n_epochs, n_zones, n_zones)` with `np.inf` on closed links.
    """
    n_zones = len(zones_df)
    n_depots = depot_to_zone_base_min.shape[0]
    n_epochs = int(round(cfg.horizon_min / cfg.epoch_min))
    epoch_times_min = np.arange(n_epochs, dtype=float) * cfg.epoch_min
    ticks_per_epoch = max(1, int(round(cfg.epoch_min / cfg.tick_min)))

    rd = cfg.roads
    knobs = cfg.knobs

    # Identify top-susceptibility zones eligible for scenario-injected corridor closures
    susc_order = np.argsort(-zones_df["susceptibility"].to_numpy(dtype=float))
    injected_zones = set(susc_order[: min(knobs.closure_count, n_zones)].tolist())

    zone_closed_epoch = np.zeros((n_zones, n_epochs), dtype=bool)
    depot_to_zone_tt = np.zeros((n_epochs, n_depots, n_zones), dtype=float)
    zone_to_zone_tt = np.zeros((n_epochs, n_zones, n_zones), dtype=float)

    prev_closed = np.zeros(n_zones, dtype=bool)
    for e in range(n_epochs):
        t0 = e * ticks_per_epoch
        t1 = min(flood_depth_m.shape[1], (e + 1) * ticks_per_epoch)
        epoch_depth = np.mean(flood_depth_m[:, t0:t1], axis=1)
        epoch_time = epoch_times_min[e]

        in_injected_window = (
            knobs.closure_start_min
            <= epoch_time
            < knobs.closure_start_min + knobs.closure_duration_min
        )

        closed_now = np.zeros(n_zones, dtype=bool)
        for z in range(n_zones):
            depth_closed = (
                epoch_depth[z] >= rd.closure_depth_m
                if not prev_closed[z]
                else epoch_depth[z] > rd.reopen_depth_m
            )
            shock_closed = in_injected_window and (z in injected_zones)
            closed_now[z] = bool(depth_closed or shock_closed)

        prev_closed = closed_now
        zone_closed_epoch[:, e] = closed_now

        # Travel time inflation increases monotonically with flood depth
        inflation = np.minimum(
            rd.max_travel_inflation,
            1.0 + rd.depth_inflation_alpha * (epoch_depth**rd.depth_inflation_beta),
        )

        # Depot-to-zone: destination zone inflation (plus mild 10% origin damping)
        dz_mat = depot_to_zone_base_min * inflation[None, :]
        dz_mat[:, closed_now] = np.inf
        depot_to_zone_tt[e] = dz_mat

        # Zone-to-zone: average inflation of origin & destination; closed if either is closed
        pair_inflation = 0.5 * (inflation[:, None] + inflation[None, :])
        zz_mat = zone_to_zone_base_min * pair_inflation
        for z in range(n_zones):
            if closed_now[z]:
                zz_mat[z, :] = np.inf
                zz_mat[:, z] = np.inf
            # Intra-zone relocation remains feasible (bounded local transit inside zone)
            zz_mat[z, z] = zone_to_zone_base_min[z, z] * inflation[z]
        zone_to_zone_tt[e] = zz_mat

    return epoch_times_min, zone_closed_epoch, depot_to_zone_tt, zone_to_zone_tt
