"""Non-homogeneous spatially correlated true rescue demand arrival process."""

from __future__ import annotations

import numpy as np
import pandas as pd

from floodopt.sim.config import SimConfig
from floodopt.sim.hazard_process import _spatial_cholesky, _zone_distance_matrix_km
from floodopt.sim.models import TrueIncident


def simulate_true_demand(
    zones_df: pd.DataFrame,
    flood_depth_m: np.ndarray,
    tick_times_min: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[TrueIncident]]:
    """Generate true rescue incidents, per-epoch demand totals, and urgency weights.

    True demand is never negative and responds monotonically to flood depth,
    population exposure, zone susceptibility, and configured surge windows.
    """
    n_zones, n_ticks = flood_depth_m.shape
    n_epochs = int(round(cfg.horizon_min / cfg.epoch_min))
    ticks_per_epoch = max(1, int(round(cfg.epoch_min / cfg.tick_min)))

    zone_ids = [str(z) for z in zones_df["zone_id"].tolist()]
    pop = zones_df["population"].to_numpy(dtype=float)
    pop_scale = (pop / max(float(np.mean(pop)), 1.0)) ** 0.65
    susc = zones_df["susceptibility"].to_numpy(dtype=float)
    vuln_scale = 0.5 + susc

    lats = zones_df["centroid_lat"].to_numpy(dtype=float)
    lons = zones_df["centroid_lon"].to_numpy(dtype=float)

    dist_km = _zone_distance_matrix_km(zones_df)
    chol = _spatial_cholesky(dist_km, cfg.rainfall.spatial_corr_length_km)

    dc = cfg.demand
    knobs = cfg.knobs
    surge_set = set(knobs.surge_zones)

    true_demand_epoch = np.zeros((n_zones, n_epochs), dtype=float)
    urgency_weighted_sum = np.zeros((n_zones, n_epochs), dtype=float)
    incidents: list[TrueIncident] = []
    inc_counter = 0

    for t in range(n_ticks):
        t_min = float(tick_times_min[t])
        epoch = min(n_epochs - 1, t // ticks_per_epoch)
        in_surge = knobs.surge_start_min <= t_min < knobs.surge_start_min + knobs.surge_duration_min

        spatial_eps = chol @ rng.standard_normal(n_zones) * dc.spatial_demand_corr_std
        spatial_mult = np.clip(np.exp(spatial_eps), 0.5, 2.0)

        excess_depth = np.maximum(0.0, flood_depth_m[:, t] - dc.depth_threshold_m)
        hazard_drive = excess_depth**dc.depth_exponent

        surge_vec = np.array(
            [knobs.surge_magnitude if (in_surge and zid in surge_set) else 1.0 for zid in zone_ids],
            dtype=float,
        )

        # Expected number of rescue requests per zone in this 5-minute tick
        lam = dc.base_rate_per_tick * hazard_drive * pop_scale * vuln_scale * surge_vec
        lam = np.maximum(0.0, lam * spatial_mult)

        counts = rng.poisson(lam)
        for z_idx, n_req in enumerate(counts.tolist()):
            if n_req <= 0:
                continue
            zid = zone_ids[z_idx]
            z_depth = float(flood_depth_m[z_idx, t])
            for _ in range(int(n_req)):
                inc_counter += 1
                ev_t = t_min + float(rng.uniform(0.0, cfg.tick_min))
                # Household/cluster size >= 1
                units = float(1 + rng.poisson(max(dc.demand_units_mean - 1.0, 0.2)))
                # Higher flood depth increases probability of high urgency (3)
                p_high = float(np.clip(0.15 + 0.65 * z_depth, 0.1, 0.75))
                p_med = 0.35
                p_low = max(0.05, 1.0 - p_high - p_med)
                probs = np.array([p_low, p_med, p_high], dtype=float)
                probs /= probs.sum()
                urgency = int(rng.choice([1, 2, 3], p=probs))

                # Small spatial offset around zone centroid (~600 m std)
                dlat = float(rng.normal(0.0, 0.0055))
                dlon = float(rng.normal(0.0, 0.0055))
                incidents.append(
                    TrueIncident(
                        incident_id=f"INC-{inc_counter:05d}",
                        zone_id=zid,
                        event_time_min=round(ev_t, 3),
                        epoch=epoch,
                        demand_units=units,
                        urgency=urgency,
                        lat=float(lats[z_idx] + dlat),
                        lon=float(lons[z_idx] + dlon),
                        is_surge=bool(in_surge and zid in surge_set),
                        is_synthetic=True,
                    )
                )
                true_demand_epoch[z_idx, epoch] += units
                urgency_weighted_sum[z_idx, epoch] += units * float(urgency)

    # Average urgency weight per zone-epoch (default 1.0 when zero demand)
    true_urgency_epoch = np.ones((n_zones, n_epochs), dtype=float)
    pos_mask = true_demand_epoch > 0.0
    true_urgency_epoch[pos_mask] = urgency_weighted_sum[pos_mask] / true_demand_epoch[pos_mask]

    return true_demand_epoch, true_urgency_epoch, incidents
