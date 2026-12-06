"""Biased, lossy, delayed, duplicated, out-of-order observation stream generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from floodopt.sim.config import SimConfig
from floodopt.sim.models import StreamEvent, TrueIncident

_SYNTHETIC_INCIDENT_CATEGORIES = (
    "trapped_household",
    "rising_water_evac",
    "medical_rescue",
    "elderly_assistance",
)


def compute_zone_reporting_prob(
    connectivity: float,
    max_connectivity: float,
    report_loss_rate: float,
    loss_spatial_skew: float,
) -> float:
    """Compute zone-level reporting probability given connectivity and spatial skew."""
    rel_conn = np.clip(connectivity / max(max_connectivity, 1e-6), 0.05, 1.0)
    skew_factor = rel_conn ** (1.5 * max(loss_spatial_skew, 0.0))
    prob = (1.0 - report_loss_rate) * skew_factor
    return float(np.clip(prob, 0.05, 0.99))


def _sample_delay_min(cfg: SimConfig, rng: np.random.Generator) -> float:
    """Sample positive reporting delay with optional out-of-order tail spike."""
    knobs = cfg.knobs
    mean_d = max(knobs.delay_mean_min, 0.25)
    std_d = max(knobs.delay_std_min, 0.1)
    # Log-normal parameterization matching mean & std
    var = std_d**2
    sigma = float(np.sqrt(np.log(1.0 + var / (mean_d**2))))
    mu = float(np.log(mean_d) - 0.5 * sigma**2)
    delay = float(rng.lognormal(mu, sigma))
    if rng.random() < knobs.out_of_order_prob:
        delay += float(rng.uniform(8.0, 22.0))
    return round(delay, 3)


def generate_observed_stream(
    zones_df: pd.DataFrame,
    true_incidents: list[TrueIncident],
    rainfall_mm_hr: np.ndarray,
    flood_depth_m: np.ndarray,
    zone_closed_epoch: np.ndarray,
    tick_times_min: np.ndarray,
    epoch_times_min: np.ndarray,
    unit_home_depots: dict[str, str],
    cfg: SimConfig,
    rng: np.random.Generator,
) -> list[StreamEvent]:
    """Transform ground truth into an observed multi-topic streaming event log.

    Note: `StreamEvent.payload` intentionally excludes any hidden ground-truth
    flags (such as false-positive ground-truth labels) so downstream stream
    processors and estimators never observe ground truth directly.
    """
    events: list[StreamEvent] = []
    ev_counter = 0

    zone_ids = [str(z) for z in zones_df["zone_id"].tolist()]
    conn_map = {zid: float(cfg.zone_connectivity.get(zid, 0.65)) for zid in zone_ids}
    max_conn = max(conn_map.values())
    zone_lats = dict(zip(zone_ids, zones_df["centroid_lat"].tolist(), strict=True))
    zone_lons = dict(zip(zone_ids, zones_df["centroid_lon"].tolist(), strict=True))

    knobs = cfg.knobs
    skew_weight = float(np.clip(knobs.loss_spatial_skew, 0.0, 1.0))
    # Meters to approximate degrees at Chennai latitude (~13N)
    deg_noise_lat = knobs.location_noise_m / 111_000.0
    deg_noise_lon = knobs.location_noise_m / (111_320.0 * np.cos(np.deg2rad(13.07)))

    # 1. Observed incident reports (with reporting bias, delay, noise, duplicates)
    for inc in true_incidents:
        conn = conn_map[inc.zone_id]
        eff_conn = 0.7 + skew_weight * (conn - 0.7)
        p_rep = compute_zone_reporting_prob(
            conn, max_conn, knobs.report_loss_rate, knobs.loss_spatial_skew
        )
        if rng.random() > p_rep:
            continue

        # Primary report + possible duplicates (more duplicates in well-connected zones when skewed)
        n_reports = 1
        dup_prob = float(np.clip(knobs.duplicate_prob * (0.4 + 0.8 * eff_conn), 0.0, 0.9))
        while n_reports < 3 and rng.random() < dup_prob:
            n_reports += 1

        category = str(rng.choice(_SYNTHETIC_INCIDENT_CATEGORIES))
        for r_idx in range(n_reports):
            ev_counter += 1
            delay = _sample_delay_min(cfg, rng) + (
                float(rng.uniform(0.5, 4.0)) if r_idx > 0 else 0.0
            )
            proc_t = round(inc.event_time_min + delay, 3)
            lat_noisy = round(inc.lat + float(rng.normal(0.0, deg_noise_lat)), 6)
            lon_noisy = round(inc.lon + float(rng.normal(0.0, deg_noise_lon)), 6)
            # Slightly noisy reported people count
            rep_units = float(max(1.0, round(inc.demand_units + rng.normal(0.0, 0.5))))
            # Partial correlation hint (not an exact true ID, mimicking phone/cluster tokens)
            cluster_token = f"{inc.zone_id}-{int(inc.event_time_min // 10)}-{category[:3]}"
            events.append(
                StreamEvent(
                    event_id=f"EVT-{ev_counter:06d}",
                    topic="incidents",
                    event_time_min=inc.event_time_min,
                    processing_time_min=proc_t,
                    zone_id=inc.zone_id,
                    payload={
                        "report_text": f"[SYNTHETIC] {category} alert near {inc.zone_id}",
                        "category": category,
                        "reported_units": rep_units,
                        "reported_urgency": inc.urgency,
                        "lat": lat_noisy,
                        "lon": lon_noisy,
                        "cluster_hint": cluster_token,
                        "source_channel": "social_media"
                        if conn > 0.7 and rng.random() < 0.6
                        else "helpline",
                    },
                    is_synthetic=True,
                )
            )

    # 2. Spurious false-positive reports (skewed toward high social-media connectivity zones)
    horizon_hr = cfg.horizon_min / 60.0
    for zid in zone_ids:
        conn = conn_map[zid]
        eff_conn = 0.7 + skew_weight * (conn - 0.7)
        fp_lam = knobs.false_positive_rate_per_hr * horizon_hr * (eff_conn**1.5)
        n_fp = int(rng.poisson(max(fp_lam, 0.0)))
        for _ in range(n_fp):
            ev_counter += 1
            ev_t = round(float(rng.uniform(0.0, cfg.horizon_min - 5.0)), 3)
            proc_t = round(ev_t + _sample_delay_min(cfg, rng), 3)
            category = str(rng.choice(_SYNTHETIC_INCIDENT_CATEGORIES))
            events.append(
                StreamEvent(
                    event_id=f"EVT-{ev_counter:06d}",
                    topic="incidents",
                    event_time_min=ev_t,
                    processing_time_min=proc_t,
                    zone_id=zid,
                    payload={
                        "report_text": f"[SYNTHETIC] {category} unverified alert near {zid}",
                        "category": category,
                        "reported_units": float(rng.choice([1.0, 2.0])),
                        "reported_urgency": int(rng.choice([1, 2])),
                        "lat": round(float(zone_lats[zid] + rng.normal(0.0, deg_noise_lat)), 6),
                        "lon": round(float(zone_lons[zid] + rng.normal(0.0, deg_noise_lon)), 6),
                        "cluster_hint": f"{zid}-fp-{ev_counter}",
                        "source_channel": "social_media",
                    },
                    is_synthetic=True,
                )
            )

    # 3. Hazard telemetry stream (noisy rainfall/water-depth gauge snapshots every 15 min)
    ticks_per_epoch = max(1, int(round(cfg.epoch_min / cfg.tick_min)))
    for e_idx, e_time in enumerate(epoch_times_min.tolist()):
        t_idx = min(len(tick_times_min) - 1, e_idx * ticks_per_epoch)
        for z_idx, zid in enumerate(zone_ids):
            ev_counter += 1
            delay = float(rng.uniform(0.2, 2.5))
            obs_rain = max(0.0, float(rainfall_mm_hr[z_idx, t_idx] + rng.normal(0.0, 2.0)))
            obs_depth = max(0.0, float(flood_depth_m[z_idx, t_idx] + rng.normal(0.0, 0.03)))
            events.append(
                StreamEvent(
                    event_id=f"EVT-{ev_counter:06d}",
                    topic="hazard",
                    event_time_min=float(e_time),
                    processing_time_min=round(float(e_time) + delay, 3),
                    zone_id=zid,
                    payload={
                        "rainfall_mm_hr": round(obs_rain, 2),
                        "flood_depth_proxy_m": round(obs_depth, 3),
                    },
                    is_synthetic=True,
                )
            )

    # 4. Road status transition events
    for z_idx, zid in enumerate(zone_ids):
        prev_state = False
        for e_idx, e_time in enumerate(epoch_times_min.tolist()):
            cur_state = bool(zone_closed_epoch[z_idx, e_idx])
            if cur_state != prev_state or e_idx == 0:
                ev_counter += 1
                delay = float(rng.uniform(0.5, 3.0))
                events.append(
                    StreamEvent(
                        event_id=f"EVT-{ev_counter:06d}",
                        topic="road_status",
                        event_time_min=float(e_time),
                        processing_time_min=round(float(e_time) + delay, 3),
                        zone_id=zid,
                        payload={"corridor_closed": cur_state, "epoch": e_idx},
                        is_synthetic=True,
                    )
                )
                prev_state = cur_state

    # 5. Initial fleet telemetry events
    for unit_id, home_depot in sorted(unit_home_depots.items()):
        ev_counter += 1
        events.append(
            StreamEvent(
                event_id=f"EVT-{ev_counter:06d}",
                topic="fleet",
                event_time_min=0.0,
                processing_time_min=0.0,
                zone_id=home_depot,
                payload={"unit_id": unit_id, "status": "available", "location_id": home_depot},
                is_synthetic=True,
            )
        )

    # Order stream by arrival (processing_time_min) so replay sees true out-of-order arrival
    events.sort(key=lambda ev: (ev.processing_time_min, ev.event_id))
    return events
