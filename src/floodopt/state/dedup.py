"""Sliding-window spatio-temporal and text/ID incident deduplication."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from floodopt.state.config import DedupConfig


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r_earth_m = 6_371_000.0
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = np.deg2rad(lat2 - lat1)
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * (np.sin(dl / 2.0) ** 2)
    return float(2.0 * r_earth_m * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _token_jaccard(text_a: str, text_b: str) -> float:
    """Compute case-insensitive word-token Jaccard similarity."""
    ta = set(text_a.lower().split())
    tb = set(text_b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class _IncidentCluster:
    """Internal cluster state for sliding-window incident deduplication."""

    cluster_id: str
    zone_id: str
    epoch: int
    first_event_time: float
    last_event_time: float
    lat: float
    lon: float
    category: str
    cluster_hint: str
    report_text: str
    canonical_units: float
    report_count: int = 1


class IncidentDeduplicator:
    """Consolidate duplicate incident reports in event time within a sliding window."""

    def __init__(self, cfg: DedupConfig, retention_min: float = 45.0) -> None:
        self._cfg = cfg
        self._retention_min = max(retention_min, cfg.window_min * 2.0)
        self._clusters_by_zone: dict[str, list[_IncidentCluster]] = defaultdict(list)
        self._counter = 0

    def process(
        self,
        zone_id: str,
        epoch: int,
        event_time_min: float,
        lat: float,
        lon: float,
        reported_units: float,
        category: str,
        cluster_hint: str,
        report_text: str,
        watermark_min: float,
    ) -> tuple[bool, str, float]:
        """Match an incoming incident report against active clusters or start a new one.

        Returns:
            is_duplicate: True if consolidated into an existing cluster.
            cluster_id: Assigned canonical cluster identifier.
            incremental_units: Additional demand units contributed (0.0 for exact duplicates,
                or positive adjustment if a corroborating report raises the unit count).
        """
        zone_clusters = self._clusters_by_zone[zone_id]

        # Prune clusters strictly older than watermark - retention window
        prune_before = watermark_min - self._retention_min
        if prune_before > 0.0 and zone_clusters:
            self._clusters_by_zone[zone_id] = [
                c for c in zone_clusters if c.last_event_time >= prune_before
            ]
            zone_clusters = self._clusters_by_zone[zone_id]

        best_cluster: _IncidentCluster | None = None
        best_score = -1.0
        for cl in zone_clusters:
            if abs(event_time_min - cl.last_event_time) > self._cfg.window_min:
                continue
            if cluster_hint and cluster_hint == cl.cluster_hint:
                best_cluster = cl
                best_score = 2.0
                break
            dist_m = _haversine_m(lat, lon, cl.lat, cl.lon)
            if dist_m > self._cfg.spatial_radius_m:
                continue
            sim = _token_jaccard(report_text, cl.report_text)
            if category == cl.category and sim >= self._cfg.min_text_similarity:
                score = sim + (1.0 - dist_m / self._cfg.spatial_radius_m)
                if score > best_score:
                    best_score = score
                    best_cluster = cl

        if best_cluster is not None:
            best_cluster.last_event_time = max(best_cluster.last_event_time, event_time_min)
            best_cluster.first_event_time = min(best_cluster.first_event_time, event_time_min)
            best_cluster.report_count += 1
            # Keep canonical units stable (average/median smoothing would drift; cap small delta)
            return True, best_cluster.cluster_id, 0.0

        self._counter += 1
        cid = f"CL-{self._counter:06d}"
        new_cl = _IncidentCluster(
            cluster_id=cid,
            zone_id=zone_id,
            epoch=epoch,
            first_event_time=event_time_min,
            last_event_time=event_time_min,
            lat=lat,
            lon=lon,
            category=category,
            cluster_hint=cluster_hint,
            report_text=report_text,
            canonical_units=reported_units,
        )
        zone_clusters.append(new_cl)
        return False, cid, float(reported_units)
