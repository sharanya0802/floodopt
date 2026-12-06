"""API integration tests for `floodopt.api`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    not Path("data/processed/zones.parquet").exists(),
    reason="Processed Chennai geo artifacts required",
)


def test_api_endpoints() -> None:
    from floodopt.api.app import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["is_synthetic"] is True

    r_geo = client.get("/api/geo")
    assert r_geo.status_code == 200
    geo = r_geo.json()
    assert len(geo["zones"]["features"]) == 15
    assert len(geo["depots"]["features"]) == 6

    r_sim = client.post(
        "/api/simulate",
        json={
            "scenario": "baseline",
            "seed": 42,
            "fleet_size": 12,
            "report_loss_rate": 0.3,
            "loss_spatial_skew": 1.0,
            "method_left": "greedy",
            "method_right": "proposed",
        },
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["is_synthetic"] is True
    assert len(sim["frames"]) == 24
    assert "left" in sim["frames"][0]
    assert "right" in sim["frames"][0]
