"""FastAPI + WebSocket server for FloodOpt decision-support dashboard."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from floodopt.api.service import (
    SimulateRequest,
    get_context,
    load_saved_audit,
    load_saved_results,
    run_interactive_simulation,
)


def create_app() -> FastAPI:
    """Construct configured FastAPI application."""
    application = FastAPI(
        title="FloodOpt Decision-Support API",
        version="0.1.0",
        description="Fairness- and Uncertainty-Aware Flood Response Research API (SYNTHETIC DATA)",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "is_synthetic": True}

    @application.get("/api/geo")
    def geo() -> dict[str, Any]:
        ctx = get_context()
        return {
            "is_synthetic": False,
            "zones": json.loads(ctx.zones_gdf.to_json()),
            "depots": json.loads(ctx.depots_gdf.to_json()),
            "waterways": ctx.waterways_geojson,
            "scenarios": [
                {"id": k, "label": v.label, "overrides": v.overrides}
                for k, v in ctx.grid_cfg.scenarios.items()
            ],
        }

    @application.post("/api/simulate")
    def simulate(req: SimulateRequest) -> dict[str, Any]:
        return run_interactive_simulation(req)

    @application.get("/api/audit")
    def audit() -> dict[str, Any]:
        return load_saved_audit()

    @application.get("/api/results")
    def results() -> dict[str, Any]:
        return load_saved_results()

    @application.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            init_raw = await websocket.receive_json()
            req = SimulateRequest.model_validate(init_raw)
            speed = float(init_raw.get("speed", 1.0))
            sim_data = run_interactive_simulation(req)
            await websocket.send_json(
                {
                    "type": "meta",
                    "is_synthetic": True,
                    "scenario": sim_data["scenario"],
                    "seed": sim_data["seed"],
                    "config_hash": sim_data["config_hash"],
                    "stream_metrics": sim_data["stream_metrics"],
                    "total_frames": len(sim_data["frames"]),
                }
            )
            delay_s = max(0.08, 0.45 / max(speed, 0.25))
            for frame in sim_data["frames"]:
                await websocket.send_json({"type": "frame", "frame": frame})
                await asyncio.sleep(delay_s)
            await websocket.send_json({"type": "complete"})
        except WebSocketDisconnect:
            return

    return application


app = create_app()
