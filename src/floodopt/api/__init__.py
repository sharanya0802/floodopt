"""FastAPI + WebSocket backend serving live flood simulation, explainability, and results."""

from floodopt.api.app import app, create_app

__all__ = ["app", "create_app"]
