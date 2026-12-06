"""Configuration schemas for Phase 5 rolling-horizon MILP optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

FairnessMode = Literal["max_min", "disparity_bound", "gini"]
UncertaintyMode = Literal["deterministic", "stochastic_saa", "stochastic_cvar"]


class OptimizerConfig(BaseModel):
    """Parameters governing the rolling-horizon MILP objective and solver caps."""

    k_scenarios: int = Field(ge=1, default=25)
    fairness_mode: FairnessMode = "max_min"
    uncertainty_mode: UncertaintyMode = "stochastic_cvar"
    cvar_alpha: float = Field(gt=0.0, lt=1.0, default=0.80)
    beta_cvar: float = Field(ge=0.0, default=0.35)
    lambda_delay: float = Field(ge=0.0, default=0.04)
    lambda_switch: float = Field(ge=0.0, default=0.65)
    lambda_fair: float = Field(ge=0.0, default=0.85)
    disparity_delta: float = Field(ge=0.0, le=1.0, default=0.30)
    time_limit_s: float = Field(gt=0.0, default=2.0)
    mip_rel_gap: float = Field(ge=0.0, default=0.02)
    min_active_zone_demand: float = Field(gt=0.0, default=0.5)


def load_optimizer_config(path: Path = Path("configs/optimizer/default.yaml")) -> OptimizerConfig:
    """Load and validate optimizer configuration from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return OptimizerConfig.model_validate(raw)
