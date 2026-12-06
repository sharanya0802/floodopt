"""Demand estimators with reporting-bias correction, Bayesian posterior, and conformal intervals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field
from sklearn.ensemble import GradientBoostingRegressor

from floodopt.sim.models import GroundTruthState
from floodopt.state.engine import OperationalSnapshot


class ConnectivityGroupsConfig(BaseModel):
    """Thresholds splitting zones into Low / Mid / High reporting connectivity."""

    low_max: float = 0.50
    mid_max: float = 0.75


class ConformalConfig(BaseModel):
    """Split-conformal calibration settings."""

    alphas: list[float] = Field(default_factory=lambda: [0.20, 0.10])
    min_scale: float = Field(gt=0.0, default=0.50)


class EstimatorConfig(BaseModel):
    """Configuration for Phase 4 demand estimators and fairness audit."""

    prior_strength_kappa: float = Field(gt=0.0, default=1.5)
    min_reporting_rate: float = Field(gt=0.0, le=1.0, default=0.12)
    calibration_seeds: list[int] = Field(default_factory=lambda: list(range(1001, 1011)))
    audit_eval_seeds: list[int] = Field(default_factory=lambda: list(range(501, 516)))
    connectivity_groups: ConnectivityGroupsConfig = Field(default_factory=ConnectivityGroupsConfig)
    conformal: ConformalConfig = Field(default_factory=ConformalConfig)


def load_estimator_config(path: Path = Path("configs/estimator/default.yaml")) -> EstimatorConfig:
    """Load and validate estimator configuration from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return EstimatorConfig.model_validate(raw)


def connectivity_group(conn: float, cfg: ConnectivityGroupsConfig) -> str:
    """Assign a zone connectivity score to Low / Mid / High group."""
    if conn < cfg.low_max:
        return "Low"
    if conn < cfg.mid_max:
        return "Mid"
    return "High"


@dataclass
class ZoneDemandEstimate:
    """Distributional demand forecast for a single zone and decision epoch."""

    zone_id: str
    epoch: int
    mean: float
    std: float
    q05: float
    q10: float
    q50: float
    q90: float
    q95: float
    reporting_rate_hat: float
    estimator_name: str
    is_synthetic: bool = True

    def sample_scenarios(self, k: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `k` non-negative scenarios matching posterior mean and conformal spread."""
        if self.mean <= 1e-9 and self.q90 <= 1e-9:
            return np.zeros(k, dtype=float)
        # Approximate calibrated asymmetric distribution via normal/gamma moment matching
        # using empirical conformal half-width at 80% (z_80 ~ 1.2816)
        eff_std = max(self.std, (self.q90 - self.q10) / 2.563, 0.25)
        if self.mean > 0.2:
            var = eff_std**2
            shape = (self.mean**2) / var
            scale = var / self.mean
            draws = rng.gamma(shape=max(shape, 0.15), scale=max(scale, 0.05), size=k)
        else:
            draws = np.maximum(0.0, rng.normal(self.mean, eff_std, size=k))
        return np.asarray(np.maximum(0.0, draws), dtype=float)


class DemandEstimator(Protocol):
    """Protocol for demand estimators (strictly zero ground-truth access at predict time)."""

    name: str

    def predict(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, ZoneDemandEstimate]:
        """Estimate per-zone demand distributions from observed operational state only."""


def _feature_row(
    z_row: pd.Series[object],
    flood_depth_proxy: float,
    rainfall_mm_hr: float,
    conn: float,
) -> list[float]:
    """Extract strictly observable covariates (no ground-truth labels)."""
    pop = float(z_row["population"])
    susc = float(z_row["susceptibility"])
    elev = float(z_row["elev_mean_m"])
    return [
        susc,
        float(np.log1p(pop)),
        elev,
        flood_depth_proxy,
        rainfall_mm_hr,
        flood_depth_proxy * susc,
        conn,
    ]


class NaiveReportEstimator:
    """Baseline (a): uses observed report counts directly without bias correction."""

    def __init__(self, use_dedup: bool = False) -> None:
        self.use_dedup = use_dedup
        self.name = "naive_dedup" if use_dedup else "naive_raw"

    def predict(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, ZoneDemandEstimate]:
        """Predict demand directly from observed counts with naive Poisson intervals."""
        out: dict[str, ZoneDemandEstimate] = {}
        for zid, zstate in snapshot.zones.items():
            mu = float(zstate.dedup_reported_units if self.use_dedup else zstate.raw_reported_units)
            sd = float(np.sqrt(max(mu, 0.25)))
            out[zid] = ZoneDemandEstimate(
                zone_id=zid,
                epoch=snapshot.epoch,
                mean=mu,
                std=sd,
                q05=max(0.0, mu - 1.645 * sd),
                q10=max(0.0, mu - 1.282 * sd),
                q50=mu,
                q90=mu + 1.282 * sd,
                q95=mu + 1.645 * sd,
                reporting_rate_hat=1.0,
                estimator_name=self.name,
            )
        return out


class CovariateOnlyEstimator:
    """Baseline (b): predicts demand purely from hazard/population covariates."""

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        self.name = "covariate_only"
        self._model = GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42
        )
        self._group_q80: dict[str, float] = {"Low": 1.282, "Mid": 1.282, "High": 1.282}
        self._group_q90: dict[str, float] = {"Low": 1.645, "Mid": 1.645, "High": 1.645}
        self._residual_scale: float = 1.5
        self._fitted = False

    def fit(
        self,
        training_runs: list[tuple[dict[int, OperationalSnapshot], GroundTruthState]],
        zone_metadata: pd.DataFrame,
    ) -> None:
        """Fit covariate model on split calibration runs (disjoint from evaluation)."""
        meta_by_zid = zone_metadata.set_index("zone_id")
        # Split training runs: first 60% fit regression, remaining 40% calibrate conformal intervals
        split_idx = max(1, int(0.6 * len(training_runs)))
        fit_runs = training_runs[:split_idx]
        cal_runs = training_runs[split_idx:] if split_idx < len(training_runs) else training_runs

        x_fit: list[list[float]] = []
        y_fit: list[float] = []
        for snaps, gt in fit_runs:
            z_to_i = {z: i for i, z in enumerate(gt.zone_ids)}
            for ep, snap in snaps.items():
                for zid, zst in snap.zones.items():
                    row = meta_by_zid.loc[zid]
                    x_fit.append(
                        _feature_row(
                            row,
                            zst.flood_depth_proxy_m,
                            zst.rainfall_mm_hr,
                            gt.zone_connectivity[zid],
                        )
                    )
                    y_fit.append(float(gt.true_demand_epoch[z_to_i[zid], ep]))

        self._model.fit(np.asarray(x_fit, dtype=float), np.asarray(y_fit, dtype=float))
        self._fitted = True

        # Conformal calibration per connectivity group
        scores_by_grp: dict[str, list[float]] = defaultdict(list)
        all_res: list[float] = []
        for snaps, gt in cal_runs:
            z_to_i = {z: i for i, z in enumerate(gt.zone_ids)}
            for ep, snap in snaps.items():
                for zid, zst in snap.zones.items():
                    row = meta_by_zid.loc[zid]
                    feat = np.asarray(
                        [
                            _feature_row(
                                row,
                                zst.flood_depth_proxy_m,
                                zst.rainfall_mm_hr,
                                gt.zone_connectivity[zid],
                            )
                        ],
                        dtype=float,
                    )
                    pred = max(0.0, float(self._model.predict(feat)[0]))
                    y_true = float(gt.true_demand_epoch[z_to_i[zid], ep])
                    scale = max(float(np.sqrt(max(pred, 0.25))), self.cfg.conformal.min_scale)
                    score = abs(y_true - pred) / scale
                    grp = connectivity_group(
                        gt.zone_connectivity[zid], self.cfg.connectivity_groups
                    )
                    scores_by_grp[grp].append(score)
                    all_res.append(abs(y_true - pred))

        self._residual_scale = float(np.std(all_res)) if all_res else 1.5
        for grp in ("Low", "Mid", "High"):
            arr = np.asarray(scores_by_grp.get(grp, [1.5]), dtype=float)
            n = len(arr)
            q80_lvl = min(1.0, np.ceil((n + 1) * 0.80) / n)
            q90_lvl = min(1.0, np.ceil((n + 1) * 0.90) / n)
            self._group_q80[grp] = float(np.quantile(arr, q80_lvl))
            self._group_q90[grp] = float(np.quantile(arr, q90_lvl))

    def predict_prior_mean(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, float]:
        """Predict covariate-only prior expected demand for each zone."""
        if not self._fitted:
            raise RuntimeError("CovariateOnlyEstimator must be fitted before predict")
        meta_by_zid = zone_metadata.set_index("zone_id")
        zids = list(snapshot.zones.keys())
        feats = np.asarray(
            [
                _feature_row(
                    meta_by_zid.loc[zid],
                    snapshot.zones[zid].flood_depth_proxy_m,
                    snapshot.zones[zid].rainfall_mm_hr,
                    zone_connectivity.get(zid, 0.65),
                )
                for zid in zids
            ],
            dtype=float,
        )
        preds = np.maximum(0.0, self._model.predict(feats))
        return dict(zip(zids, [float(p) for p in preds], strict=True))

    def predict(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, ZoneDemandEstimate]:
        """Predict per-zone demand distribution using covariates + Mondrian conformal intervals."""
        priors = self.predict_prior_mean(snapshot, zone_metadata, zone_connectivity)
        out: dict[str, ZoneDemandEstimate] = {}
        for zid, mu in priors.items():
            conn = zone_connectivity.get(zid, 0.65)
            grp = connectivity_group(conn, self.cfg.connectivity_groups)
            scale = max(float(np.sqrt(max(mu, 0.25))), self.cfg.conformal.min_scale)
            hw80 = self._group_q80[grp] * scale
            hw90 = self._group_q90[grp] * scale
            out[zid] = ZoneDemandEstimate(
                zone_id=zid,
                epoch=snapshot.epoch,
                mean=mu,
                std=max(scale, hw80 / 1.282),
                q05=max(0.0, mu - hw90),
                q10=max(0.0, mu - hw80),
                q50=mu,
                q90=mu + hw80,
                q95=mu + hw90,
                reporting_rate_hat=1.0,
                estimator_name=self.name,
            )
        return out


class BayesianBiasCorrectedEstimator:
    """Proposed (c): Poisson-Gamma posterior with reporting-bias correction + Mondrian conformal."""

    def __init__(self, cfg: EstimatorConfig, use_dedup: bool = True) -> None:
        self.cfg = cfg
        self.use_dedup = use_dedup
        self.name = "bayesian_bias_corrected" if use_dedup else "bayesian_bias_corrected_nodedup"
        self._prior_model = CovariateOnlyEstimator(cfg)
        self._group_reporting_rate: dict[str, float] = {"Low": 0.45, "Mid": 0.65, "High": 0.85}
        self._zone_reporting_slope: tuple[float, float] = (0.2, 0.7)
        self._group_q80: dict[str, float] = {"Low": 1.282, "Mid": 1.282, "High": 1.282}
        self._group_q90: dict[str, float] = {"Low": 1.645, "Mid": 1.645, "High": 1.645}
        self._fitted = False

    def fit(
        self,
        training_runs: list[tuple[dict[int, OperationalSnapshot], GroundTruthState]],
        zone_metadata: pd.DataFrame,
    ) -> None:
        """Fit covariate prior, estimate empirical zone reporting rates, and calibrate conformal."""
        split_idx = max(1, int(0.6 * len(training_runs)))
        fit_runs = training_runs[:split_idx]
        cal_runs = training_runs[split_idx:] if split_idx < len(training_runs) else training_runs

        self._prior_model.fit(fit_runs, zone_metadata)

        # Estimate empirical reporting rate p_hat(conn) = sum(obs_units) / sum(true_demand)
        # across fit_runs using a smooth linear-clipped fit on connectivity
        obs_by_zone: dict[str, float] = defaultdict(float)
        true_by_zone: dict[str, float] = defaultdict(float)
        conn_by_zone: dict[str, float] = {}
        for snaps, gt in fit_runs:
            z_to_i = {z: i for i, z in enumerate(gt.zone_ids)}
            for ep, snap in snaps.items():
                for zid, zst in snap.zones.items():
                    conn_by_zone[zid] = gt.zone_connectivity[zid]
                    y_obs = zst.dedup_reported_units if self.use_dedup else zst.raw_reported_units
                    obs_by_zone[zid] += float(y_obs)
                    true_by_zone[zid] += float(gt.true_demand_epoch[z_to_i[zid], ep])

        conns: list[float] = []
        rates: list[float] = []
        for zid, t_sum in true_by_zone.items():
            if t_sum > 5.0:
                conns.append(conn_by_zone[zid])
                rates.append(float(np.clip(obs_by_zone[zid] / t_sum, 0.08, 1.25)))
        if len(conns) >= 3:
            slope, intercept = np.polyfit(np.asarray(conns), np.asarray(rates), 1)
            self._zone_reporting_slope = (float(intercept), float(slope))

        # Calibrate Mondrian split-conformal quantiles on posterior standardized residuals
        scores_by_grp: dict[str, list[float]] = defaultdict(list)
        self._fitted = True
        for snaps, gt in cal_runs:
            z_to_i = {z: i for i, z in enumerate(gt.zone_ids)}
            for ep, snap in snaps.items():
                preds = self._posterior_raw(snap, zone_metadata, gt.zone_connectivity)
                for zid, (mu_post, sd_post, _) in preds.items():
                    y_true = float(gt.true_demand_epoch[z_to_i[zid], ep])
                    scale = max(sd_post, self.cfg.conformal.min_scale)
                    score = abs(y_true - mu_post) / scale
                    grp = connectivity_group(
                        gt.zone_connectivity[zid], self.cfg.connectivity_groups
                    )
                    scores_by_grp[grp].append(score)

        for grp in ("Low", "Mid", "High"):
            arr = np.asarray(scores_by_grp.get(grp, [1.5]), dtype=float)
            n = len(arr)
            q80_lvl = min(1.0, np.ceil((n + 1) * 0.80) / n)
            q90_lvl = min(1.0, np.ceil((n + 1) * 0.90) / n)
            self._group_q80[grp] = float(np.quantile(arr, q80_lvl))
            self._group_q90[grp] = float(np.quantile(arr, q90_lvl))

    def estimate_reporting_rate(
        self, conn: float, snapshot: OperationalSnapshot | None = None
    ) -> float:
        """Estimate zone reporting coverage factor from connectivity (and optional stream stats)."""
        intercept, slope = self._zone_reporting_slope
        base_rate = intercept + slope * conn
        # Mild online adjustment if citywide duplicate ratio shifts drastically under stress
        if snapshot is not None:
            raw_tot = sum(z.raw_incident_count for z in snapshot.zones.values())
            dedup_tot = sum(z.dedup_incident_count for z in snapshot.zones.values())
            if raw_tot > 0 and dedup_tot > 0:
                dup_ratio = dedup_tot / raw_tot
                base_rate *= float(np.clip(0.85 + 0.2 * dup_ratio, 0.75, 1.15))
        return float(np.clip(base_rate, self.cfg.min_reporting_rate, 1.15))

    def _posterior_raw(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, tuple[float, float, float]]:
        """Compute Gamma-Poisson conjugate posterior (mean, std, p_hat) per zone."""
        priors = self._prior_model.predict_prior_mean(snapshot, zone_metadata, zone_connectivity)
        kappa = self.cfg.prior_strength_kappa
        res: dict[str, tuple[float, float, float]] = {}
        for zid, mu_prior in priors.items():
            zst = snapshot.zones[zid]
            conn = zone_connectivity.get(zid, 0.65)
            p_hat = self.estimate_reporting_rate(conn, snapshot)
            y_obs = float(zst.dedup_reported_units if self.use_dedup else zst.raw_reported_units)

            alpha_post = kappa * max(mu_prior, 0.05) + y_obs
            beta_post = kappa + p_hat
            mu_post = float(alpha_post / beta_post)
            sd_post = float(np.sqrt(alpha_post) / beta_post)
            res[zid] = (mu_post, sd_post, p_hat)
        return res

    def predict(
        self,
        snapshot: OperationalSnapshot,
        zone_metadata: pd.DataFrame,
        zone_connectivity: dict[str, float],
    ) -> dict[str, ZoneDemandEstimate]:
        """Predict bias-corrected demand distribution with calibrated conformal intervals."""
        if not self._fitted:
            raise RuntimeError("BayesianBiasCorrectedEstimator must be fitted before predict")
        raw = self._posterior_raw(snapshot, zone_metadata, zone_connectivity)
        out: dict[str, ZoneDemandEstimate] = {}
        for zid, (mu_post, sd_post, p_hat) in raw.items():
            conn = zone_connectivity.get(zid, 0.65)
            grp = connectivity_group(conn, self.cfg.connectivity_groups)
            scale = max(sd_post, self.cfg.conformal.min_scale)
            hw80 = self._group_q80[grp] * scale
            hw90 = self._group_q90[grp] * scale
            out[zid] = ZoneDemandEstimate(
                zone_id=zid,
                epoch=snapshot.epoch,
                mean=mu_post,
                std=max(sd_post, hw80 / 1.282),
                q05=max(0.0, mu_post - hw90),
                q10=max(0.0, mu_post - hw80),
                q50=mu_post,
                q90=mu_post + hw80,
                q95=mu_post + hw90,
                reporting_rate_hat=p_hat,
                estimator_name=self.name,
            )
        return out
