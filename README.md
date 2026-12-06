# FloodOpt: Fairness- and Uncertainty-Aware Real-Time Flood Response Optimization

[![CI](https://github.com/sharanya0802/floodopt/actions/workflows/ci.yml/badge.svg)](https://github.com/sharanya0802/floodopt/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-31115/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](CITATION.cff)

A reproducible, **decision-centric** evaluation framework examining how streaming information quality (delays, out-of-order arrivals, duplicates), reporting-bias-corrected uncertainty estimation, and fairness-constrained rolling-horizon optimization interact during urban flood rescue dispatch in **Chennai, India** (Greater Chennai Corporation's 15 administrative zones).

> **Research Prototype & Synthetic Data Disclaimer:** While Chennai's zone boundaries, elevation (Copernicus DEM), waterways, road graph (OSM), and population density (WorldPop 2020) are real open geographic datasets, all rescue demand streams, connectivity bias levels, and dispatch outcomes are **controlled synthetic simulations** (`is_synthetic=True`). This prototype is for research evaluation and decision-support study only—never operational emergency deployment.

---

## Architecture

```
[Event Sources]         [Stream Layer]          [Operational State]
Synthetic Simulator --> Redpanda/Kafka Topics --> PyFlink / Shared Engine
(2015/2023 calibrated)  (incidents, hazard,       (event-time watermarks,
                         road_status, fleet)       allowed lateness, dedup,
                                                   keyed zone state, triggers)
                                                         |
                                                         v
[Serve & Explore]       [Rolling-Horizon OR]    [Ethical AI Estimator]
FastAPI + WebSocket <-- HiGHS Stochastic MILP <-- Bayesian Bias-Corrected
+ React/MapLibre UI     (CVaR + Max-Min Fairness  + Mondrian Split-Conformal
(Compare, Explain,       + Switching Penalty)      Intervals & Audit)
 Fairness Audit)
```

---

## 5-Minute Quickstart

### 1. Setup Environment
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
npm install --prefix web
```

### 2. Fetch Open Chennai GIS Data & Run Reproduction
```bash
# Downloads DataMeet GCC boundaries, Copernicus GLO-30 DEM, WorldPop 2020, OSMnx roads/waterways
make fetch-geo

# Fast 5-seed reproduction (<3 min) — builds geo, audit, pareto, results/*.parquet, paper/figures, paper/tables
make reproduce-quick

# Full 30-seed publication reproduction (~14 min on Apple Silicon laptop)
make reproduce
```

### 3. Run Interactive Dashboard (Local Lite Mode)
```bash
# Terminal 1: FastAPI + WebSocket API
make serve-api

# Terminal 2: React + MapLibre Dashboard (http://localhost:5173)
make serve-web
```

### 4. End-to-End Streaming Stack (Docker Compose)
```bash
docker compose up --build
# Redpanda (:19092), Flink JobManager (:8081), Stream Worker, FastAPI (:8000), React UI (:5173)
```

### 5. Verification, Profiling, & Paper Build
```bash
make test       # Unit, hypothesis property, stream-equivalence, MILP, & API tests
make lint       # Ruff lint + format checks
make typecheck  # Strict mypy checks
make profile    # Latency percentiles & fleet/zone scaling benchmark
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `configs/` | Hydra/YAML configs for `geo`, `sim`, `stream`, `estimator`, `optimizer`, `eval` |
| `data/` | `raw/` (gitignored open downloads), `processed/` (Parquet/GeoJSON/GraphML), `README.md` (provenance & licenses) |
| `src/floodopt/geo/` | GCC zones/wards, DEM + waterway hazard layer, WorldPop population, OSMnx travel-time matrices |
| `src/floodopt/sim/` | Discrete-event flood simulator, connectivity-skewed stream, ground-truth scorer |
| `src/floodopt/state/` | Event-time watermarks, allowed lateness, sliding-window dedup, decision triggers |
| `src/floodopt/stream/` | Lite-mode replay, Redpanda/Kafka IO, PyFlink DataStream job |
| `src/floodopt/estimation/` | Naive, covariate-only, & Bayesian bias-corrected + Mondrian conformal estimators & audit |
| `src/floodopt/optimize/` | HiGHS rolling-horizon stochastic CVaR + fairness MILP (`max_min`, `disparity_bound`, `gini`) |
| `src/floodopt/baselines/` | Greedy, Conventional MILP, Fairness-Only MILP, Proposed, Oracle, and 5 ablations |
| `src/floodopt/eval/` | Experiment runner, bootstrap CIs, paired Wilcoxon + Holm tests, figures, LaTeX tables, profiling |
| `src/floodopt/api/` & `web/` | FastAPI + WebSocket backend and React + TypeScript + MapLibre GL + Recharts UI |
| `docs/` | `model.md`, `metrics.md`, `analysis_plan.md`, `calibration_and_assumptions.md`, `decisions.md` |
| `paper/` | Auto-populated conference paper (`main.md`/`main.tex`), `figures/`, `tables/`, `slides.md`, `demo_script.md` |

---

## Data Provenance & Licenses
Full source URLs and licenses are documented in [data/README.md](data/README.md):
- **GCC Boundaries:** DataMeet Municipal Spatial Data (`CC BY 4.0`)
- **Elevation:** Copernicus GLO-30 DEM (`Copernicus DEM Free & Open License`)
- **Population:** WorldPop 2020 India 1 km (`CC BY 4.0`)
- **Roads & Waterways:** OpenStreetMap via OSMnx (`ODbL 1.0`)

## Limitations
- Rescue demand rates, zone connectivity indices, and road-depth closure thresholds are synthetic approximations calibrated against published 2015 / Cyclone Michaung (2023) rainfall ranges rather than empirical dispatch records.
- Fairness is formulated as inter-zone geographic equity of served fraction relative to true need, omitting intra-zone demographic/medical vulnerability heterogeneity.
- Road graph dynamics aggregate corridor closures at zone granularity rather than rerouting individual vehicle turns in real time.
