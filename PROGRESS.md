# Project Progress

## Current Status: All Phases (1–9) Complete & Verified

### Phase 1: Foundation and Geography (`DONE` — Verified)
- [x] Open Chennai datasets fetched, cached (`data/raw/`), and documented (`data/README.md`): DataMeet GCC `Zones.geojson` (15 zones, D-005) & `Wards.geojson` (200 wards, `CC BY 4.0`), Copernicus GLO-30 DEM, WorldPop 2020 (`6,893,641` total pop), OSMnx road graph (`317,164` largest-SCC edges) & `99` waterways (`ODbL 1.0`).
- [x] Processed geo artifacts (`data/processed/`) & 4-panel figure (`docs/figures/phase1_chennai_geography.{png,pdf}`).

### Phase 2: Simulator with Ground Truth (`DONE` — Verified)
- [x] Calibrated to 2015 Chennai Floods & Cyclone Michaung (2023) (`docs/calibration_and_assumptions.md`).
- [x] `src/floodopt/sim/` (`hazard_process.py`, `demand_process.py`, `observation_process.py`, `scorer.py`, `runner.py`, `validation.py`): deterministic RNG, non-negative demand, dynamic hysteresis closures, connectivity-skewed loss/duplicates/FPs, out-of-order timestamps, zero ground-truth leakage, `is_synthetic=True` labels.
- [x] Stylized-fact validation (`docs/figures/phase2_simulator_validation.{png,pdf}`): flood depth–demand correlation `r=0.910`, connectivity–report ratio correlation `r=0.151` (`skew=0`) vs `r=0.735` (`skew=1.25`), `39.7%` out-of-order arrivals.

### Phase 3: Stream Processing and Analytics (`DONE` — Verified)
- [x] `src/floodopt/state/` & `src/floodopt/stream/`: shared `OperationalStateEngine` with bounded-out-of-orderness watermarks (`10 min`), allowed lateness (`15 min`), sliding-window spatio-temporal/text deduplication, keyed zone state, and change-driven triggers.
- [x] Lite mode (`run_lite_stream`) + Redpanda/Kafka IO (`kafka_io.py`) + PyFlink job (`flink_job.py`) + Docker Compose stack (`docker-compose.yml` validated with `docker-compose config -q`).
- [x] Equivalence test (`tests/test_stream.py`) proves exact state parity between lite mode and serialized stream transport (`182,147.6 events/s`, `p95=0.0387 ms`).

### Phase 4: Ethical AI — Demand Estimation, Uncertainty & Audit (`DONE` — Verified)
- [x] Metrics defined in `docs/metrics.md`.
- [x] `NaiveReportEstimator`, `CovariateOnlyEstimator`, and `BayesianBiasCorrectedEstimator` (Gamma–Poisson conjugate posterior + Mondrian split-conformal intervals across Low/Mid/High connectivity tiers).
- [x] Audit (`results/phase4_audit_*.parquet`, `docs/figures/phase4_estimation_audit.{png,pdf}`): Low-connectivity bias reduced from `-1.225` (naive) to `-0.020` (`98.4%` reduction); 80%/90% coverage `0.796`/`0.907` overall (`0.796`/`0.922` Low group).

### Phase 5: Operations Research — Rolling-Horizon MILP (`DONE` — Verified)
- [x] Mathematical specification in `docs/model.md`.
- [x] HiGHS rolling-horizon stochastic MILP (`src/floodopt/optimize/milp.py`) supporting `max_min`, `disparity_bound`, and `gini` fairness, `stochastic_cvar` ($K=25, \alpha=0.80$), switching penalty, `2.0 s` time cap, deterministic fallback, and dispatch explanations.
- [x] Hand-solvable optimal unit tests (`tests/test_optimize.py`) and Pareto sensitivity study (`results/phase5_pareto.parquet`, `docs/figures/phase5_pareto_frontier.{png,pdf}`).

### Phase 6: Baselines, Ablations & 30-Seed Evaluation (`DONE` — Verified)
- [x] Pre-registered `docs/analysis_plan.md`.
- [x] 5 methods (`greedy`, `conventional`, `fairness_only`, `proposed`, `oracle`) + 5 component ablations (`src/floodopt/baselines/`).
- [x] Full 30-seed grid (`make reproduce`, `1,200` main runs + `540` ablation runs = `1,740` runs in `966.86 s`), 95% bootstrap CIs, paired Wilcoxon + Holm–Bonferroni tests, Cliff's $\delta$, `results/*.parquet`, `paper/figures/*.pdf`, `paper/tables/*.tex`.

### Phase 7: Dashboard and UI (`DONE` — Verified)
- [x] FastAPI + WebSocket backend (`src/floodopt/api/`: `/api/geo`, `/api/simulate`, `/api/audit`, `/api/results`, `/ws/stream`), tested with `tests/test_api.py`.
- [x] React + TypeScript + Vite + Tailwind + MapLibre GL + Recharts UI (`web/`): dark/light map layers (demand, uncertainty, reporting coverage), scenario controls, 1-click Demo Mode, Compare Mode (Greedy vs Proposed), Explainability Drawer, Fairness Audit page, Results page, `"SYNTHETIC DATA"` badges. Production build clean (`tsc -b && vite build`).

### Phase 8: Quality, Performance & Reproducibility (`DONE` — Verified)
- [x] `20/20` tests passing (`make test`), `ruff check` & `ruff format --check` clean (`make lint`), `mypy` strict clean across 46 source files (`make typecheck`), `web` TypeScript build clean.
- [x] Phase 8 scaling profile (`make profile` -> `results/performance_profile.json`), GitHub Actions CI (`.github/workflows/ci.yml`), `CITATION.cff`, and `README.md`.

### Phase 9: Paper, Slides & Demo Script (`DONE` — Verified)
- [x] `paper/main.md`, `paper/main.tex`, `paper/slides.md` (10-slide deck), `paper/demo_script.md` (2-minute demo script) — all figures, tables, and numbers generated programmatically from `results/*.parquet`.

---

## Acceptance Criteria Checklist (Definition of "Done")
- [x] `make reproduce` regenerates all tables and figures from scratch (`966.86 s` full 30-seed grid; `137.96 s` `--quick`)
- [x] Streaming pipeline defined end-to-end (`docker-compose.yml` validated; Kafka/Redpanda + Flink + API + Web)
- [x] Lite mode equivalent to streaming serialization (`tests/test_stream.py` in CI)
- [x] Four methods + unattainable oracle compared on identical scenarios & 30 seeds
- [x] Eight stress scenarios (including report loss, spatial skew, delays, surges, closures, low fleet, combined worst-case) with 95% bootstrap CIs and Wilcoxon + Holm tests
- [x] Ablations isolating uncertainty, fairness, switching penalty, deduplication, and bias correction
- [x] Interactive dashboard with live map, scenario controls, compare mode, explainability, fairness audit, and results pages
- [x] Test suite (`20 passed`), strict type checks (`mypy`), linting (`ruff`), and `README.md` clean
- [x] Paper-style report (`paper/main.md`, `paper/main.tex`), 10-slide deck (`paper/slides.md`), and 2-minute demo script (`paper/demo_script.md`) generated from `results/`

### Unverified / Runtime Caveats
- `docker compose up` full multi-container live startup was validated for Compose syntax (`docker-compose config -q`) and Python/React build steps, rather than booting external Redpanda/Flink Docker images inside the restricted sandbox.
- `paper/main.tex` was generated alongside `paper/main.md` and `paper/tables/*.tex`; local PDF compilation from `.tex` was not executed because `pdflatex`/`xelatex`/`tectonic` is not installed on this machine.
- In `paper/main.md` Section 2 (Related Work), verified CrisisNLP (Imran et al., LREC 2016) and HumAID (Alam et al., ICWSM 2021) are cited while unverified secondary references are explicitly flagged `[CITATION NEEDED]` per operating rules.
