---
title: "FloodOpt: Fairness- & Uncertainty-Aware Real-Time Flood Response"
subtitle: "Decision-Centric Evaluation on Chennai (SYNTHETIC DATA)"
---

# Slide 1 — Problem & Motivation
- Urban floods force real-time dispatch of a scarce rescue fleet while demand and road closures evolve rapidly.
- Digital/social-media reporting is **spatially skewed**: well-connected wards dominate alerts while lower-connectivity floodplains go unseen.
- **Research Question:** Can streaming deduplication, bias-corrected uncertainty estimation, and fairness-constrained rolling-horizon optimization reduce unmet need and geographic disparity without excessive compute or thrashing?

---

# Slide 2 — Chennai Study Area & Open Data (Phase 1)
- **15 GCC Zones** (`Z01`–`Z15`, `434.33 km²`) & **200 Wards** (DataMeet `CC BY 4.0`).
- **Copernicus GLO-30 DEM** + **OSM Waterways** (`Adyar`, `Cooum`, `Buckingham Canal`) $\to$ composite susceptibility `[0.26–0.88]`.
- **WorldPop 2020** (`6.89M` residents) + **OSMnx Road Graph** (`317,164` edges; dry travel `3.8–67.5 min`).
- *See `paper/figures/fig1_geography.pdf`.*

---

# Slide 3 — Credible Ground-Truth Simulator (Phase 2)
- Calibrated to **2015 Chennai Floods** (`250–494 mm/24h`) and **Cyclone Michaung 2023** (`~468 mm/48h`).
- Single seeded RNG (`np.random.default_rng`) generates:
  - Spatially correlated NHPP true demand & dynamic road hysteresis closures.
  - Connectivity-skewed report loss, duplicates, false positives, & out-of-order delays.
- Ground-truth scorer enforces unit conservation & road-closure feasibility (`is_synthetic=True` everywhere).

---

# Slide 4 — Streaming Layer & Lite-Mode Equivalence (Phase 3)
- Redpanda/Kafka topics (`incidents`, `hazard`, `road_status`, `fleet`, `decisions`) + PyFlink / shared `OperationalStateEngine`.
- Bounded-out-of-orderness watermarks (`10 min`), allowed lateness (`15 min`), sliding-window deduplication (`12 min`, `950 m`).
- **CI Equivalence Test** confirms zero semantic drift between lite mode and serialized stream transport.

---

# Slide 5 — Ethical AI Estimator & Audit (Phase 4)
- **Gamma–Poisson Bias-Corrected Posterior** + **Mondrian Split-Conformal** intervals across Low/Mid/High connectivity groups.
- Low-connectivity bias cut from **`-1.225`** (Naive) to **`-0.020`** (Ours).
- Overall empirical 80%/90% coverage: **`0.796` / `0.907`** (vs Naive Low-group `0.679`).
- *See `paper/figures/fig2_estimation_audit.pdf`.*

---

# Slide 6 — Rolling-Horizon Stochastic Fair MILP (Phase 5)
- Solved at each trigger via **HiGHS** (`2.0 s` cap + deterministic fallback):
  - $K=25$ sampled conformal scenarios + $\text{CVaR}_{0.80}$ tail protection.
  - Max–min active-zone served ratio equity + travel delay + mid-operation switching penalty.
- **Pareto frontier** (`fig6_pareto_frontier.pdf`): CVaR dominates deterministic mean; $\lambda_{\text{fair}}=0.85$ achieves gap **0.552** at unmet **0.191**.

---

# Slide 7 — Main Results Across 8 Stress Scenarios (30 Seeds)
- **Baseline:** Unmet demand drops **0.510** (Greedy) / **0.354** (Conv.) $\to$ **0.163** (Ours, vs Oracle 0.145).
- **Strong Spatial Skew:** Max–min disparity drops **0.877** (Conv.) & **0.855** (Fair-Only) $\to$ **0.426** ($p_{\text{Holm}}=0.0000$).
- **Combined Worst-Case:** Unmet **0.317** (vs Greedy **0.733**), gap **0.707**.

---

# Slide 8 — Interaction & Ablation Findings
- **Naive Fairness Backfires:** `Fair-Only` without bias correction leaves unmet at **0.436** and gap at **0.855** under skew.
- **Ablations (`strong_spatial_skew`):** Removing bias correction increases unmet to **0.316** and gap to **0.848**; removing switching penalty spikes reassignments (`43.6` $\to$ `60.1`).
- *See `paper/figures/fig4_interaction_regimes.pdf` & `fig5_ablations.pdf`.*

---

# Slide 9 — Live Interactive Dashboard & Computational Realism
- Real-time **P95 solve time**: **285.5 ms** (baseline) to **305.0 ms** (worst-case), well below the `2000 ms` limit.
- React + MapLibre GL UI features synchronized **Compare Mode** (Greedy vs. Proposed), **Explainability Drawer**, **Fairness Audit**, and **1-Click Demo Mode**.

---

# Slide 10 — Limitations, Ethics & Reproducibility
- **Synthetic caveat:** Demand & connectivity indices are controlled research proxies, not real SDRF dispatch logs.
- **Human-in-the-loop:** Built strictly for transparent decision support with explicit uncertainty intervals.
- **One-Command Reproducibility:** `make reproduce` regenerates all Parquet results (`1740` runs in `966.9 s`), figures, and tables (`git` `uncommitted`).
