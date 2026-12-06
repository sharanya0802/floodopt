# 2-Minute Live Dashboard Demo Script

**Audience:** University faculty / research reviewers  
**Setup:** Run `make serve-api` and `make serve-web`, open `http://localhost:5173`.

---

### [0:00 – 0:25] Framing & Open Geography
- Point to the amber **`SYNTHETIC DATA`** badge at the top right: *"All terrain, roads, waterways, and WorldPop demographics are real open Chennai data; all demand streams and dispatch runs are controlled synthetic experiments."*
- Dismiss or click **Start 1-Click Demo** inside the welcome overlay.

### [0:25 – 0:55] The Information-Skew Problem (Compare Mode)
- As playback begins in **Compare Mode** (`Greedy` left vs. `Proposed` right), toggle the map layer to **Reporting Coverage**:
  - *"Notice the northern zones (`Z01`, `Z02`, `Z06`) appear red—reporting coverage is under 45%, while central zones exceed 85%."*
- At **Epoch 7 (`t = 90 min`)**, the scripted **demand surge** hits northern zones (`Z01, Z02, Z06`), followed by **road closures** at **Epoch 10 (`t = 135 min`)** (zones outlined in red).
- Point to the bottom live chart: *"Greedy chases loud central reports, leaving northern unmet demand high and driving the max–min disparity gap upward."*

### [0:55 – 1:30] Explainable Fair Optimization
- Pause playback around **Epoch 15** and switch map layer back to **Demand** or **Uncertainty**.
- Click any green unit or orange assignment line heading into a northern zone to open the **Explainability Drawer**:
  - *"Here we see the exact Bayesian + Mondrian conformal demand estimate `[q10, q90]`, travel time, and why the fairness constraint boosted this zone over a higher-reporting central alternative."*

### [1:30 – 2:00] Fairness Audit & Reproducible Results
- Click **Fairness Audit** in the top navigation:
  - *"Across 15 held-out seeds, naive counts under-predict low-connectivity zones and under-cover nominal 80% intervals, while our estimator removes the bias and calibrates coverage across all groups."*
- Click **Research Results**:
  - *"Finally, all scenario comparison tables with 95% bootstrap CIs and the CVaR vs. deterministic Pareto frontier load straight from `results/*.parquet`, reproducible in one command via `make reproduce`."*
