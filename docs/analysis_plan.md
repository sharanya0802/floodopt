# Pre-Registered Statistical & Experimental Analysis Plan

This document freezes the primary hypotheses, scenario grid, evaluation metrics, ablation structure, and statistical testing protocol **before** executing the full Phase 6 experiment grid.

## 1. Primary Hypotheses
- **H1 (Equity under Connectivity Skew):** Under spatially skewed report loss (`strong_spatial_skew`, `combined_worst_case`), integrating reporting-bias correction, Bayesian/conformal demand uncertainty, and fairness-constrained rolling-horizon optimization (`proposed`) significantly reduces **max–min served ratio disparity** ($\Delta r$) and **Gini coefficient**, and raises **worst-zone served fraction** ($r_{\min}$), compared with `greedy`, `conventional`, and `fairness_only` (which uses fairness constraints on biased naive counts).
- **H2 (Efficiency without Degradation):** `proposed` maintains or reduces **unmet rescue demand fraction** relative to `conventional` and `fairness_only` under incomplete/noisy streams, while remaining within an acceptable distance of the unattainable `oracle` upper bound.
- **H3 (Operational Stability & Real-Time Feasibility):** The switching penalty ($\lambda_{\text{switch}}$) reduces unnecessary mid-operation unit reassignments without degrading unmet demand, and median/P95 HiGHS MILP solve times remain well below the `2.0 s` real-time cap.
- **H4 (Interaction Regimes):** Fairness constraints help most when low-connectivity zones face severe hazard under-reporting, whereas under tight fleet capacity (`low_fleet`) or uniform reporting (`baseline`), aggressive fairness weights trade a measurable efficiency cost that stochastic uncertainty modeling mitigates.

## 2. Scenario Grid & Sample Size
- **Scenarios (8 stress regimes):**
  1. `baseline`: default Cyclone Michaung calibrated profile (`report_loss=0.25, skew=0.75, fleet=16`)
  2. `high_report_loss`: `report_loss=0.55, skew=0.75`
  3. `strong_spatial_skew`: `report_loss=0.35, skew=1.40`
  4. `delayed_events`: `delay_mean=14.0, delay_std=9.0, out_of_order_prob=0.50`
  5. `demand_surge`: `surge_magnitude=3.2, surge_duration=90.0`
  6. `road_closures`: `closure_count=4, closure_duration=150.0`
  7. `low_fleet`: `fleet_size=10` (severe resource scarcity)
  8. `combined_worst_case`: `report_loss=0.50, skew=1.30, delay_mean=12.0, out_of_order=0.45, surge=2.8, closure_count=4, fleet=12`
  (Plus `flood_2015` profile check in `--quick` / robustness!)
- **Sample Size:**
  - Full mode (`make reproduce`): **30 common-random-number seeds** per scenario (`seeds 42..71`) across all 5 methods (`1,200` main runs) + 6 ablation configurations on `baseline`, `strong_spatial_skew`, and `combined_worst_case` (`540` ablation runs) = `1,740` total runs.
  - Quick mode (`make reproduce-quick`): **5 seeds** per scenario (`seeds 42..46`).

## 3. Statistical Testing & Negative-Result Protocol
- Report sample means with **95% percentile bootstrap confidence intervals** (`1,000` bootstrap resamples).
- Paired comparisons (`proposed` vs. `greedy`, `conventional`, `fairness_only`) use **two-sided Wilcoxon signed-rank tests** across paired seeds within each scenario.
- Adjust $p$-values across comparisons using **Holm–Bonferroni** family-wise error control ($\alpha = 0.05$) and report **Cliff's delta / rank-biserial correlation** effect sizes.
- **Negative-result protocol:** Any component or ablation that fails to improve or degrades a metric is retained in the final tables/figures and analyzed transparently.
