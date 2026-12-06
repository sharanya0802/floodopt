# Evaluation, Uncertainty, and Fairness Metrics Specification

All metrics below are computed on synthetic ground truth (`is_synthetic=True`) and are explicitly partitioned into **estimation quality**, **uncertainty calibration**, **operational service**, and **geographic equity** dimensions.

## 1. Demand Estimation & Calibration Metrics (Phase 4)

Let $D_{z,t}$ be true rescue demand in zone $z$ during epoch $t$, $\hat{\mu}_{z,t}$ the predicted mean demand, and $[\hat{L}_{z,t}^{(1-\alpha)}, \hat{U}_{z,t}^{(1-\alpha)}]$ the nominal $(1-\alpha)$ prediction interval (for $1-\alpha \in \{0.80, 0.90\}$).

- **Mean Absolute Error (MAE):**
  $$\text{MAE}_g = \frac{1}{|Z_g| T} \sum_{z \in Z_g} \sum_{t=1}^T |\hat{\mu}_{z,t} - D_{z,t}|$$
- **Signed Reporting/Estimation Bias:**
  $$\text{Bias}_g = \frac{1}{|Z_g| T} \sum_{z \in Z_g} \sum_{t=1}^T (\hat{\mu}_{z,t} - D_{z,t})$$
  Negative bias indicates systematic **under-estimation** (typical of naive report counts in low-connectivity zones).
- **Empirical Coverage & Coverage Gap:**
  $$\text{Cov}_g(1-\alpha) = \frac{1}{|Z_g| T} \sum_{z \in Z_g} \sum_{t=1}^T \mathbb{1}\!\left[\hat{L}_{z,t}^{(1-\alpha)} \le D_{z,t} \le \hat{U}_{z,t}^{(1-\alpha)}\right], \qquad \text{CovGap}_g = |\text{Cov}_g(1-\alpha) - (1-\alpha)|$$
- **Connectivity Groups ($Z_g$):**
  - **Low:** connectivity $< 0.50$ (`Z01, Z02, Z03, Z04, Z06`)
  - **Mid:** $0.50 \le \text{connectivity} < 0.75$ (`Z05, Z07, Z11, Z12`)
  - **High:** connectivity $\ge 0.75$ (`Z08, Z09, Z10, Z13, Z14, Z15`)

## 2. Operational & Geographic Fairness Metrics (Phases 5–6)

Let $D_z = \sum_t D_{z,t}$ be total true demand in zone $z$, $S_z = \sum_t s_{z,t} \le D_z$ be total served demand, and $Z^+ = \{z \in Z : D_z > 0\}$ be zones with positive true need. Define zone $z$'s served fraction as:
$$r_z = \frac{S_z}{D_z} \in [0, 1] \qquad \forall z \in Z^+$$

- **Unmet Rescue Demand (count and fraction):**
  $$M = \sum_{z \in Z} (D_z - S_z), \qquad f_{\text{unmet}} = \frac{M}{\sum_{z \in Z} D_z}$$
- **Worst-Zone Served Fraction:** $r_{\min} = \min_{z \in Z^+} r_z$ (higher is fairer).
- **Max–Min Served Ratio Gap:** $\Delta r = \max_{z \in Z^+} r_z - \min_{z \in Z^+} r_z$ (lower is fairer).
- **Gini Coefficient of Served Fractions:**
  $$\text{Gini}(\{r_z\}_{z \in Z^+}) = \frac{2 \sum_{i=1}^{|Z^+|} i\, r_{(i)}}{|Z^+| \sum_{i=1}^{|Z^+|} r_{(i)}} - \frac{|Z^+| + 1}{|Z^+|}$$
  where $r_{(1)} \le \dots \le r_{(|Z^+|)}$.
- **Secondary Operational Metrics:** Median and 90th-percentile rescue response time (min), mid-operation unit reassignment count, optimization solve-time distribution (ms), optimality gap, and stream end-to-end latency.

> **Fairness Scope & Limits:** Fairness here measures *geographic equity of service relative to true need* ($r_z$ across GCC zones). It does not capture intra-zone household vulnerability disparities (e.g., medical frailty or multi-story vs. ground-level flooding within a zone), which remain an explicit limitation discussed in the paper.
