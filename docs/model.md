# Rolling-Horizon Stochastic & Fairness-Aware Optimization Model

This document specifies the mathematical optimization model solved at each decision epoch $t$ (or stream trigger) in `floodopt.optimize`.

## 1. Sets and Parameters

| Symbol | Meaning | Source / Config |
| :--- | :--- | :--- |
| $Z$ | Set of operational zones (`Z01`–`Z15`, $\|Z\| = 15$) | Phase 1 GCC geometry |
| $U$ | Set of rescue units ($\|U\| = \text{fleet\_size}$) | Phase 2 / stream telemetry |
| $U_t^{\text{free}} \subseteq U$ | Units available for assignment at start of epoch $t$ | Operational state |
| $\Omega = \{1,\dots,K\}$ | Sampled demand scenarios drawn from estimator $\hat{d}_{zt}$ | Phase 4 (`K` configurable, `20–100`) |
| $D_{zt}^{(k)} \ge 0$ | Demand realization in zone $z$ at epoch $t$ under scenario $k \in \Omega$ | `ZoneDemandEstimate.sample_scenarios` |
| $\tau_{uzt} \in \mathbb{R}_{\ge 0} \cup \{\infty\}$ | Travel time (min) from unit $u$'s current location to zone $z$ | Dynamic flooded road graph |
| $c_u > 0$ | Rescue capacity served per epoch upon arrival | `configs/sim/default.yaml` |
| $w_z \ge 1$ | Zone urgency weight | Observed urgency / susceptibility |
| $x_{u,z,t-1} \in \{0,1\}$ | Prior epoch assignment of unit $u$ to zone $z$ | Warm-start / commitment state |
| $\hat{S}_{z,t-1}, \hat{D}_{z,t-1}$ | Cumulative served and estimated demand through $t-1$ | Rolling state |
| $\lambda_{\text{delay}}, \lambda_{\text{switch}}, \lambda_{\text{fair}}$ | Objective weights for travel delay, switching, and fairness | `configs/optimizer/default.yaml` |
| $\beta_{\text{cvar}}, \alpha_{\text{cvar}}$ | CVaR tail-risk weight and confidence level (e.g., $\alpha=0.80$) | `configs/optimizer/default.yaml` |
| $\delta$ | Optional max-min served-ratio disparity bound | `configs/optimizer/default.yaml` |

## 2. Decision Variables

- $x_{uzt} \in \{0, 1\}$ for $u \in U_t^{\text{free}}, z \in Z$: binary assignment of unit $u$ to zone $z$ at epoch $t$. Unavailable units ($u \notin U_t^{\text{free}}$) remain fixed on their active transit/mission, and infeasible closed routes ($\tau_{uzt} = \infty$) are fixed to $x_{uzt} = 0$.
- $s_{zt}^{(k)} \ge 0$ and $m_{zt}^{(k)} \ge 0$: served and unmet demand in zone $z$ under scenario $k \in \Omega$.
- $r_z \in [0, 1]$: expected cumulative-plus-current served ratio in active-need zone $z \in Z_t^+$.
- $\eta \in \mathbb{R}$, $\xi^{(k)} \ge 0$: Rockafellar–Uryasev auxiliary variables for Conditional Value-at-Risk ($\text{CVaR}_\alpha$) of weighted unmet demand across scenarios.
- $r_{\min} \in [0, 1]$, $r_{\max} \in [0, 1]$, $d_{zz'} \ge 0$: auxiliary fairness variables for worst-zone ratio, disparity gap, or Gini deviation.

## 3. Core Constraints

1. **Unit Assignment & Road Closure Feasibility:**
   $$\sum_{z \in Z} x_{uzt} \le 1 \quad \forall u \in U_t^{\text{free}}; \qquad x_{uzt} = 0 \quad \text{if } \tau_{uzt} = \infty$$
2. **Scenario Demand Balance (exact linearization of $s_{zt}^{(k)} = \min(D_{zt}^{(k)}, \sum_u c_u x_{uzt})$):**
   $$s_{zt}^{(k)} + m_{zt}^{(k)} = D_{zt}^{(k)}, \qquad s_{zt}^{(k)} \le \sum_{u \in U_t^{\text{free}}} c_u \gamma_{uzt} x_{uzt}, \qquad s_{zt}^{(k)}, m_{zt}^{(k)} \ge 0$$
   where $\gamma_{uzt} = \mathbb{1}[\tau_{uzt} < \infty] \cdot \max(0.25, 1 - 0.5 \cdot \max(0, \tau_{uzt} / \text{epoch\_min} - 1))$ softly discounts multi-epoch travel delay within the current planning step.
3. **CVaR Tail Risk:**
   $$\xi^{(k)} \ge \sum_{z \in Z} w_z m_{zt}^{(k)} - \eta, \qquad \xi^{(k)} \ge 0 \quad \forall k \in \Omega$$
   $$\text{CVaR}_\alpha = \eta + \frac{1}{(1 - \alpha) K} \sum_{k=1}^K \xi^{(k)}$$
4. **Expected Cumulative Served Ratio per Active-Need Zone ($z \in Z_t^+$):**
   $$r_z = \frac{\hat{S}_{z,t-1} + \frac{1}{K}\sum_{k=1}^K s_{zt}^{(k)}}{\max(\hat{D}_{z,t-1} + \bar{d}_{zt}, 1.0)}$$

## 4. Fairness Formulations (`fairness_mode`)

All three geographic-equity formulations are implemented and configurable:
- **`max_min` (Max–Min Service Ratio):** Maximize the worst-zone served ratio $r_{\min} \le r_z$ ($\forall z \in Z_t^+$), minimizing $F_{\text{fair}} = 1 - r_{\min}$ (scaled by total active-zone need so $\lambda_{\text{fair}}$ remains scale-consistent).
- **`disparity_bound` (Bounded Ratio Gap):** Enforce $r_{\max} - r_{\min} \le \delta + \sigma_{\text{gap}}$ with soft penalty on excess disparity $\sigma_{\text{gap}} \ge 0$ (preventing artificial infeasibility when road closures isolate a zone) plus $F_{\text{fair}} = (r_{\max} - r_{\min}) + 5.0\,\sigma_{\text{gap}}$.
- **`gini` (Pairwise Gini / Alpha-Shortfall):** Penalize pairwise absolute differences $d_{zz'} \ge r_z - r_{z'}$, $d_{zz'} \ge r_{z'} - r_z$, with $F_{\text{fair}} = \frac{1}{|Z_t^+|^2} \sum_{z < z'} d_{zz'} + 0.5 (1 - r_{\min})$.

## 5. Rolling-Horizon Objective & Engineering Guarantees

$$\min \;\; \frac{1}{K}\sum_{k=1}^K \sum_{z \in Z} w_z m_{zt}^{(k)} + \beta_{\text{cvar}}\,\text{CVaR}_\alpha + \lambda_{\text{delay}} \sum_{u,z} \tau_{uzt} x_{uzt} + \lambda_{\text{switch}} \sum_{u \in U_t^{\text{free}}} \left(1 - \sum_{z : x_{u,z,t-1}=1} x_{uzt}\right) + \lambda_{\text{fair}} W_{\text{scale}} F_{\text{fair}}(r)$$

- Solved at each trigger via **HiGHS** (`scipy.optimize.milp`) with a hard `time_limit_s` cap (`2.0 s` default).
- Only the first-stage decision $x_{uzt}$ is committed; solver runtime, status, and optimality gap are logged.
- If HiGHS exceeds the time cap without a feasible incumbent, a deterministic greedy-feasible fallback executes immediately and logs `used_fallback=True`.
