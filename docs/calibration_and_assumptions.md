# Flood Simulator Calibration vs. Assumptions

This document records **what is calibrated from published historical data** versus **what is synthetically modeled or assumed** in Phase 2 (`floodopt.sim`). Every simulated event stream and outcome is clearly tagged `is_synthetic=True` and must never be presented as real-world operational measurement.

## 1. Calibrated Inputs (Anchored to Published Data)

| Component | Real / Published Reference | How Used in `floodopt.sim` |
| :--- | :--- | :--- |
| **Zone Geometry, Area, Population** | DataMeet GCC `Zones.geojson` (CC BY 4.0) & WorldPop 2020 (`6,893,641` total across 15 zones) | Base population exposure scaling per zone in the demand arrival rate. |
| **Elevation & Waterway Proximity** | Copernicus GLO-30 DEM & OSM Adyar/Cooum/Buckingham Canal | Composite `susceptibility` `[0.26–0.88]` drives water-depth accumulation and edge closure susceptibility. |
| **Dry & Baseline Road Travel Times** | OpenStreetMap drivable graph (`317,164` edges) | Baseline `depot_to_zone` and `zone_to_zone` travel-time matrices (minutes). |
| **Cyclone Michaung (Dec 2023) Rainfall** | IMD observations: ~250 mm in 24 h (Meenambakkam) and ~468.5 mm in 48 h (Nungambakkam); severe waterlogging in North/Central pockets (`Z01–Z03, Z06`) & Pallikaranai/Adyar (`Z13–Z14`) | Calibrates the default `michaung_2023` hyetograph (peak rainfall intensity ~45–55 mm/h over stalled storm window) and spatial rain-band focus. |
| **December 2015 Chennai Floods** | IMD observations: 250–494 mm/24 h (Tambaram/Chennai); severe Adyar/Cooum overflow & Velachery/Pallikaranai/Alandur inundation (`Z09, Z10, Z12–Z15`) | Calibrates the `flood_2015` scenario profile (higher peak intensity ~65–75 mm/h and southern/river-corridor vulnerability weights). |

## 2. Assumed / Synthetic Modeling Choices (Not Empirical Ground Truth)

- **True Rescue Demand Rates (`demand_process.py`):** Exact household rescue-request arrival rates per mm of flood depth and urgency mix (`1..3`) are synthetic, calibrated so total citywide rescue demand during a 6-hour peak storm window creates realistic resource contention for a 12–24 unit rescue fleet (`~150–400` rescue requests).
- **Zone Connectivity Proxy (`connectivity`):** Official ward-level smartphone/social-media rescue-reporting rates during Chennai floods are not publicly available at GCC-zone resolution. We assign a reproducible, explicitly documented synthetic connectivity index `[0.35–0.92]` correlated with inner/IT-corridor density (`Z08, Z09, Z10, Z13, Z15` higher; `Z01, Z02, Z03, Z04, Z06` lower) so the fairness audit can test reporting-bias correction under controlled skew.
- **Observation Noise & Delays:** Report loss, spatial skew exponent, log-normal reporting delay, duplicate multiplicity, spatial location jitter, false positives, and out-of-order arrival probabilities are controlled experimental knobs (`configs/sim/default.yaml`).
- **Dynamic Road Closures & Hysteresis:** Road corridors close when local flood depth crosses `closure_depth_m` (default `0.45 m`) and reopen only after receding below `reopen_depth_m` (`0.30 m`), with travel times inflating nonlinearly with water depth (`1 + alpha * depth^beta`).
- **Fleet & Service Dynamics:** Rescue units start at configured candidate depots (`D1–D6`), serve up to `unit_capacity_per_epoch` demand units per 15-minute epoch upon arrival, and cannot traverse closed links.
