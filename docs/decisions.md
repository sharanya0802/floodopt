# Architectural & Modeling Decisions Log

This log records non-blocking design choices made during implementation, with rationale and tradeoffs.

## D-001: Python 3.11 & `uv` Package Management
- **Choice:** Use Python 3.11.15 managed via `uv` in `.venv/`, configured with `pyproject.toml` (`hatchling`, `ruff`, `mypy` strict mode, `pytest`).
- **Rationale:** Matches the recommended stack (`Python 3.11`) while ensuring reproducible dependency resolution and fast virtual environments on macOS arm64.

## D-002: Geographic Granularity — 15 GCC Zones (with 200-Ward Metadata)
- **Choice:** Model the 15 Greater Chennai Corporation (GCC) administrative zones as primary operational dispatch zones (`Z = 15`), while preserving the 200 GCC wards in `data/processed/` for fine-grained spatial aggregation and optional scaling experiments.
- **Rationale:** 15 zones align directly with GCC's flood-response command structure (North/Central/South regions, 15 zonal offices), allow interpretable zone-by-zone fairness audits, and keep rolling-horizon stochastic MILP solve times well within the 2–5 second real-time operational cap.

## D-003: Coordinate Reference System
- **Choice:** Store vector exports in WGS84 (`EPSG:4326`) for interoperability (MapLibre, GeoJSON) and perform all geometric distance, area, and road-network calculations in UTM Zone 44N (`EPSG:32644`, meters).
- **Rationale:** Prevents degree-to-meter distortion when computing polygon areas, waterway proximity, and shortest-path travel times.

## D-004: Open Data Sources for Phase 1
- **GCC Boundaries:** DataMeet `Municipal_Spatial_Data/Chennai/{Zones,Wards}.geojson` (CC BY 4.0).
- **Elevation (DEM):** Copernicus GLO-30 DEM (`N12_00_E080_00`, `N13_00_E080_00`, Copernicus open license) via AWS S3 public COGs, clipped to Chennai bounding box.
- **Population:** WorldPop 2020 India 1 km UN-adjusted / aggregated population raster (`ind_ppp_2020_1km_Aggregated.tif`, CC BY 4.0) clipped and zonally summed over GCC zones/wards.
- **Road Network & Waterways:** OpenStreetMap via `osmnx` (ODbL), cached locally in `data/raw/` so downstream runs are deterministic and offline-capable.

## D-005: Exclude Non-GCC Cantonment Enclave from Operational Zones
- **Choice:** Exclude the `St. Thomas Mount` cantonment polygon (`Zone_No == '-'`) present in DataMeet's `Zones.geojson`, retaining strictly the 15 official Greater Chennai Corporation zones (`Z01`–`Z15`).
- **Rationale:** St. Thomas Mount Cantonment is a separate defense/cantonment board rather than a GCC municipal zone; excluding it yields the canonical 15 GCC zones (`Z01` Thiruvottiyur through `Z15` Sholinganallur).

## D-006: Simulator Time Discretization & Deterministic RNG
- **Choice:** Simulate physical flood hydrology, continuous-timestamped rescue incidents, and delayed/out-of-order reports on `5 min` physical ticks over a configurable `360 min` (6-hour) storm window, aggregated into `15 min` decision epochs (`24 epochs`). Pass a single `numpy.random.Generator` seeded explicitly (`np.random.default_rng(seed)`) through every sub-process.
- **Rationale:** Fine `5 min` ticks preserve realistic rainfall/water-depth hysteresis and sub-epoch arrival lags while keeping a full scenario realization under ~20 ms, enabling 30-seed Monte Carlo evaluations across the Phase 6 experiment grid.

## D-007: Redpanda + Shared `floodopt.state` Core for PyFlink / Lite Equivalence
- **Choice:** Use Redpanda (`redpandadata/redpanda:v24.2.5`) as the lightweight Kafka-compatible broker in Docker Compose alongside Apache Flink 1.19 containers, and isolate all event-time watermark, allowed-lateness, deduplication, and trigger logic inside `src/floodopt/state/` invoked identically by both PyFlink/Kafka workers and the in-process lite runner.
- **Rationale:** Guarantees zero semantic divergence between streaming and lite modes while keeping local laptop memory usage low and avoiding a separate ZooKeeper cluster. Tradeoff: PyFlink runs in Python inside the stream worker rather than native JVM Java operators, trading microsecond JVM serialization overhead for single-codebase research parity.
