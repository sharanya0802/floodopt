# Data Provenance & Licenses

All datasets used in Phase 1 are open, publicly accessible, and cited below. Raw downloads are stored in `data/raw/` (gitignored) and processed outputs in `data/processed/`.

| Dataset | Source | URL / Identifier | License | How Used |
| :--- | :--- | :--- | :--- | :--- |
| **GCC Zones & Wards** | DataMeet Municipal Spatial Data | `https://github.com/datameet/Municipal_Spatial_Data/tree/master/Chennai` | CC BY 4.0 | 15 GCC administrative zones & 200 wards (`EPSG:4326`) |
| **Copernicus GLO-30 DEM** | European Space Agency / Sinergise on AWS | `s3://copernicus-dem-30m/Copernicus_DSM_COG_10_N1{2,3}_00_E080_00_DEM/` | Copernicus DEM License (Free & Open) | 30m surface elevation, low-lying fraction (`< 5m`, `< 3m`) |
| **WorldPop India 2020** | WorldPop / University of Southampton | `https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/IND/ind_ppp_2020_1km_Aggregated.tif` | CC BY 4.0 | Spatially disaggregated population counts per GCC zone & ward |
| **Chennai Road Graph & Waterways** | OpenStreetMap contributors via OSMnx | Overpass API (`place="Chennai, Tamil Nadu, India"`) | ODbL 1.0 | Drivable road network, travel times, Adyar/Cooum/Buckingham Canal geometries |

## Synthetic vs. Real Data Boundary
- **Real / Open Geographic Data (Phase 1):** Zone geometries, elevation, waterway alignments, road topology, and baseline population distribution.
- **Calibrated / Assumed Operational Inputs (Phase 1+):** Candidate rescue depot coordinates (placed at representative GCC zonal/fire-rescue hubs and documented in `configs/geo/chennai.yaml`), flooded-road speed degradation curve, and composite flood susceptibility weights.
