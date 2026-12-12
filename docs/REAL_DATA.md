# Real-data plan: sources, feasibility, bands, and how to run

Study area: Rudraprayag district, Uttarakhand. Period: 2015-01-01 to 2025-12-31 (config: `configs/real_data.yaml`).
Status (updated): the Phase 1 inventory, audit and decision gate have been run on real files (see `reports/results/`). Earth Engine exports, OSM and
modelling results are NOT done yet unless the corresponding files exist in `data/external/` and `reports/results/`. The build environment that wrote this
code could not reach Earth Engine or the data hosts, so anything not produced by your own run is untested. Every number you report must come from your own run.
Which pipeline to use (this Rudraprayag 1-km-grid track is the older one; the main track is `main.py` Phases 1-6): docs/INDEX.md.

## 1. Where each dataset comes from

Earth Engine (GEE) IDs are exact catalogue IDs. Check the catalogue page for the current end date and licence before citing
(Earth Engine data catalog: https://developers.google.com/earth-engine/datasets). Resolutions are native.

| Role | Dataset (provider) | Access / ID | Resolution, period | Licence / terms |
|---|---|---|---|---|
| **Labels** | NASA Global Landslide Catalog + COOLR (NASA GSFC) | https://gpm.nasa.gov/landslides/data.html (CSV/SHP export). Fields incl. `event_date`, `location_accuracy`, `landslide_trigger` | point events, media/report based, GLC "since 2007" | Page states citation requirements (Kirschbaum et al. 2010, 2015; Juang et al. 2019) and no licence text; ask landslide_support@nccs.nasa.gov if redistributing |
| Labels (check) | ISRO/NRSC Landslide Atlas of India 2023 and the Bhuvan landslide inventory | https://www.isro.gov.in/media_isro/pdf/LandslideAtlas_2023.pdf ; Bhuvan portal (NRSC) | satellite-interpreted inventory, reported to span 1998-2022 (press); polygon/point access must be verified | Government of India data policy; terms on Bhuvan. **Verify whether event dates exist** (the atlas may give year/season, not day, which would not support daily labels) |
| Labels (check) | GSI Bhukosh landslide inventory; Uttarakhand USDMA / ULMMC / DDMA Rudraprayag reports | https://bhukosh.gsi.gov.in ; https://usdma.uk.gov.in | varies; often road-section reports | Request in writing / RTI if not downloadable |
| Rainfall (primary) | CHIRPS v2 Daily (UCSB Climate Hazards Center) | GEE `UCSB-CHG/CHIRPS/DAILY` | 0.05 deg (~5.5 km), daily, 1981-present | Public domain (catalogue page); cite Funk et al. 2015, doi:10.1038/sdata.2015.66 |
| Rainfall (cross-check) | GPM IMERG V07 (NASA) | GEE `NASA/GPM_L3/IMERG_V07` | 0.1 deg, 30 min, 2000-present | NASA open data; cite Huffman et al. |
| Soil moisture | ERA5-Land daily aggregates (ECMWF/Copernicus C3S) | GEE `ECMWF/ERA5_LAND/DAILY_AGGR`, `volumetric_soil_water_layer_1` | 0.1 deg, daily | Copernicus licence (CC-BY style, attribution required) |
| Soil moisture | SMAP L4 (NASA) | GEE `NASA/SMAP/SPL4SMGP/008`, `sm_surface` | 9 km, 3-hourly, 2015-03 onward | NASA open data |
| Terrain | Copernicus DEM GLO-30 (ESA) | GEE `COPERNICUS/DEM/GLO30` | 30 m | Copernicus DEM licence (free, attribution) |
| Terrain QA | SRTM v3 (NASA/USGS) | GEE `USGS/SRTMGL1_003` | 30 m | Public domain; used only to check DEM agreement |
| Hydrology | MERIT Hydro (Yamazaki et al.) | GEE `MERIT/Hydro/v1_0_1` (`upa`) | ~90 m | CC-BY-NC 4.0 (**non-commercial; fine for coursework**, check before any other use) |
| Optical | Landsat 8/9 Collection 2 Level 2 (USGS) | GEE `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` | 30 m, 16 d, 2013/2021-present | Public domain |
| Optical | Sentinel-2 L2A harmonised (ESA) + Cloud Score+ (Google) | GEE `COPERNICUS/S2_SR_HARMONIZED`, `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | 10-20 m, 5 d | Copernicus licence; Cloud Score+ per catalogue page |
| Land cover | ESA WorldCover v200 (2021); Dynamic World v1 (Google/WRI) | GEE `ESA/WorldCover/v200`, `GOOGLE/DYNAMICWORLD/V1` | 10 m | CC-BY 4.0 (check each catalogue page) |
| Forest loss | Hansen Global Forest Change (UMD) | GEE `UMD/hansen/global_forest_change_2024_v1_12` (use 2023_v1_11 if 2024 is absent) | 30 m, annual | CC-BY 4.0 |
| Built-up | GHSL built-up surface R2023A (JRC) | GEE `JRC/GHSL/P2023A/GHS_BUILT_S` | 100 m, 5-year epochs | CC-BY 4.0 (JRC) |
| Roads | OpenStreetMap (Overpass API) | `scripts/fetch_osm_roads.py` | vector, current snapshot | ODbL 1.0, attribution (c) OpenStreetMap contributors |
| Boundary | FAO GAUL 2015 level 2 | GEE `FAO/GAUL/2015/level2` | vector | FAO terms; replace with Survey of India or your own asset if you have it (`--region-asset`) |
| Seismic (optional) | USGS ComCat | `scripts/fetch_usgs_quakes.py` | events M>=3 | Public domain |

**Not available in any of the above and important:** lithology/geology (GSI geological maps, must be digitised or requested), soil depth/type, ground-based rain gauges (IMD), and point-in-time road-construction dates.

## 2. Feasibility verdict (what is established and what is not)

**Established from sources checked while writing this:**
- The ISRO/NRSC Landslide Atlas 2023 (reported by Down To Earth) names Rudraprayag and Tehri Garhwal as the most landslide-prone districts in India, so there *is* a landslide signal here. The same report gives Uttarakhand totals (11,219 landslides, 1988-2022) but I did not find a Rudraprayag-only count or per-event dates. That is the first thing to check in the atlas / Bhuvan data.
- NASA COOLR/GLC is an event catalogue compiled from news and reports; the download page lists a `location_accuracy` field only implicitly (fields are not described on the page), so inspect the CSV.

**Not established (needs your audit; I could not download the inventory):**
- The count of dated, accurately located events inside Rudraprayag for 2015-2025. Run `python scripts/build_real_panel.py audit` (section 4); it prints events at 1/5/10/25 km accuracy cut-offs.
- My expectation, flagged as an expectation and not a measurement: a media-based catalogue yields at most tens of events for one district over ten years, and fewer at 1 km accuracy. Rules of thumb used by the gate in `training/run_real.py`: under 150 positives = results labelled EXPLORATORY; under ~100 = deep models (CNN/LSTM/fusion) are not defensible.

**Known problems with these labels, and what the code does about them**

| Problem | Why it matters | Mitigation in this repo | What it cannot fix |
|---|---|---|---|
| Road/reporting bias: slides are reported where people travel | Model learns "near road", not "unstable slope" | `road_bias_report` (Mann-Whitney vs all cells); negatives reweighted to match positives' road distance (`panel.road_bias_control`); road-only model `X_road_only` as a bias detector; primary feature set R3 excludes road distance; R4 shows what it adds | Landslides in unpopulated terrain remain unlabelled negatives |
| Location accuracy (1-250 km in GLC) | A 10 km-uncertain point cannot be assigned to a 1 km cell | only events with `location_accuracy <= max_location_accuracy_km` (default 1) are used; unknown accuracy is excluded | Fewer events |
| Date accuracy and timezone | CHIRPS days are UTC; reports are local; +/-1 day errors | windows end on event day; 60-day lag series exported so you can test offsets | Reports of a slide days after it happened |
| Negatives are "no record", not "no landslide" | label noise | +/-3 day exclusion around events (same and adjacent cells); report as PU-like noise | Unreported events inside negatives |
| Class imbalance | Real prevalence is tiny | negatives sampled at 10:1 (configurable); PR-AUC, recall@top-k used, not accuracy; scores are relative risk, not probabilities | Absolute probabilities need prior correction (`evaluation.metrics.prior_shift`) and still depend on assumptions |
| Rain-triggered vs other triggers | Earthquake / construction slides have no rain signal | `labels.keep_triggers` filter; failure analysis reports recall when rain is below median | |

**Verdict template (fill after the audit):**
- >= 150 usable positives, spread over >= 5 years and several blocks: tabular RF/XGB comparison is feasible; report with intervals.
- 50-150: report baselines and RF/LR only, as exploratory; do not claim a model ranking.
- < 50: modelling is not supportable. Say so, report the audit, and widen the region (Garhwal combined, see `scripts/m0_label_audit.py`), or switch to susceptibility mapping against a polygon inventory (NRSC/GSI) which does not need event dates.

## 3. Band and feature selection (what and why)

Optical bands are used only to build indices, each with a stated physical reason and a check in `outputs/reports/feature_quality.md`:

| Feature | Formula (Landsat 8/9 / Sentinel-2) | Why it is relevant | Main caveat |
|---|---|---|---|
| NDVI | (NIR-Red)/(NIR+Red) : B5,B4 / B8,B4 | vegetation cover; root reinforcement | saturates in dense forest; monsoon clouds |
| NBR | (NIR-SWIR2)/(NIR+SWIR2) : B5,B7 / B8,B12 | sensitive to disturbance and bare/burnt ground | same cloud limits |
| NDMI | (NIR-SWIR1)/(NIR+SWIR1) | canopy/soil water content | correlated with NDVI |
| NDWI | (Green-NIR)/(Green+NIR) | surface water / wet slopes (computed, excluded from default sets; tested for redundancy) | can respond to shadow |
| BSI | ((SWIR1+Red)-(NIR+Blue))/((SWIR1+Red)+(NIR+Blue)) | exposed soil, old scars | confounded by built-up/rock |
| dNDVI, dNBR | current composite minus composite one year earlier | slow disturbance, **not** the event (composites end 30 days before the sample date) | need >= 1 valid scene in each window; `n_valid` exported |
| Slope, aspect (sin/cos), curvature, TWI, relief | from GLO-30 (30 m), TWI uses MERIT upstream area | gravitational driving force, convergence, wetness | DEM resolution vs small slides; TWI here is an approximation; aspect must be circular encoded |
| Rain windows 1-60 d, API(k=0.9) | from CHIRPS daily | antecedent wetness + trigger intensity | 5 km pixel vs 1 km cell, orographic rain underestimated; IMERG exported as cross-check |
| Soil moisture | ERA5-Land L1 (0-7 cm), SMAP L4 | pore-pressure proxy | coarse (9-11 km), model-based |
| Land cover / built / forest loss | WorldCover, GHSL, Hansen (time-aware) | anthropogenic disturbance | GHSL epochs are 5-yearly; 2020 epoch not used for earlier dates |

Checks that run automatically (`data_real/quality.py` -> `outputs/reports/feature_quality.md`): missing fraction, availability by year (shows Sentinel-2 absence before ~2019), constant features, Spearman pairs >= 0.9, VIF, and single-feature AUC (anything above ~0.9 must be investigated as leakage or bias). Cloud masking: Landsat QA_PIXEL bits (cloud, shadow, dilated cloud, snow); Sentinel-2 Cloud Score+ `cs_cdf >= 0.6`. Landsat is the default optical source because it covers the full period; Sentinel-2 (`s2_*`) is exported for the period where it exists and is not in the default feature sets.

**Time-leakage rules built in:** optical composites end `optical_gap_days` (30) before the sample date; Hansen loss uses years <= year-1; GHSL epoch is the latest not after the date; the landslide scar can therefore not appear in features.

## 4. How to run (your machine; I could not run these)

1. Earth Engine: sign up for a Google Cloud project with the Earth Engine API enabled (noncommercial/education registration). In a terminal: `pip install earthengine-api` then `earthengine authenticate` (browser sign-in; do not share tokens).
2. `python gee/01_export_static_cells.py --project YOUR_PROJECT --dry-run` (prints cell count and the first row); drop `--dry-run` to export. Download `rudraprayag_static_cells.csv` from Drive to `data/external/`.
3. `python scripts/fetch_osm_roads.py --cells data/external/rudraprayag_static_cells.csv --out data/external/cells_with_roads.csv`
4. Download the landslide inventory CSV to `data/raw/landslide_inventory.csv`; edit `labels.columns` in the config to match its header.
5. `python scripts/build_real_panel.py audit --cells data/external/cells_with_roads.csv` and read `outputs/reports/label_audit.md`. **Stop here if usable positives are < 50.**
6. `python scripts/build_real_panel.py points --cells ...`, then upload `data/processed/panel_points.csv` as an Earth Engine table asset (Code Editor > Assets > New > CSV upload; set `latitude`/`longitude` as numeric, `date` as string).
7. `python gee/02_export_event_features.py --project YOUR_PROJECT --points users/YOU/panel_points --dry-run`, then without `--dry-run`. Per-year CSVs land in Drive; put them in `data/external/`. This can take hours for thousands of rows; it is chunked by year.
8. (optional) `python scripts/fetch_usgs_quakes.py` then pass `--quakes data/external/quakes.csv` at merge.
9. `python scripts/build_real_panel.py merge --cells data/external/cells_with_roads.csv` -> `data/processed/real_panel.csv` and `outputs/reports/feature_quality.md`.
10. `python training/run_real.py [--lstm]` -> `outputs/reports/real_results.md`.

**Honesty about the GEE scripts:** they were checked for syntax and API-name existence only. They have not been executed. Expect to fix small errors on the first dry run (band names change between catalogue versions; the Hansen and GHSL ids especially). Send me the error text and I will fix it.

## 5. Models on real data (what changed and why)

- RF, XGBoost and logistic regression run over feature ladders R0..R4/S0 (`feature_engineering/real_features.py`), with imputer/scaler fitted in the training fold only and Platt calibration fitted inside each training fold.
- Baselines always reported next to models: no-skill prior, 3-day/7-day/1-day/API rainfall-only scores (threshold-free), rain-only LR (R0), road-only model.
- Splits: 5-fold spatial block CV (10 km blocks, shuffled) and leave-one-year-out; pooled out-of-fold predictions; spatial block bootstrap CIs; paired differences against the 3-day rainfall baseline.
- LSTM (`--lstm`): 60-day CHIRPS sequence + three static terrain values, tiny net, same folds. CNN and fusion are **not** run on real data: no real image chips are exported, and with this few events a CNN will memorise. Enable only when positives >= ~300 and chips are exported; this is a deliberate scope decision, not an omission.
- "Accurate" is defined as: out-of-fold PR-AUC and recall@top-k above the rainfall baseline with a paired interval excluding 0, in both spatial and temporal schemes, plus calibration error reported on the sampled prevalence. A high headline number alone is not accepted by the report format.
