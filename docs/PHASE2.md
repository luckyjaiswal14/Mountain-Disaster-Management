# Phase 2: geospatial processing (no model training)

Scope decision (from you): proceed under the `permissive` gate scenario. Everything downstream is **EXPLORATORY**, validated with spatial-block / event-cluster splits, and the inventory licence caveat (docs/PHASE1.md) stays attached.

## What exists
```
src/features/rainfall_features.py      1/3/7/15/30-day sums, intensity (mm/day), antecedent (t-3..t-29), API, wet days; end_offset 0 or 1
src/features/terrain_features.py       Horn slope/aspect, Zevenbergen-Thorne curvature, TWI (offline DEM route, tested)
src/features/anthropogenic_features.py road distance, road density (1 km), settlement distance, settlements within 5 km (OSM)
src/data/preprocess.py                 event selection, merge of feature blocks, availability report
scripts/fetch_osm.py                   Overpass download (run by you)
gee/10_static_point_features.py        terrain, hydrology, WorldCover fractions, GHSL built-up at points (run by you)
gee/11_point_rain_series.py            60 daily CHIRPS + IMERG lags per point (run by you)
python main.py phase2                  writes the point files, merges whatever exists, writes reports/results/feature_availability.md
```
The Earth Engine scripts compile but have **not been executed** (no access in the build sandbox); collection ids, e.g. `JRC/GHSL/P2023A/GHS_BUILT_S/2020`, must be confirmed on first run.

## Run order (your machine)
```
python main.py phase1 && python main.py phase2        # -> data/processed/gee_points_events.csv (461 events in the latest local run, permissive scenario; the number changes with the inventory)
python scripts/fetch_osm.py                           # -> data/external/osm/roads.json, places.json
earthengine authenticate                              # once; browser sign-in, never share the token
python gee/11_point_rain_series.py --project YOUR_PROJECT
python gee/10_static_point_features.py --project YOUR_PROJECT
# when Drive exports finish, download into data/external/gee/ :
#   point_rain_series_*.csv, static_terrain.csv, static_hydro.csv, static_landcover.csv, static_ghsl.csv
python main.py phase2                                 # -> features_*.csv, phase2_event_features.csv, feature_availability.md
python -m pytest -q tests/test_phase1_inventory.py tests/test_phase2_features.py
```
Expected: one row per event in each export (461 in the latest local run); `phase2_event_features.csv` with ~10 id columns plus rainfall (2 products x 15 columns), terrain/hydro, land cover, built-up and the four OSM columns. Check the NaN table in `feature_availability.md`: CHIRPS/IMERG NaN or an all-zero lag block means the date/units need inspection before Phase 3.

## Method notes and limits
* Rainfall windows end on the event day (event-day classification). `end_offset_days=1` is available for a later strict day-ahead experiment; no lead-time claim is made.
* Rain products use UTC days while event dates are local; 5-10 km pixels smooth mountain rainfall; IMERG V07 starts 2000-06. Both products are exported so their agreement can be reported.
* Intensity is mean mm/day. Kanungo & Sharma (2014) and Saha & Bera (2024) thresholds use their own units/durations; verify against the papers in Phase 4 before applying.
* Land cover (2021) and GHSL (2020) are single-year snapshots applied to 2005-2025 events. Time-varying NDVI with the 30-day gap and soil moisture are Phase 3.
* OSM is a current snapshot, incomplete in places, and road proximity encodes reporting bias; it is kept separate so the road-only and bias experiments (Phase 6) remain possible.
* Curvature from GEE is a Laplacian proxy (sign/rank only); TWI is approximate (MERIT area over Copernicus slope).
* Not obtained: lithology/geology and a static susceptibility prior (baseline 3). You need to choose a published susceptibility map and check its licence; lithology would come from GSI/Bhukosh.
* Study-area boundary: district polygons via `scripts/fetch_boundaries.py` (Phase 1). Re-run phase1 afterwards: Garhwal/Rudraprayag membership, and so the event list, will change.
