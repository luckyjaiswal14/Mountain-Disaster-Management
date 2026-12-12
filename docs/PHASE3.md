# Phase 3: panel, negatives, leakage controls (no model training)

Positives: the Garhwal events from Phase 2 (461 in the latest local run; 64 of them in Rudraprayag) (`permissive` scenario, EXPLORATORY). Negatives are **sampled non-events**, not confirmed landslide-free observations.

## Negatives (config `panel:`)
Per positive, 5 negatives: 2-3 **Type A** (same place, different date) and the rest **Type B** (another place in Garhwal, date from a random positive's season).
Every negative is season-matched (day of year within +/-15 d of a positive), excluded if within +/-3 days AND 10 km of ANY inventory event (duplicates and non-selected events included), and not a duplicate of another sample. Sampling is seeded and re-checked by an independent verifier (`verify_negatives`), whose counts go into `reports/results/phase3_leakage_report.md`.
Type B sites use the Garhwal district polygons when `scripts/fetch_boundaries.py` has been run; otherwise an approximate box is used and flagged (it spills into neighbouring areas until polygons exist). After static features arrive, implausible negatives (snow/water > 50 %, or higher than the highest positive + 300 m) are dropped; positives never are.

## Leakage rules and where each is enforced
See the table at the top of the generated report. Rule 6 (fit imputation/scaling/selection/resampling on training folds only) is deliberately NOT done here: features keep their NaNs and road weights are stored, not applied.

## Road-bias weights
`road_bias_weight` makes the negatives' road-distance distribution match the positives' (10 quantile bins, clipped 0.1-10, mean 1). The unweighted model, the weighted model and the road-only model are the three Phase 6 experiments; the report prints median road distance for positives, unweighted and weighted negatives as a balance check.

## Run order (your machine)
```
python main.py phase1 && python main.py phase2 && python main.py phase3   # panel_points.csv, gee_points_panel.csv, leakage report
python scripts/osm_pbf_to_json.py data/external/osm/central-zone-261210.osm.pbf --points data/processed/gee_points_panel.csv   # offline route, docs/OSM_OFFLINE.md (alternative: scripts/fetch_osm.py)
python gee/11_point_rain_series.py     --project YOUR_PROJECT --points data/processed/gee_points_panel.csv
python gee/10_static_point_features.py --project YOUR_PROJECT --points data/processed/gee_points_panel.csv
python gee/12_point_optical.py         --project YOUR_PROJECT --points data/processed/gee_points_panel.csv
# download the Drive exports (folder landslide_phase2) into data/external/gee/ :
#   point_rain_series_*.csv  static_terrain.csv static_hydro.csv static_landcover.csv static_ghsl.csv  point_optical_*.csv
python main.py phase3      # merges blocks, validates the 30-day gap, filters, weights -> data/processed/panel_features.csv
python -m pytest -q tests/test_phase1_inventory.py tests/test_phase2_features.py tests/test_phase3_panel.py
```
Use the PANEL points (not the events-only file) for the three Earth Engine scripts; the panel (2,766 points in the latest run) fits in one run each (`--chunk` splits the requests). If you already ran Phase 2 on events only, re-run it on the panel.
Expected: `panel_features.csv` with `point_id, latitude, longitude, date, label, neg_type, block_id, year, month` + rainfall, terrain, hydro, land cover, built-up, optical (MODIS/Landsat, soil moisture, `opt_window_end`) and the OSM columns + `road_bias_weight`.

## Cautions
* Type A rows share static features with their positive: only date-varying features separate them. Type B is the easier spatial task. Report both separately.
* Season matching removes the trivial monsoon-vs-winter signal but not storm-vs-quiet-day differences; that is the intended signal.
* Winter snow depresses NDVI; keep month visible when interpreting optical features.
* 2013-06-16 holds a large share of positives: use event-cluster/spatial-block splits.
* Negatives are never confirmed absences; unreported slides inside negatives are label noise.

## Panel / export consistency guard
`python main.py phase3` writes `data/processed/panel_manifest.json` (sha256 and size of `gee_points_panel.csv`). The `gee/10-12` scripts record in `data/external/gee/submissions.json` which points file they ran on, and phase3 compares point ids, dates and coordinates of every merged export with the current panel. Mismatches are logged as warnings and listed in `reports/results/phase3_leakage_report.md`; nothing is deleted or corrected automatically. After any change to the panel, cancel old Earth Engine tasks, re-run the three scripts and download fresh exports. (Untested: written without being able to run Earth Engine or the full pipeline.)
