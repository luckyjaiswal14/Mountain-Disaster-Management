# Finishing the run (minimal steps)

Do these in order, in the project folder, with `source .venv/bin/activate` active.

1. **Cancel stale Earth Engine tasks.** Open https://code.earthengine.google.com/tasks and cancel (or ignore) any task made for an OLDER panel
   or that FAILED. Keep only tasks made after the current `data/processed/gee_points_panel.csv` was written
   (rain, static and `point_optical_*`). If the panel changed since you submitted, re-run `gee/10`, `11`, `12` and start again from here.
2. **Wait until every task shows Completed** (a task that is still Running has no file in Drive yet).
3. **Download** the CSVs from Google Drive folder `landslide_phase2` into `data/external/gee/` **directly (flat: no `landslide_phase2/` subfolder; only files for the current panel, i.e. submitted after the time in `data/external/gee/submissions.json`)**:
   `point_rain_series*.csv`, `static_terrain*.csv`, `static_hydro*.csv`, `static_landcover*.csv`, `static_ghsl*.csv`, `point_optical*.csv`.
   Also make sure `data/external/osm/roads.json` and `places.json` exist (from the Central-zone extract, docs/OSM_OFFLINE.md).
4. **Run:** `bash scripts/finish_all.sh`
   It checks the venv and that all inputs exist (one clear message if not), then runs `python main.py phase3`, `phase4`, `phase5 --quick`, `holdout --leaky-compare`, `fivemodel`, `phase6`
   and stops at the first error. Finally it writes `reports/share_with_claude.zip` (contains `reports/results` and `reports/tables`, no raw data).
5. **Read** `reports/results/phase3_leakage_report.md` first (look at the "Panel / export consistency guard" section), then the other reports.
   Send `reports/share_with_claude.zip` for interpretation.

The script does not interpret or claim any result. The `fivemodel` step is new: until you run it yourself, `reports/five_model/` holds the earlier cloud-run output. If the script stops, copy the last 30 lines of the terminal output.
