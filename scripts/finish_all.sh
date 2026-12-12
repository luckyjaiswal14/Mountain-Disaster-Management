#!/usr/bin/env bash
# Run the rest of the pipeline once ALL Earth Engine exports are downloaded. Usage (from the project folder, venv active):
#   bash scripts/finish_all.sh
# Stops at the first problem. It prints no results itself; read reports/results/*.md. See docs/FINISH.md.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${VIRTUAL_ENV:-}" ]; then
  echo "STOP: the virtual environment is not active. Run:  source .venv/bin/activate   then re-run this script." >&2
  exit 1
fi

GEE=data/external/gee
missing=()
need() {   # need <label> <glob>
  if ! ls $2 >/dev/null 2>&1; then missing+=("$1  ($2)"); fi
}
need "rain series"      "$GEE/point_rain_series*.csv"
need "static terrain"   "$GEE/static_terrain*.csv"
need "static hydro"     "$GEE/static_hydro*.csv"
need "static landcover" "$GEE/static_landcover*.csv"
need "static ghsl"      "$GEE/static_ghsl*.csv"
need "optical"          "$GEE/point_optical*.csv"
need "OSM roads"        "data/external/osm/roads.json"
need "OSM places"       "data/external/osm/places.json"
if [ -d "$GEE/landslide_phase2" ] && ls "$GEE"/landslide_phase2/*.csv >/dev/null 2>&1; then
  echo "STOP: Earth Engine CSVs are inside $GEE/landslide_phase2/ (the Drive folder name). Move them up one level:" >&2
  echo "  mv $GEE/landslide_phase2/*.csv $GEE/ && rmdir $GEE/landslide_phase2" >&2
  exit 1
fi
if [ ${#missing[@]} -gt 0 ]; then
  echo "STOP: these inputs are missing, so the pipeline would silently run on incomplete data:" >&2
  printf '  - %s\n' "${missing[@]}" >&2
  echo "Earth Engine exports: open Google Drive > folder 'landslide_phase2', download the CSVs of the CURRENT panel (submitted after the time in $GEE/submissions.json)," >&2
  echo "and put them directly in $GEE/ (flat, no subfolder; docs/FINISH.md),"  >&2
  echo "and create the OSM files with scripts/osm_pbf_to_json.py (docs/OSM_OFFLINE.md)." >&2
  exit 1
fi

for step in "phase3" "phase4" "phase5 --quick" "holdout --leaky-compare" "phase6"; do
  echo "=== python main.py $step ==="
  python main.py $step
done

mkdir -p reports
rm -f reports/share_with_claude.zip
zip -r -q reports/share_with_claude.zip reports/results reports/tables
echo "Done. Read reports/results/*.md. Check phase3_leakage_report.md for the 'Panel / export consistency guard' warnings first."
echo "Share this file for interpretation: reports/share_with_claude.zip"
