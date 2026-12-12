# OSM roads and settlements without Overpass

Use this when `scripts/fetch_osm.py` keeps failing (public Overpass servers are often at capacity).

1. Download a regional extract from Geofabrik (licence ODbL 1.0, credit "OpenStreetMap Contributors"):
   `https://download.geofabrik.de/asia/india/central-zone/central-zone-latest.osm.pbf` (about 337 MB; page https://download.geofabrik.de/asia/india/central-zone.html).
   **Uttarakhand is in the CENTRAL zone, not the Northern zone** (checked by testing district points against both zones' .geojson boundaries; the Northern
   extract only gave ~2,900 ways). Geofabrik has no Uttarakhand-only extract.
2. `pip install osmium` (pyosmium; the only extra dependency).
3. `python scripts/osm_pbf_to_json.py data/external/osm/central-zone-latest.osm.pbf --points data/processed/gee_points_panel.csv`
   (keep the .pbf in `data/external/osm/`; it is git-ignored). Writes `data/external/osm/roads.json` and `places.json` in the same format as `fetch_osm.py`.

Same limitation as before: the extract is a CURRENT snapshot (see docs/PHASE2.md). The converter is untested. It prints ways seen vs kept and counts by highway type, and warns if fewer than 5,000 roads are kept.
