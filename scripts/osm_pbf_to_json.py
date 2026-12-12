#!/usr/bin/env python3
"""OFFLINE alternative to scripts/fetch_osm.py: convert a Geofabrik OSM extract (.osm.pbf) into the SAME files
data/external/osm/roads.json and places.json (Overpass-style {"elements": [...]}) that src/features/anthropogenic_features.py reads.

  python scripts/osm_pbf_to_json.py path/to/central-zone-latest.osm.pbf [more.osm.pbf ...] [--points data/processed/gee_points_panel.csv] [--pad 0.1]

WHICH EXTRACT: Uttarakhand is in Geofabrik's CENTRAL zone (https://download.geofabrik.de/asia/india/central-zone/central-zone-latest.osm.pbf), NOT the
Northern zone (checked 2026-12-11 by testing Dehradun, Haridwar, Rudraprayag, Chamoli and Uttarkashi against both zones' .geojson boundaries:
all inside Central, none inside Northern). The Northern zone only has Himachal-side border strips, which is why it gave only ~2,900 ways.
Several .pbf files can be passed; elements are merged by id (use Central, optionally plus Northern for the Himachal border).

Needs ONE extra package not in requirements.txt:  pip install osmium     (pyosmium; reads .pbf and resolves way node locations)
Only ways/nodes inside the bbox of --points (padded) are kept, so the output stays small even from a 215 MB extract.
Output element shapes: way {"type":"way","id","tags":{"highway":..},"geometry":[{"lat","lon"},...]}; place node {"type":"node","id","lat","lon","tags":{"place":..}}.
UNTESTED (written without being able to run it). Check the printed counts against your expectations; it refuses to write empty files.
(c) OpenStreetMap contributors, ODbL 1.0.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"}
PLACES = {"city", "town", "village", "hamlet", "suburb"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pbf", nargs="+", help="one or more .osm.pbf files")
    ap.add_argument("--points", default=str(ROOT / "data/processed/gee_points_panel.csv"))
    ap.add_argument("--pad", type=float, default=0.1)
    a = ap.parse_args()
    try:
        import osmium
    except ImportError:
        sys.exit("pip install osmium   (pyosmium) is required for this converter.")
    p = pd.read_csv(a.points)
    s, n = p.latitude.min() - a.pad, p.latitude.max() + a.pad
    w, e = p.longitude.min() - a.pad, p.longitude.max() + a.pad
    roads, places = {}, {}
    seen = {"ways_highway_any": 0, "ways_other_highway_types": 0, "ways_dropped_outside_bbox": 0, "ways_dropped_missing_nodes": 0, "place_nodes_any": 0}

    class H(osmium.SimpleHandler):
        def node(self, o):
            pl = o.tags.get("place")
            if pl is None:
                return
            seen["place_nodes_any"] += 1
            if pl in PLACES and o.location.valid() and s <= o.location.lat <= n and w <= o.location.lon <= e:
                places[o.id] = {"type": "node", "id": o.id, "lat": o.location.lat, "lon": o.location.lon, "tags": {"place": pl}}

        def way(self, o):
            hw = o.tags.get("highway")
            if hw is None:
                return
            seen["ways_highway_any"] += 1
            if hw not in ROADS:
                seen["ways_other_highway_types"] += 1
                return
            try:
                g = [{"lat": nd.lat, "lon": nd.lon} for nd in o.nodes]
            except Exception:  # noqa: BLE001  (missing node location)
                seen["ways_dropped_missing_nodes"] += 1
                return
            if g and any(s <= q["lat"] <= n and w <= q["lon"] <= e for q in g):
                roads[o.id] = {"type": "way", "id": o.id, "tags": {"highway": hw}, "geometry": g}
            else:
                seen["ways_dropped_outside_bbox"] += 1

    for f in a.pbf:
        print("reading", f)
        H().apply_file(f, locations=True)
    from collections import Counter
    by_type = Counter(r["tags"]["highway"] for r in roads.values())
    print(f"bbox lat {s:.2f}..{n:.2f}, lon {w:.2f}..{e:.2f} (points' bbox +/- {a.pad} deg)")
    print("seen:", seen)
    print(f"KEPT {len(roads)} road ways by type: {dict(by_type)}; {len(places)} places")
    if len(roads) < 5000:
        print("WARNING: very few roads for a mountain-district bbox this size. Most likely the extract does not cover the area "
              "(Uttarakhand is in the CENTRAL zone extract, not Northern) or --points is wrong. Do not use the output without checking.", file=sys.stderr)
    roads, places = list(roads.values()), list(places.values())
    if not roads:
        sys.exit("No roads in the bbox: the extract does not cover the study area. Refusing to write empty files.")
    out = ROOT / "data/external/osm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "roads.json").write_text(json.dumps({"elements": roads}))
    (out / "places.json").write_text(json.dumps({"elements": places}))
    print("saved", out / "roads.json", "and", out / "places.json")


if __name__ == "__main__":
    main()
