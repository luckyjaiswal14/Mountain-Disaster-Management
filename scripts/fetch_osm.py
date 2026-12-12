#!/usr/bin/env python3
"""Download OSM roads and settlements around the event points (Overpass API). Run on YOUR machine; needs internet.
(c) OpenStreetMap contributors, ODbL 1.0 - cite https://www.openstreetmap.org/copyright

  python scripts/fetch_osm.py                      # bbox of data/processed/gee_points_events.csv, padded 0.1 deg
Writes data/external/osm/roads.json and places.json (raw Overpass 'elements', merged across tiles).
The current OSM snapshot is used for all dates (documented limitation). If Overpass keeps failing use the offline route: docs/OSM_OFFLINE.md. Tiles of 0.25 deg (--tile) avoid Overpass timeouts; failed requests are retried with backoff across several public endpoints.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
# Public Overpass instances, tried in turn. Be polite: one request at a time, pause between tiles.
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.private.coffee/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter"]
HEADERS = {"User-Agent": "landslide-study-research-script/0.1 (academic; contact via repo owner)"}
Q_ROADS = '[out:json][timeout:240];way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential)$"]({s},{w},{n},{e});out tags geom;'
Q_PLACES = '[out:json][timeout:240];node["place"~"^(city|town|village|hamlet|suburb)$"]({s},{w},{n},{e});out;'


def _text(body, n=700):
    """Readable start of an error body: strips HTML tags (Overpass error pages are XHTML with the message in <p>/<strong>)."""
    t = re.sub(r"(?s)<(script|style).*?</\1>", " ", body)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()[:n]


def run(q, retries=6):
    """POST one query (form field 'data'); return its 'elements'. A 200 response without 'elements' (runtime error,
    timeout, 'too busy' remark, or an HTML error page) counts as a failure: the readable message is printed, an endpoint
    that answered with HTML is dropped for the rest of the run, and the next endpoint is tried with exponential backoff."""
    for k in range(retries):
        if not ENDPOINTS:
            break
        url = ENDPOINTS[k % len(ENDPOINTS)]
        wait = min(15 * 2 ** k, 240)
        try:
            r = requests.post(url, data={"data": q}, headers=HEADERS, timeout=300)
        except requests.RequestException as ex:
            print(f"[{url}] request error: {ex}; sleeping {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 200:
            try:
                js = r.json()
            except ValueError:
                js = None
            if isinstance(js, dict) and "elements" in js and not (js.get("remark") and not js["elements"]):
                return js["elements"]
            if js is None:
                print(f"[{url}] 200 but NOT JSON (content-type {r.headers.get('content-type')}). Message: {_text(r.text)!r}. "
                      "Dropping this endpoint for the rest of the run.", file=sys.stderr)
                ENDPOINTS.remove(url)
            else:
                print(f"[{url}] 200 JSON without 'elements'. remark={js.get('remark')!r}; keys={list(js)}; sleeping {wait}s", file=sys.stderr)
        else:
            print(f"[{url}] HTTP {r.status_code}. Message: {_text(r.text)!r}; sleeping {wait}s", file=sys.stderr)
        time.sleep(wait)
    sys.exit("Overpass kept failing. Use the OFFLINE route instead (Geofabrik extract + scripts/osm_pbf_to_json.py, see docs/OSM_OFFLINE.md), "
             "or wait and re-run with a smaller tile: --tile 0.15")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default=str(ROOT / "data/processed/gee_points_events.csv"))
    ap.add_argument("--pad", type=float, default=0.1)
    ap.add_argument("--tile", type=float, default=0.25, help="tile size in degrees (smaller = fewer timeouts, more requests)")
    a = ap.parse_args()
    p = pd.read_csv(a.points)
    s, n = p.latitude.min() - a.pad, p.latitude.max() + a.pad
    w, e = p.longitude.min() - a.pad, p.longitude.max() + a.pad
    out = ROOT / "data/external/osm"; out.mkdir(parents=True, exist_ok=True)
    roads, places = {}, {}
    for la in np.arange(s, n, a.tile):
        for lo in np.arange(w, e, a.tile):
            box = dict(s=la, w=lo, n=min(la + a.tile, n), e=min(lo + a.tile, e))
            for el in run(Q_ROADS.format(**box)): roads[el["id"]] = el
            for el in run(Q_PLACES.format(**box)): places[el["id"]] = el
            print(f"tile {la:.1f},{lo:.1f}: roads={len(roads)} places={len(places)}")
            time.sleep(5)
    if not roads:
        sys.exit("No roads returned; refusing to write empty files.")
    (out / "roads.json").write_text(json.dumps({"elements": list(roads.values())}))
    (out / "places.json").write_text(json.dumps({"elements": list(places.values())}))
    print(f"saved {len(roads)} ways, {len(places)} places -> {out}")


if __name__ == "__main__":
    main()
