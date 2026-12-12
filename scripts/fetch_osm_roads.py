#!/usr/bin/env python3
"""Compute distance (km) from each cell centre to the nearest OpenStreetMap road, add `road_dist_km`.

Source: OpenStreetMap via the Overpass API (c) OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright
Needs internet; run on your own machine. Road network is a CURRENT snapshot: roads built after an event are
counted as if present (documented limitation). Highway classes kept: trunk..tertiary, unclassified, residential, track excluded.

Usage: python scripts/fetch_osm_roads.py --cells data/external/rudraprayag_static_cells.csv --out data/external/cells_with_roads.csv
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import requests

QUERY = """[out:json][timeout:180];
(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential)$"]({s},{w},{n},{e}););
out geom;"""


def road_points(ways, step_m=50):
    pts = []
    for w in ways:
        g = w.get("geometry", [])
        for a, b in zip(g[:-1], g[1:]):
            d = np.hypot((b["lat"] - a["lat"]) * 111000, (b["lon"] - a["lon"]) * 96000)
            n = max(1, int(d // step_m))
            for t in np.linspace(0, 1, n + 1):
                pts.append((a["lat"] + t * (b["lat"] - a["lat"]), a["lon"] + t * (b["lon"] - a["lon"])))
    return np.array(pts)


def nearest_km(cells_latlon, pts):
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(pts), metric="haversine")
    d, _ = tree.query(np.radians(cells_latlon), k=1)
    return d[:, 0] * 6371.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.1, help="bbox padding in degrees so edge cells see roads just outside")
    a = ap.parse_args()
    cells = pd.read_csv(a.cells)
    s, n = cells.latitude.min() - a.pad, cells.latitude.max() + a.pad
    w, e = cells.longitude.min() - a.pad, cells.longitude.max() + a.pad
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": QUERY.format(s=s, w=w, n=n, e=e)}, timeout=300)
    if r.status_code != 200:
        sys.exit(f"Overpass error {r.status_code}: {r.text[:200]}")
    ways = json.loads(r.text)["elements"]
    pts = road_points(ways)
    if len(pts) == 0:
        sys.exit("No roads returned; refusing to write a road_dist_km column of NaN/zeros.")
    cells["road_dist_km"] = nearest_km(cells[["latitude", "longitude"]].to_numpy(), pts)
    cells.to_csv(a.out, index=False)
    print(f"{len(ways)} road ways, {len(pts)} sample points; median cell-road distance {cells.road_dist_km.median():.2f} km -> {a.out}")


if __name__ == "__main__":
    main()
