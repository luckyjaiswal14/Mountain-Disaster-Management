"""Anthropogenic indicators from OpenStreetMap (Overpass JSON saved by scripts/fetch_osm.py).

LIMITS (state them in the paper): OSM is a CURRENT snapshot, so roads/villages built after an event are treated as
present; OSM completeness in rural Uttarakhand is uneven; proximity to roads also encodes reporting bias (Phase 3/6).
Built-up fraction comes from Earth Engine land cover (GHSL / WorldCover), not from here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

R_KM = 6371.0088
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential")
PLACE_CLASSES = ("city", "town", "village", "hamlet", "suburb")


def densify_ways(ways, step_m=50.0, classes=ROAD_CLASSES):
    """Sample points every ~step_m along OSM ways (with `geometry`). Returns (N,2) lat/lon array."""
    pts = []
    for w in ways:
        if w.get("tags", {}).get("highway") not in classes:
            continue
        g = w.get("geometry", [])
        for a, b in zip(g[:-1], g[1:]):
            d = np.hypot((b["lat"] - a["lat"]) * 111000.0, (b["lon"] - a["lon"]) * 111000.0 * np.cos(np.radians(a["lat"])))
            n = max(1, int(d // step_m))
            t = np.linspace(0, 1, n + 1)
            pts.append(np.c_[a["lat"] + t * (b["lat"] - a["lat"]), a["lon"] + t * (b["lon"] - a["lon"])])
    return np.vstack(pts) if pts else np.empty((0, 2))


def place_points(elements, classes=PLACE_CLASSES):
    return np.array([(e["lat"], e["lon"]) for e in elements if e.get("type") == "node" and e.get("tags", {}).get("place") in classes
                     and "lat" in e]).reshape(-1, 2)


def nearest_km(query_latlon, ref_latlon):
    if len(ref_latlon) == 0:
        return np.full(len(query_latlon), np.nan)
    d, _ = BallTree(np.radians(ref_latlon), metric="haversine").query(np.radians(query_latlon), k=1)
    return d[:, 0] * R_KM


def road_density_km_per_km2(query_latlon, road_pts, step_m=50.0, radius_km=1.0):
    """Approximate road length per area within radius_km: (sample points in radius * step) / (pi r^2). Needs dense sampling."""
    if len(road_pts) == 0:
        return np.full(len(query_latlon), np.nan)
    cnt = BallTree(np.radians(road_pts), metric="haversine").query_radius(np.radians(query_latlon), r=radius_km / R_KM, count_only=True)
    return cnt * (step_m / 1000.0) / (np.pi * radius_km ** 2)


def load_osm(road_json, place_json):
    roads = json.loads(Path(road_json).read_text())["elements"]
    places = json.loads(Path(place_json).read_text())["elements"]
    return roads, places


def anthropogenic_features(points: pd.DataFrame, roads, places, step_m=50.0) -> pd.DataFrame:
    """points needs point_id, latitude, longitude. Returns road_dist_km, road_density_1km, settlement_dist_km, n_settlements_5km."""
    q = points[["latitude", "longitude"]].to_numpy(float)
    rp = densify_ways(roads, step_m)
    sp = place_points(places)
    if len(rp) == 0:
        raise ValueError("no road geometry found: refusing to write NaN road features. Re-run scripts/fetch_osm.py")
    out = pd.DataFrame({"point_id": points["point_id"].to_numpy(),
                        "road_dist_km": nearest_km(q, rp),
                        "road_density_km_per_km2": road_density_km_per_km2(q, rp, step_m, 1.0),
                        "settlement_dist_km": nearest_km(q, sp)})
    out["n_settlements_5km"] = (BallTree(np.radians(sp), metric="haversine").query_radius(np.radians(q), r=5 / R_KM, count_only=True)
                                if len(sp) else np.nan)
    return out
