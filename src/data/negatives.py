"""Negative (non-event) sampling with documented leakage controls.

Type A: the SAME location as a positive, on a different date (isolates the temporal/rainfall signal; static features are identical).
Type B: another location in the study area, on a date drawn from the season of a randomly chosen positive.
Both: season-matched (day-of-year within +/- season_window_days), never within +/- exclusion_days of ANY known inventory event
within exclusion_radius_km. Negatives are 'sampled non-event observations', NOT confirmed landslide-free: unreported slides exist.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("negatives")
R_KM = 6371.0088


def _hav(lat0, lon0, lat, lon):
    p0, p = np.radians(lat0), np.radians(lat)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


class Exclusion:
    """All known events (any region, duplicates included) with their date ranges."""

    def __init__(self, inv: pd.DataFrame, days: int, radius_km: float):
        e = inv[inv.event_date.notna() & inv.lat.notna() & inv.lon.notna()]
        end = e.date_end.fillna(e.event_date)
        self.t0 = (e.event_date - pd.Timestamp("1970-01-01")).dt.days.to_numpy() - days
        self.t1 = (end - pd.Timestamp("1970-01-01")).dt.days.to_numpy() + days
        self.lat, self.lon = e.lat.to_numpy(float), e.lon.to_numpy(float)
        self.radius = radius_km

    def blocked(self, lat, lon, date) -> bool:
        d = (pd.Timestamp(date) - pd.Timestamp("1970-01-01")).days
        m = (self.t0 <= d) & (d <= self.t1)
        return bool(m.any() and (_hav(lat, lon, self.lat[m], self.lon[m]) <= self.radius).any())


def _season_date(rng, doy, window, y0, y1, dmin, dmax):
    for _ in range(50):
        y = int(rng.integers(y0, y1 + 1))
        off = int(rng.integers(-window, window + 1))
        try:
            d = pd.Timestamp(year=y, month=1, day=1) + pd.Timedelta(days=doy - 1 + off)
        except ValueError:
            continue
        if dmin <= d <= dmax and d.year == y:
            return d.normalize()
    return None


def _sample_b_location(rng, polys, bbox, tries=1000):
    if polys is not None:
        from shapely.geometry import Point
        minx, miny, maxx, maxy = polys.bounds
        for _ in range(tries):
            lon, lat = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            if polys.contains(Point(lon, lat)):
                return lat, lon
        return None
    return rng.uniform(bbox["lat_min"], bbox["lat_max"]), rng.uniform(bbox["lon_min"], bbox["lon_max"])


def sample_negatives(pos: pd.DataFrame, inv: pd.DataFrame, cfg: dict, study_polygon=None, seed=None):
    """pos: point_id, latitude, longitude, date (positives). Returns (negatives frame, stats dict).
    study_polygon: shapely geometry of Garhwal (None -> falls back to the configured bounding box, flagged)."""
    pc = cfg["panel"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    ex = Exclusion(inv, pc["exclusion_days"], pc["exclusion_radius_km"])
    dmin, dmax = pd.Timestamp(pc["date_min"]), pd.Timestamp(pc["date_max"])
    y0, y1 = dmin.year, dmax.year
    pos = pos.reset_index(drop=True)
    pdates = pd.to_datetime(pos["date"])
    rows, fail, seen = [], {"A": 0, "B": 0}, set()
    n_per = pc["negatives_per_positive"]
    n_a = int(round(n_per * pc["type_a_share"]))
    plat, plon = pos.latitude.to_numpy(float), pos.longitude.to_numpy(float)
    for i, r in pos.iterrows():
        doy = pdates[i].day_of_year
        for k in range(n_per):
            kind = "A" if k < n_a else "B"
            ok = False
            for _ in range(pc["max_attempts"]):
                if kind == "A":
                    lat, lon, d = r.latitude, r.longitude, _season_date(rng, doy, pc["season_window_days"], y0, y1, dmin, dmax)
                else:
                    j = int(rng.integers(len(pos)))          # season of a random positive, location anywhere in the study area
                    loc = _sample_b_location(rng, study_polygon, cfg["study"]["garhwal_bbox"])
                    d = _season_date(rng, pdates[j].day_of_year, pc["season_window_days"], y0, y1, dmin, dmax)
                    if loc is None or d is None:
                        continue
                    lat, lon = loc
                    if _hav(lat, lon, plat, plon).min() < pc["type_b_min_dist_to_positive_km"]:
                        continue
                if d is None or ex.blocked(lat, lon, d) or (round(lat, 6), round(lon, 6), d) in seen:
                    continue
                if kind == "A" and d == pdates[i]:
                    continue
                seen.add((round(lat, 6), round(lon, 6), d))
                rows.append({"latitude": lat, "longitude": lon, "date": d.strftime("%Y-%m-%d"), "label": 0,
                             "neg_type": kind, "parent_point_id": r.point_id if kind == "A" else ""})
                ok = True
                break
            if not ok:
                fail[kind] += 1
    neg = pd.DataFrame(rows)
    if len(neg):
        neg.insert(0, "point_id", [f"NEG_{t}_{i:06d}" for i, t in enumerate(neg.neg_type)])
    stats = {"requested": len(pos) * n_per, "created": len(neg), "failed": fail,
             "type_b_region_method": "polygon" if study_polygon is not None else "bbox_approx"}
    if sum(fail.values()):
        log.warning("could not place %s negatives within %d attempts", fail, pc["max_attempts"])
    return neg, stats


def verify_negatives(neg: pd.DataFrame, pos: pd.DataFrame, inv: pd.DataFrame, cfg: dict) -> dict:
    """Independent re-check of the sampling rules (used in tests and printed in the leakage report)."""
    pc = cfg["panel"]
    ex = Exclusion(inv, pc["exclusion_days"], pc["exclusion_radius_km"])
    viol = int(sum(ex.blocked(r.latitude, r.longitude, r.date) for r in neg.itertuples()))
    nd, pd_ = pd.to_datetime(neg.date), pd.to_datetime(pos.date)
    pos_doy = pd_.dt.day_of_year.to_numpy()
    def in_season(d):
        diff = np.abs(pos_doy - d.day_of_year)
        return bool(np.minimum(diff, 365 - diff).min() <= pc["season_window_days"])
    out_season = int(sum(not in_season(d) for d in nd))
    dup = int(neg.duplicated(["latitude", "longitude", "date"]).sum())
    exact_pos = int(neg.merge(pos[["latitude", "longitude", "date"]], on=["latitude", "longitude", "date"]).shape[0])
    return {"negatives": len(neg), "violating_exclusion": viol, "outside_season_window": out_season,
            "duplicate_rows": dup, "coincide_with_positive": exact_pos,
            "month_share_pos": pd_.dt.month.value_counts(normalize=True).sort_index().round(3).to_dict(),
            "month_share_neg": nd.dt.month.value_counts(normalize=True).sort_index().round(3).to_dict()}
