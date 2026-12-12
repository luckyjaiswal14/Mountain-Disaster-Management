"""Duplicate removal by event date and spatial distance.

Greedy, deterministic: records are ordered by (source priority, direct before shared_repo, smaller accuracy radius,
row order); each surviving record claims every later record within `date_tol` days and `dist_km`. Claimed records
are flagged (is_duplicate=True, duplicate_of=<kept event_id>) and NEVER deleted, so the audit can count them.
Within-source duplicates are also removed (e.g. one landslide entered twice).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

R_KM = 6371.0088


def _hav(lat0, lon0, lat, lon):
    p0, p = np.radians(lat0), np.radians(lat)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


def _order(df, priority):
    rank = {s: i for i, s in enumerate(priority)}
    key = pd.DataFrame({
        "p": df["source"].map(lambda s: rank.get(s, len(rank))),
        "v": (df["via"] != "direct").astype(int),
        "a": df["location_accuracy_km"].fillna(1e9),
        "i": np.arange(len(df)),
    }, index=df.index)
    return key.sort_values(["p", "v", "a", "i"]).index


def deduplicate(df, date_tol_days=0, dist_km=2.0, priority=(), within_source_km=0.1):
    """Return df with is_duplicate / duplicate_of filled. Undated or ungeolocated rows are never merged.

    Two thresholds: `dist_km` between DIFFERENT sources (same event reported by two catalogues, location error up to
    several km), and `within_source_km` inside ONE source/channel (only near-identical re-entries; distinct slides on the
    same day a few hundred metres apart are genuinely different events and must not be merged)."""
    orig_index = df.index
    out = df.reset_index(drop=True).copy()   # positional indexing below
    out["is_duplicate"] = False
    out["duplicate_of"] = ""
    ok = out["event_date"].notna() & out["lat"].notna() & out["lon"].notna()
    idx = [i for i in _order(out, priority) if ok[i]]
    t = (out["event_date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=float)  # NaN for undated (never used)
    lat, lon = out["lat"].to_numpy(float), out["lon"].to_numpy(float)
    ids = out["event_id"].to_numpy()
    sk = (out["source"].astype(str) + "|" + out["via"].astype(str)).to_numpy()
    dup = np.zeros(len(out), bool)
    arr = np.array(idx)
    for k, i in enumerate(idx):
        if dup[i]:
            continue
        rest = arr[k + 1:]
        rest = rest[~dup[rest]]
        if not len(rest):
            continue
        near_t = np.abs(t[rest] - t[i]) <= date_tol_days
        cand = rest[near_t]
        if not len(cand):
            continue
        lim = np.where(sk[cand] == sk[i], within_source_km, dist_km)
        hit = cand[_hav(lat[i], lon[i], lat[cand], lon[cand]) <= lim]
        dup[hit] = True
        out.loc[hit, "duplicate_of"] = ids[i]
    out["is_duplicate"] = dup
    out.index = orig_index
    return out


def duplicate_sensitivity(df, grid, priority=(), within_source_km=0.1):
    """How many duplicates for several (date tolerance, distance) choices? Shows how arbitrary the choice is."""
    rows = []
    for d, km in grid:
        r = deduplicate(df, d, km, priority, within_source_km)
        rows.append({"date_tol_days": d, "distance_km": km, "duplicates": int(r.is_duplicate.sum()), "kept": int((~r.is_duplicate).sum())})
    return pd.DataFrame(rows)
