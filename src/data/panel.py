"""Panel assembly (positives + negatives) and the Phase-3 leakage controls that act on features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_ids(lat, lon, block_km=10.0):
    """~block_km grid cells used as CV groups so neighbouring points never straddle train/test (Phase 6)."""
    la = np.floor(np.asarray(lat, float) / (block_km / 111.0)).astype(int)
    lo = np.floor(np.asarray(lon, float) / (block_km / (111.0 * np.cos(np.radians(30.5))))).astype(int)
    return [f"{a}_{b}" for a, b in zip(la, lo)]


def build_panel(ev: pd.DataFrame, neg: pd.DataFrame, block_km=10.0, rud_poly=None, rud_bbox=None) -> pd.DataFrame:
    p = pd.DataFrame({"point_id": ev.point_id.astype(str), "latitude": ev.lat, "longitude": ev.lon,
                      "date": ev.event_date.dt.strftime("%Y-%m-%d"), "label": 1, "neg_type": "", "parent_point_id": "",
                      "in_rudraprayag": ev.in_rudraprayag.to_numpy(), "source": ev.source.to_numpy()})
    n = neg.copy()
    # Type A inherits its positive's flag; Type B is tested against the Rudraprayag polygon (or the approximate box, flagged in the report)
    parent = dict(zip(ev.point_id.astype(str), ev.in_rudraprayag))
    flag = n["parent_point_id"].map(parent)
    for i in n.index[n.neg_type == "B"]:
        if rud_poly is not None:
            from shapely.geometry import Point
            flag[i] = bool(rud_poly.contains(Point(n.at[i, "longitude"], n.at[i, "latitude"])))
        elif rud_bbox is not None:
            flag[i] = bool(rud_bbox["lat_min"] <= n.at[i, "latitude"] <= rud_bbox["lat_max"] and rud_bbox["lon_min"] <= n.at[i, "longitude"] <= rud_bbox["lon_max"])
    n["in_rudraprayag"] = flag.fillna(False).astype(bool)
    n["source"] = "sampled"
    out = pd.concat([p, n[p.columns]], ignore_index=True)
    d = pd.to_datetime(out.date)
    out["year"], out["month"] = d.dt.year, d.dt.month
    out["block_id"] = block_ids(out.latitude, out.longitude, block_km)
    return out


def validate_optical_gap(df: pd.DataFrame, gap_days: int, end_col="opt_window_end") -> dict:
    """Rule 1: optical composites must end >= gap_days before the sample date. Raises if any row violates it."""
    if end_col not in df:
        return {"checked": False, "reason": f"column {end_col} absent"}
    gap = (pd.to_datetime(df["date"]) - pd.to_datetime(df[end_col])).dt.days
    bad = int((gap < gap_days).sum())
    if bad:
        raise ValueError(f"LEAKAGE: {bad} rows have an optical window ending < {gap_days} days before the sample date")
    return {"checked": True, "min_gap_days": int(gap.min()), "rows": len(df)}


def plausibility_filter(df: pd.DataFrame, rules: dict):
    """Drop implausible NEGATIVES (snow/ice/water sites; far above the highest positive). Positives are never dropped.
    Returns (filtered frame, dict of counts). Needs static features; columns that are absent skip their rule."""
    neg = df.label == 0
    drop = pd.Series(False, index=df.index)
    reasons = {}
    sw = None
    for c in ("wc_snow_frac", "wc_water_frac"):
        if c in df:
            sw = df[c].fillna(0) if sw is None else sw + df[c].fillna(0)
    if sw is not None:
        m = neg & (sw > rules["max_snow_or_water_frac"]); reasons["snow_or_water"] = int(m.sum()); drop |= m
    if "elevation" in df and (df.label == 1).any():
        top = df.loc[df.label == 1, "elevation"].max() + rules["elevation_margin_m"]
        m = neg & (df.elevation > top); reasons["above_highest_positive_plus_margin"] = int(m.sum()); drop |= m
    return df[~drop].reset_index(drop=True), reasons


def road_bias_weights(df: pd.DataFrame, n_bins=10, clip=(0.1, 10.0), col="road_dist_km") -> pd.Series:
    """Weights for NEGATIVES so their road-distance distribution matches the positives' (quantile bins of the positives).
    Positives get weight 1. Stored only; the reweighted model is a Phase 6 experiment, compared with the unweighted one."""
    w = pd.Series(1.0, index=df.index)
    pos, neg = df[df.label == 1], df[df.label == 0]
    if col not in df or pos[col].notna().sum() < n_bins or neg[col].notna().sum() == 0:
        return w
    edges = np.unique(np.quantile(pos[col].dropna(), np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pb = pd.cut(pos[col], edges, labels=False).value_counts(normalize=True)
    nb = pd.cut(neg[col], edges, labels=False)
    ns = nb.value_counts(normalize=True)
    ratio = (pb / ns).reindex(range(len(edges) - 1)).fillna(clip[1])     # empty negative bins cannot be fixed; cap
    wn = nb.map(ratio).astype(float).clip(*clip)
    wn = wn / wn.mean()
    w.loc[neg.index] = wn.fillna(1.0)
    return w


def weighted_median(x, w):
    o = np.argsort(x.to_numpy()); xs, ws = x.to_numpy()[o], w.to_numpy()[o]
    return float(xs[np.searchsorted(np.cumsum(ws) / ws.sum(), 0.5)])
