"""Landslide inventory loading, snapping to the 1 km grid, and label-bias diagnostics."""
import re

import numpy as np
import pandas as pd

KM_PER_DEG = 111.0


def parse_accuracy_km(v):
    """'1km' -> 1.0, '10 km' -> 10.0, 'unknown'/NaN -> NaN (unknown accuracy is treated as unusable)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    m = re.search(r"([\d.]+)\s*(km)?", str(v).lower())
    return float(m.group(1)) if m else np.nan


def load_inventory(csv, cols):
    """Standardise an inventory CSV. `cols` maps our names -> your column names (configs/real_data.yaml)."""
    try:
        raw = pd.read_csv(csv)
    except FileNotFoundError:
        raise SystemExit(f"Landslide inventory not found: {csv}\nDownload it yourself (see docs/REAL_DATA.md, section Labels). "
                         "The pipeline never fabricates labels.")
    need = ["lat", "lon", "date"]
    miss = [cols[k] for k in need if cols.get(k) not in raw.columns]
    if miss:
        raise SystemExit(f"Inventory is missing columns {miss}. Available: {list(raw.columns)}. Edit labels.columns in the config.")
    df = pd.DataFrame({k: raw[cols[k]] for k in cols if cols.get(k) in raw.columns})
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["acc_km"] = df["accuracy"].map(parse_accuracy_km) if "accuracy" in df else np.nan
    for c in ("trigger", "setting", "title", "description"):
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str).str.lower()
    return df.dropna(subset=["lat", "lon", "date"]).reset_index(drop=True)


def snap_to_cells(ev, cells, max_km):
    """Assign each event to its nearest cell centre; drop events farther than max_km (outside the district)."""
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(cells[["latitude", "longitude"]].to_numpy()), metric="haversine")
    d, i = tree.query(np.radians(ev[["lat", "lon"]].to_numpy()), k=1)
    out = ev.copy()
    out["snap_km"] = d[:, 0] * 6371.0
    out["cell_id"] = cells["cell_id"].to_numpy()[i[:, 0]]
    return out[out.snap_km <= max_km].reset_index(drop=True)


def feasibility_table(ev_in_region, start, end, thresholds=(1, 5, 10, 25)):
    """How many usable events at each location-accuracy cut-off? This is THE feasibility number."""
    e = ev_in_region[(ev_in_region.date >= start) & (ev_in_region.date <= end)]
    rows = []
    for t in thresholds:
        s = e[e.acc_km <= t]
        rows.append({"max_accuracy_km": t, "events": len(s), "distinct_cell_days": s.drop_duplicates(["cell_id", "date"]).shape[0],
                     "distinct_cells": s.cell_id.nunique(), "years_with_events": s.date.dt.year.nunique(),
                     "monsoon_share": float(s.date.dt.month.between(6, 9).mean()) if len(s) else np.nan})
    rows.append({"max_accuracy_km": "unknown/any", "events": len(e), "distinct_cell_days": e.drop_duplicates(["cell_id", "date"]).shape[0],
                 "distinct_cells": e.cell_id.nunique(), "years_with_events": e.date.dt.year.nunique(),
                 "monsoon_share": float(e.date.dt.month.between(6, 9).mean()) if len(e) else np.nan})
    return pd.DataFrame(rows)


def select_labels(ev_in_region, start, end, max_acc_km, keep_triggers=None):
    e = ev_in_region[(ev_in_region.date >= start) & (ev_in_region.date <= end)]
    e = e[e.acc_km <= max_acc_km]  # NaN accuracy is excluded (comparison with NaN is False)
    if keep_triggers:
        e = e[e.trigger.isin([t.lower() for t in keep_triggers])]
    return e.drop_duplicates(["cell_id", "date"]).reset_index(drop=True)


def road_bias_report(events, cells, road_col="road_dist_km"):
    """Compare event-to-road distance with the distribution over all cells.

    If reported landslides sit much closer to roads than a random cell does, the label is partly a
    'was a witness present' signal. Models then learn road proximity, not slope failure.
    """
    from scipy.stats import mannwhitneyu
    if road_col not in cells:
        return {"available": False, "note": "road_dist_km missing: run scripts/fetch_osm_roads.py"}
    ev = events.merge(cells[["cell_id", road_col]], on="cell_id", how="left").dropna(subset=[road_col])
    if len(ev) < 5:
        return {"available": False, "note": "fewer than 5 events with road distance"}
    u = mannwhitneyu(ev[road_col], cells[road_col], alternative="less")
    text = (ev["setting"] + " " + ev["title"] + " " + ev["description"])
    return {"available": True, "n_events": int(len(ev)),
            "median_event_road_km": float(ev[road_col].median()), "median_all_cells_road_km": float(cells[road_col].median()),
            "share_events_within_0.5km_of_road": float((ev[road_col] <= 0.5).mean()),
            "share_cells_within_0.5km_of_road": float((cells[road_col] <= 0.5).mean()),
            "mannwhitney_p_events_closer": float(u.pvalue),
            "share_text_mentions_road_or_highway": float(text.str.contains(r"road|highway|nh-?\d|nh ").mean()),
            "interpretation": "Strong road clustering => label bias; use road_bias_control and the road-only baseline in run_real.py."}
