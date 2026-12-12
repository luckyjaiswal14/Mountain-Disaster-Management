"""Data audit: counts per source, dated, geolocated, duplicates, Garhwal / Rudraprayag, accuracy, missing values."""
from __future__ import annotations

import numpy as np
import pandas as pd

ACC_BINS = [(-0.1, 0.0, "exact (0 km)"), (0.0, 1.0, "<=1 km"), (1.0, 5.0, "1-5 km"), (5.0, 10.0, "5-10 km"),
            (10.0, 25.0, "10-25 km"), (25.0, 1e9, ">25 km")]


def usable_mask(df):
    return (df.event_date.notna() & df.lat.between(-90, 90) & df.lon.between(-180, 180)
            & df.lat.notna() & df.lon.notna())


def per_source(df):
    d = df.copy()
    d["geoloc"] = d.lat.between(-90, 90) & d.lon.between(-180, 180) & d.lat.notna() & d.lon.notna()
    d["dated"] = d.event_date.notna()
    d["usable"] = d.dated & d.geoloc
    d["kept"] = d.usable & d.in_domain & ~d.is_duplicate
    g = d.groupby(["source", "via"])
    t = g.apply(lambda x: pd.Series({
        "records_total": len(x), "dated": int(x.dated.sum()), "geolocated": int(x.geoloc.sum()),
        "dated_and_geolocated": int(x.usable.sum()), "in_uttarakhand_domain": int((x.usable & x.in_domain).sum()),
        "duplicates_removed": int(x.is_duplicate.sum()), "kept_unique": int(x.kept.sum()),
        "kept_in_garhwal": int((x.kept & x.in_garhwal).sum()), "kept_in_rudraprayag": int((x.kept & x.in_rudraprayag).sum()),
        "with_documented_accuracy": int((x.kept & x.location_accuracy_km.notna()).sum()),
        "with_documented_trigger": int((x.kept & (x.trigger_class != "unknown")).sum()),
    }), include_groups=False).reset_index()
    tot = t.drop(columns=["source", "via"]).sum()
    tot["source"], tot["via"] = "ALL", ""
    return pd.concat([t, tot.to_frame().T], ignore_index=True)


def accuracy_distribution(kept):
    rows = []
    for (s, v), x in kept.groupby(["source", "via"]):
        r = {"source": s, "via": v}
        a = x.location_accuracy_km
        for lo, hi, lab in ACC_BINS:
            r[lab] = int(((a > lo) & (a <= hi)).sum()) if lab != "exact (0 km)" else int((a == 0).sum())
        r["not documented"] = int(a.isna().sum())
        rows.append(r)
    return pd.DataFrame(rows)


def missing_values(df):
    cols = ["event_date", "lat", "lon", "district", "state", "location_accuracy_km", "trigger_raw", "description", "district_code_raw"]
    rows = []
    for (s, v), x in df.groupby(["source", "via"]):
        r = {"source": s, "via": v, "n": len(x)}
        for c in cols:
            na = x[c].isna() | (x[c].astype(str).str.strip().isin(["", "nan", "not_provided", "unknown"]))
            r[c] = f"{int(na.sum())} ({100 * na.mean():.0f}%)"
        rows.append(r)
    return pd.DataFrame(rows)


def region_breakdown(kept):
    g = kept[kept.in_garhwal]
    return pd.DataFrame({
        "garhwal_by_year": g.groupby(g.event_date.dt.year).size(),
        "rudraprayag_by_year": g[g.in_rudraprayag].groupby(g[g.in_rudraprayag].event_date.dt.year).size()}).fillna(0).astype(int)


def render_markdown(df, info, sens, tabs, cfg):
    kept = df[usable_mask(df) & df.in_domain & ~df.is_duplicate]
    md = ["# Landslide inventory audit (Phase 1)", "",
          f"Generated from {len(df)} raw records. Counts are of REPORTED events, not true landslide frequency.", ""]
    if info.get("polygons"):
        md += [f"Region method: district polygons ({info['n_polygons']} polygons). Garhwal districts matched: {', '.join(info['matched_garhwal'])}. "
               f"Rudraprayag matched: {', '.join(info['matched_rudraprayag']) or 'NONE - check names'}.", ""]
    else:
        md += ["> **PROVISIONAL REGION COUNTS.** No district polygons were available, so Garhwal/Rudraprayag membership uses the source's own "
               "district code where present and coarse bounding boxes otherwise (see `region_method`). Garhwal and Rudraprayag counts are "
               "approximate until you run `python scripts/fetch_boundaries.py` and re-run the audit.", ""]
    for key, h in (("per_source", "1. Records per source"), ("accuracy", "2. Location-accuracy distribution (kept, in-domain events)"),
                   ("missing", "3. Missing values per source (raw records)")):
        md += [f"## {h}", "", tabs[key].to_markdown(index=False), ""]
    md += ["## 4. Duplicate-rule sensitivity", "",
           f"Chosen rule: same date (±{cfg['dedup']['date_tolerance_days']} d) and ≤ {cfg['dedup']['distance_km']} km.", "",
           sens.to_markdown(index=False), "",
           "## 5. Trigger mechanism (kept events)", "", kept.trigger_class.value_counts().rename_axis("trigger_class").reset_index(name="n").to_markdown(index=False), "",
           "## 6. Region method (kept events)", "", kept.region_method.value_counts().rename_axis("region_method").reset_index(name="n").to_markdown(index=False), "",
           "## 7. Garhwal / Rudraprayag events by year (kept, unique)", "", tabs["years"].to_markdown(), "",
           "## 8. Licence / provenance status", ""]
    for (s, v), x in df.groupby(["source", "via"]):
        md.append(f"- **{s}** via {v}: {x.licence_status.iloc[0]}")
    return "\n".join(md) + "\n"
