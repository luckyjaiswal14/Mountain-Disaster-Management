"""Phase 2 glue: select event points, merge feature blocks, report feature availability.
Positives only: negative sampling and labels belong to Phase 3 (leakage rules live there)."""
from __future__ import annotations

import glob
import logging
from pathlib import Path

import pandas as pd

from src.data.audit import usable_mask
from src.features import anthropogenic_features as AF
from src.features import rainfall_features as RF

log = logging.getLogger("preprocess")


def select_events(inv: pd.DataFrame, cfg: dict, scenario: str = "permissive") -> pd.DataFrame:
    """Unique, dated, geolocated Garhwal events in the study period. `permissive` = not a documented non-rain trigger."""
    p = cfg["study"]["period"]
    k = inv[usable_mask(inv) & inv.in_domain & ~inv.is_duplicate & inv.in_garhwal & inv.event_date.between(p["start"], p["end"])]
    if scenario == "permissive":
        k = k[k.trigger_class != "non_rain"]
    elif scenario == "accuracy_documented":
        k = k[(k.trigger_class != "non_rain") & k.location_accuracy_km.le(cfg["gate"]["max_accuracy_km"])]
    else:
        raise ValueError(scenario)
    k = k.sort_values(["event_date", "event_id"]).copy()
    k["point_id"] = k["event_id"]
    k["label"] = 1          # positives only so far; negatives are added in Phase 3
    return k


def gee_points(ev: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"point_id": ev.point_id, "latitude": ev.lat, "longitude": ev.lon,
                         "date": ev.event_date.dt.strftime("%Y-%m-%d")})


def read_glob(pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def static_block(ext: Path, prefix: str = "static") -> pd.DataFrame | None:
    """Join the four static exports (terrain, hydro, landcover, ghsl) on point_id; None if none exist."""
    out = None
    for name in ("terrain", "hydro", "landcover", "ghsl"):
        d = read_glob(str(ext / f"{prefix}_{name}*.csv"))
        if d is None:
            continue
        d["point_id"] = d["point_id"].astype(str)
        d = d.drop(columns=[c for c in d.columns if c in ("system:index", ".geo")]).drop_duplicates("point_id")
        out = d if out is None else out.merge(d, on="point_id", how="outer")
    return out


def rain_block(ext: Path, offset: int) -> pd.DataFrame | None:
    d = read_glob(str(ext / "point_rain_series*.csv"))
    if d is None:
        return None
    d["point_id"] = d["point_id"].astype(str)
    parts = [d[["point_id"]].copy()]
    for prefix in ("chirps", "imerg"):
        parts.append(RF.rain_features(d, prefix, end_offset_days=offset))
        parts.append(pd.DataFrame({f"{prefix}_antecedent_before_10d": RF.antecedent_before_event(d, prefix, 10, offset),
                                   f"{prefix}_antecedent_before_20d": RF.antecedent_before_event(d, prefix, 20, offset)}, index=d.index))
    return pd.concat(parts, axis=1)


def optical_block(ext: Path) -> pd.DataFrame | None:
    d = read_glob(str(ext / "point_optical*.csv"))
    if d is None:
        return None
    d["point_id"] = d["point_id"].astype(str)
    return d.drop(columns=[c for c in d.columns if c in ("system:index", ".geo")]).drop_duplicates("point_id")


def anth_block(root: Path, pts: pd.DataFrame) -> pd.DataFrame | None:
    r, p = root / "data/external/osm/roads.json", root / "data/external/osm/places.json"
    if not (r.exists() and p.exists()):
        return None
    roads, places = AF.load_osm(r, p)
    return AF.anthropogenic_features(pts, roads, places)


GROUPS = {
    "rainfall (CHIRPS + IMERG lags -> 1/3/7/15/30 d, intensity, antecedent, API)": ("data/external/gee/point_rain_series*.csv", "gee/11_point_rain_series.py"),
    "terrain (elevation, slope, aspect, curvature, relief, TWI, stream distance)": ("data/external/gee/static_terrain*.csv", "gee/10_static_point_features.py"),
    "hydrology (upstream area, TWI, stream distance)": ("data/external/gee/static_hydro*.csv", "gee/10_static_point_features.py"),
    "land cover fractions (WorldCover 2021)": ("data/external/gee/static_landcover*.csv", "gee/10_static_point_features.py"),
    "built-up surface (GHSL 2020)": ("data/external/gee/static_ghsl*.csv", "gee/10_static_point_features.py"),
    "roads + settlements (OSM)": ("data/external/osm/roads.json", "scripts/fetch_osm.py"),
    "NDVI / optical (30-day gap) and soil moisture": ("data/external/gee/point_optical*.csv", "gee/12_point_optical.py"),
    "lithology / geology": ("data/external/lithology*", "NOT AVAILABLE: no open GEE source; GSI/Bhukosh map needed"),
    "static susceptibility prior (baseline 3)": ("data/external/susceptibility*", "NOT OBTAINED: choose a published map (verify licence)"),
}


def availability(root: Path, merged: pd.DataFrame | None) -> str:
    rows = ["| feature block | status | how to get it |", "|---|---|---|"]
    for name, (pat, how) in GROUPS.items():
        have = bool(glob.glob(str(root / pat)))
        rows.append(f"| {name} | {'PRESENT' if have else 'missing'} | {'' if have else how} |")
    md = ["# Feature availability (Phase 2)", "", "\n".join(rows), ""]
    if merged is not None:
        miss = merged.isna().mean().sort_values(ascending=False)
        miss = miss[miss > 0]
        md += [f"Merged event feature table: {len(merged)} rows x {merged.shape[1]} columns.", "",
               "Columns with missing values (share NaN):", "",
               (miss.round(3).rename("nan_share").to_frame().to_markdown() if len(miss) else "none")]
    return "\n".join(md) + "\n"
