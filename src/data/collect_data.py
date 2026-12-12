"""Source loaders. Each returns a frame in the inventory schema and never fabricates values.

Files are read from disk only (you download them yourself); a missing file is reported, not replaced.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import inventory as I

log = logging.getLogger("collect")


def _base(n, source, via, licence):
    return pd.DataFrame({"source": [source] * n, "via": [via] * n, "licence_status": [licence] * n,
                         "state": [""] * n, "district": [""] * n, "description": [""] * n})


def load_nasa_glc(csv, cfg, via="direct") -> pd.DataFrame:
    """NASA Global Landslide Catalog / COOLR CSV export (fields: event_id, event_date, latitude, longitude,
    location_accuracy, landslide_trigger, event_title, event_description, admin_division_name, ...)."""
    raw = pd.read_csv(csv, low_memory=False)
    need = {"event_date", "latitude", "longitude"}
    if not need <= set(raw.columns):
        raise ValueError(f"{csv}: missing {need - set(raw.columns)}; columns are {list(raw.columns)}")
    lic = cfg["sources"]["nasa_glc"]["licence_status"]
    d = _base(len(raw), "NASA_GLC", via, lic)
    g = lambda c: raw[c] if c in raw else pd.Series([np.nan] * len(raw))
    d["source_record_id"] = g("event_id").astype(str).values
    d["event_date"] = pd.to_datetime(g("event_date"), errors="coerce", format="mixed")
    d["date_end"] = d["event_date"]
    d["date_precision"] = "day"
    d["lat"], d["lon"] = g("latitude").values, g("longitude").values
    d["state"] = g("admin_division_name").fillna("").astype(str).values
    d["location_accuracy_raw"] = g("location_accuracy").astype(str).values
    d["location_accuracy_km"] = g("location_accuracy").map(I.parse_accuracy_km).values
    d["trigger_raw"] = g("landslide_trigger").values
    d["description"] = (g("event_title").fillna("").astype(str) + " | " + g("event_description").fillna("").astype(str)).values
    d["district_code_raw"] = ""
    d["provenance"] = I.provenance(csv, "NASA GLC/COOLR (https://gpm.nasa.gov/landslides/data.html)")
    return d


def load_shared_repo(csv, cfg, repo_dir=None) -> pd.DataFrame:
    """Suraj-Raj-7/landslide-prediction-system data/positives_v5.csv (GSI Bhusanket + a NASA GLC mirror).

    That file has NO location-accuracy and NO trigger column, so both stay unknown here.
    Multi-day records keep event_date as the first date and date_end as the last (date_precision='range')."""
    raw = pd.read_csv(csv)
    need = {"id", "lat", "lon", "event_date", "source"}
    if not need <= set(raw.columns):
        raise ValueError(f"{csv}: missing {need - set(raw.columns)}")
    commit = I.git_commit(repo_dir) if repo_dir and Path(repo_dir).exists() else None
    note = Path(csv).with_name("SOURCE.txt")          # records the upstream commit when only the CSV was copied
    if commit is None and note.exists():
        commit = next((l.split("=", 1)[1].strip() for l in note.read_text().splitlines() if l.startswith("commit=")), None)
    up = "github.com/Suraj-Raj-7/landslide-prediction-system" + (f"@{commit[:10]}" if commit else "")
    lic = cfg["sources"]["shared_repo"]["licence_status"]
    d = _base(len(raw), "", "shared_repo", lic)
    d["source"] = raw["source"].map({"Bhusanket": "GSI_Bhusanket", "NASA_GLC": "NASA_GLC"}).fillna("Other").values
    d["source_record_id"] = raw["id"].astype(str).values
    d["event_date"] = pd.to_datetime(raw["event_date"], errors="coerce")
    d["date_end"] = pd.to_datetime(raw.get("event_end", raw["event_date"]), errors="coerce")
    d["date_precision"] = np.where(raw.get("range_days", 1) > 1, "range", "day")
    d["lat"], d["lon"] = raw["lat"].values, raw["lon"].values
    d["state"] = raw.get("state", "").values
    d["location_accuracy_raw"] = "not_provided"
    d["location_accuracy_km"] = np.nan
    d["trigger_raw"] = np.nan
    slide = raw.get("slide_no", pd.Series([np.nan] * len(raw))).fillna("").astype(str)
    d["district_code_raw"] = slide.str.split("/").str[1].fillna("").str.replace(r"[^A-Za-z]", "", regex=True).str.upper().values
    d["description"] = ("slide_no=" + slide + "; also_in_glc_upstream=" + raw.get("also_in_glc", "").astype(str)).values
    d["provenance"] = I.provenance(csv, up, "upstream tier=" + raw.get("tier", "").astype(str).iloc[0] if len(raw) else "")
    return d


def load_generic(csv, source, cfg, key) -> pd.DataFrame:
    """User-supplied NRSC / GSI / other inventory. Column mapping comes from config sources.<key>.columns
    (set a mapping to null when the file does not have that field)."""
    sc = cfg["sources"][key]
    m = sc["columns"]
    raw = pd.read_csv(csv, low_memory=False)
    for k in ("lat", "lon", "date"):
        if m.get(k) not in raw.columns:
            raise ValueError(f"{csv}: column {m.get(k)!r} for {k} not found; columns are {list(raw.columns)}")
    col = lambda k: raw[m[k]] if m.get(k) in raw.columns else pd.Series([np.nan] * len(raw))
    d = _base(len(raw), source, "direct", sc["licence_status"])
    d["source_record_id"] = col("record_id").astype(str).values if m.get("record_id") in raw.columns else raw.index.astype(str)
    d["event_date"] = pd.to_datetime(col("date"), errors="coerce", format="mixed")
    d["date_end"] = d["event_date"]
    d["date_precision"] = "day"
    d["lat"], d["lon"] = col("lat").values, col("lon").values
    d["district"] = col("district").fillna("").astype(str).values
    d["location_accuracy_raw"] = col("accuracy").astype(str).values if m.get("accuracy") else "not_provided"
    d["location_accuracy_km"] = col("accuracy").map(I.parse_accuracy_km).values if m.get("accuracy") else np.nan
    d["trigger_raw"] = col("trigger").values
    d["description"] = col("description").fillna("").astype(str).values
    d["district_code_raw"] = ""
    d["provenance"] = I.provenance(csv, source)
    return d


def collect(cfg, root=None) -> pd.DataFrame:
    """Load every enabled source whose file exists; report the rest. Returns the stacked raw inventory."""
    root = Path(root or I.ROOT)
    parts, missing = [], []
    for key, sc in cfg["sources"].items():
        if not sc.get("enabled"):
            continue
        p = root / sc["csv"]
        if not p.exists():
            missing.append((key, str(p)))
            log.warning("source %s enabled but file not found: %s", key, p)
            continue
        if key == "nasa_glc":
            parts.append(load_nasa_glc(p, cfg))
        elif key == "shared_repo":
            parts.append(load_shared_repo(p, cfg, root / sc.get("repo_dir", "")))
        else:
            parts.append(load_generic(p, {"nrsc_atlas": "NRSC_Atlas", "gsi_bhukosh": "GSI_Bhukosh"}.get(key, "Other"), cfg, key))
        log.info("loaded %s: %d rows", key, len(parts[-1]))
    df = pd.concat(parts, ignore_index=True) if parts else I.empty_frame()
    df["trigger_class"] = df["trigger_raw"].map(lambda v: I.classify_trigger(v, cfg))
    df["event_id"] = [f"EV{i:06d}" for i in range(len(df))]
    df.attrs["missing_sources"] = missing
    return I.finalize(df)
