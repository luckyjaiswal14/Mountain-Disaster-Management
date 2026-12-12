"""Inventory schema, I/O and provenance helpers.

One row = one reported landslide event from one source. Nothing here invents values:
anything a source does not provide stays NaN / "unknown" / "not_provided".
"""
from __future__ import annotations

import hashlib
import logging
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("inventory")
ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    "event_id", "event_date", "date_end", "date_precision", "lat", "lon", "district", "state",
    "source", "via", "source_record_id", "location_accuracy_raw", "location_accuracy_km",
    "description", "trigger_raw", "trigger_class", "district_code_raw",
    "provenance", "licence_status",
    # filled later by regions.py / deduplicate.py
    "in_domain", "in_garhwal", "in_rudraprayag", "region_method",
    "is_duplicate", "duplicate_of",
]


def load_config(path=None) -> dict:
    return yaml.safe_load(open(path or ROOT / "configs" / "config.yaml"))


def parse_accuracy_km(v) -> float:
    """'exact' -> 0, '5km' -> 5, '10 km' -> 10, 'unknown'/missing -> NaN (never guessed)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower()
    if s in ("exact", "gps", "point"):
        return 0.0
    m = re.search(r"([\d.]+)\s*(km)?", s)
    return float(m.group(1)) if m else np.nan


def classify_trigger(raw, cfg) -> str:
    """rain / non_rain / unknown from a documented trigger label only (no inference from text)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "unknown"
    s = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    if s in cfg["triggers"]["rain"]:
        return "rain"
    if s in cfg["triggers"]["non_rain"]:
        return "non_rain"
    return "unknown"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo_dir) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    except Exception:
        return None


def provenance(path, upstream: str, extra: str = "") -> str:
    """Compact, human-readable provenance string stored on every row."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"file={Path(path).name}; sha256={sha256(path)[:16]}; upstream={upstream}; ingested={now}" + (f"; {extra}" if extra else "")


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce schema: dtypes, all columns present, stable column order."""
    df = df.copy()
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce").dt.normalize()
    df["date_end"] = pd.to_datetime(df["date_end"], errors="coerce").dt.normalize()
    for c in ("lat", "lon", "location_accuracy_km"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[COLUMNS].reset_index(drop=True)


def save(df: pd.DataFrame, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))
