#!/usr/bin/env python3
"""M0 label audit: how many usable landslide events fall in each candidate region?

You supply a landslide inventory CSV you downloaded yourself (e.g. NASA Global
Landslide Catalog / COOLR export, GSI or SDMA records you compiled). This script
does not download anything and does not invent data.

Column names differ by source, so pass them explicitly. Example:
  python scripts/m0_label_audit.py --csv data/raw/landslides.csv \
      --lat latitude --lon longitude --date event_date \
      --accuracy location_accuracy --max-accuracy-km 10 \
      --start 2010-01-01 --end 2024-12-31

Candidate regions are APPROXIMATE bounding boxes (placeholders). Replace with
real district polygons before drawing conclusions.
"""
import argparse
import re
import sys

import pandas as pd

CANDIDATES = {  # approximate placeholder boxes: lat_min, lat_max, lon_min, lon_max
    "rudraprayag": (30.2, 30.9, 78.8, 79.4),
    "chamoli": (30.0, 31.2, 79.0, 80.2),
    "uttarkashi": (30.5, 31.5, 78.0, 79.3),
    "garhwal_combined": (29.9, 31.5, 78.0, 80.2),
}


def accuracy_km(v):
    """Parse accuracy like '5km', '10 km', '1', 'unknown'. Returns NaN if unparseable."""
    if pd.isna(v):
        return float("nan")
    m = re.search(r"([\d.]+)\s*(km)?", str(v).lower())
    return float(m.group(1)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--lat", required=True)
    ap.add_argument("--lon", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--accuracy", help="column holding location accuracy (km)")
    ap.add_argument("--max-accuracy-km", type=float, default=5.0)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2030-01-01")
    a = ap.parse_args()
    try:
        df = pd.read_csv(a.csv)
        df = df.rename(columns={a.lat: "lat", a.lon: "lon", a.date: "date"})
    except (FileNotFoundError, pd.errors.ParserError) as e:
        sys.exit(f"Could not read inventory: {e}")
    missing = [c for c in ("lat", "lon", "date") if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns after rename: {missing}. Available: {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "date"])
    df = df[(df.date >= a.start) & (df.date <= a.end)]
    if a.accuracy:
        df["acc_km"] = df[a.accuracy].map(accuracy_km)
        df = df[df.acc_km <= a.max_accuracy_km]  # unknown accuracy is dropped, conservatively

    rows = []
    for name, (la0, la1, lo0, lo1) in CANDIDATES.items():
        s = df[df.lat.between(la0, la1) & df.lon.between(lo0, lo1)]
        rows.append({"region": name, "usable_events": len(s),
                     "distinct_days": s.date.dt.date.nunique(),
                     "years_covered": s.date.dt.year.nunique(),
                     "first": s.date.min(), "last": s.date.max()})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nReading the table: events inside a coarse box are an upper bound. Few dozen events "
          "means test-fold metrics will be very uncertain; consider the wider region.")


if __name__ == "__main__":
    main()
