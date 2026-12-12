#!/usr/bin/env python3
"""Download the NASA COOLR landslide reports (includes the Global Landslide Catalog, GLC, plus citizen reports) via the
public ArcGIS REST API and write data/raw/nasa_glc.csv in the format src/data/collect_data.py::load_nasa_glc expects.

  python scripts/fetch_coolr.py                       # bbox around Uttarakhand (configs/config.yaml study.domain_bbox)
  python scripts/fetch_coolr.py --country IN          # whole India instead
  python scripts/fetch_coolr.py --from-json saved.json   # manual fallback: convert a query result you saved from the browser

Endpoint (opened and verified 2026-12-11 in the NASA Landslide Viewer's web map, layer "Landslide Reports", 14,750 records, max 2000 per page):
  https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0
Fields used: event_id, event_date (epoch ms, UTC), latitude, longitude, location_accuracy, landslide_trigger, event_title,
event_description, admin_division_name, plus country_code, event_import_source (GLC = NASA catalogue, LRC = citizen reports).
Terms: layer copyright "NASA Goddard Space Flight Center, landslides.nasa.gov"; no licence text was found. The viewer/data page asks you to cite
Kirschbaum et al. 2015 (Geomorphology) and 2010 (Natural Hazards) for GLC records and Juang et al. 2019 (PLOS ONE) for Landslide Reporter records.

Normalisations (so the loader's parsers work; everything else is passed through):
  * event_date: epoch ms -> ISO date (UTC date; the viewer shows IST, which can differ by a day for late-evening events).
  * location_accuracy: "Known exactly" -> "exact"; "Known within 5 km" etc. stay (the loader reads the number).
  * landslide_trigger: only documented synonyms are mapped ("Rainfall", "Rain", "Heavy Rain", "Heavy Rainfall" -> "rain");
    anything else is kept as is and the loader decides (unknown stays unknown).
UNTESTED as a script (the endpoint itself was queried successfully from a browser: 277 records in the default bbox).

MANUAL FALLBACK without Python networking: open in a browser (one page; repeat with resultOffset=2000, 4000 if a page is full):
  https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0/query?where=latitude%3E%3D28.7+AND+latitude%3C%3D31.5+AND+longitude%3E%3D77.5+AND+longitude%3C%3D81.1&outFields=*&orderByFields=objectid&resultOffset=0&resultRecordCount=2000&f=json
save the page as saved.json and run:  python scripts/fetch_coolr.py --from-json saved.json   (several pages: pass the files in order, comma-separated)
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0/query"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; landslide-study) python-requests"}
PAGE = 2000
RAIN_SYNONYMS = {"rainfall", "rain", "heavy rain", "heavy rainfall"}
COLS = ["event_id", "event_date", "latitude", "longitude", "location_accuracy", "landslide_trigger", "event_title",
        "event_description", "admin_division_name", "country_name", "country_code", "location_description",
        "landslide_category", "landslide_setting", "event_import_source", "source_name", "source_link", "fatality_count", "objectid"]


def where_clause(a):
    if a.country:
        return f"country_code='{a.country}'"
    return f"latitude>={a.lat_min} AND latitude<={a.lat_max} AND longitude>={a.lon_min} AND longitude<={a.lon_max}"


def fetch(where):
    import requests
    rows, off = [], 0
    while True:
        p = {"where": where, "outFields": "*", "returnGeometry": "false", "orderByFields": "objectid",
             "resultOffset": off, "resultRecordCount": PAGE, "f": "json"}
        for k in range(4):
            try:
                r = requests.get(URL, params=p, headers=HEADERS, timeout=120)
                js = r.json()
                if "features" in js:
                    break
                print(f"unexpected response (attempt {k + 1}): {str(js)[:300]}", file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                print(f"request error (attempt {k + 1}): {e}", file=sys.stderr)
            time.sleep(10 * (k + 1))
        else:
            sys.exit("Query kept failing; use the MANUAL FALLBACK in this script's docstring.")
        feats = js["features"]
        rows += [f["attributes"] for f in feats]
        print(f"fetched {len(rows)} records")
        if len(feats) < PAGE and not js.get("exceededTransferLimit"):
            return rows
        off += PAGE


def convert(rows):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df:
            df[c] = None
    df["event_date"] = pd.to_datetime(df["event_date"], unit="ms", utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    df["location_accuracy"] = df["location_accuracy"].replace({"Known exactly": "exact"})
    low = df["landslide_trigger"].astype("string").str.strip().str.lower()
    df.loc[low.isin(RAIN_SYNONYMS), "landslide_trigger"] = "rain"
    return df[COLS].dropna(subset=["event_date", "latitude", "longitude"]).drop_duplicates("objectid")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--country", help="ISO country code instead of the bbox, e.g. IN")
    ap.add_argument("--lat-min", type=float, default=28.7); ap.add_argument("--lat-max", type=float, default=31.5)
    ap.add_argument("--lon-min", type=float, default=77.5); ap.add_argument("--lon-max", type=float, default=81.1)
    ap.add_argument("--from-json", help="saved query result(s), comma-separated, instead of downloading")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "nasa_glc.csv"))
    a = ap.parse_args()
    if a.from_json:
        rows = []
        for f in a.from_json.split(","):
            rows += [x["attributes"] for x in json.loads(Path(f).read_text(encoding="utf-8"))["features"]]
    else:
        rows = fetch(where_clause(a))
    if not rows:
        sys.exit("No records returned.")
    df = convert(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out}: {len(df)} records, {df.event_date.min()} .. {df.event_date.max()}")
    print("by source:", df.event_import_source.value_counts(dropna=False).to_dict())
    print("by year (2015+):", df[df.event_date >= '2015'].event_date.str[:4].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
