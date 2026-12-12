#!/usr/bin/env python3
"""Try to download the NASA Global Landslide Catalog (GLC) CSV to data/raw/nasa_glc.csv. Run on YOUR machine.

The old Socrata id (dd9e-wu2v) gave HTTP 404. The URL below is the CSV link listed on the data.nasa.gov dataset page
https://data.nasa.gov/dataset/global-landslide-catalog-export (read 2026-12-11; licence shown as "not specified").
IMPORTANT: that legacy export is a one-time snapshot "current as of March 2016", so it covers only 2015-2016 of the
2015-2025 study window. For 2017-2025 you need the newer COOLR catalogue (manual download, below). UNTESTED edit:
the CSV link and its header could not be fetched from the build sandbox.

MANUAL DOWNLOAD (COOLR, includes recent events):
  1. Open https://gpm.nasa.gov/landslides/data.html and follow the "Landslide Viewer" / "Download Landslide Catalog" link
     (the page says CSV, shapefile or file geodatabase are offered; the viewer is also cited as https://landslides.nasa.gov/viewer).
  2. Export the catalogue (GLC and/or COOLR events) as CSV. Cite: Kirschbaum et al. 2015 Geomorphology, 2010 Nat. Hazards
     (GLC); Juang et al. 2019 PLOS ONE (Landslide Reporter).
  3. Save it as  data/raw/nasa_glc.csv  (= sources.nasa_glc.csv in configs/config.yaml).
  The loader (src/data/collect_data.py::load_nasa_glc) REQUIRES columns: event_date, latitude, longitude.
  It also uses if present: event_id, location_accuracy, landslide_trigger, event_title, event_description,
  admin_division_name. If your export names them differently, rename the header row (or run this script with
  --check data/raw/nasa_glc.csv to see what is missing).
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/Global_Landslide_Catalog_Export_rows.csv"
REQUIRED = ["event_date", "latitude", "longitude"]
OPTIONAL = ["event_id", "location_accuracy", "landslide_trigger", "event_title", "event_description", "admin_division_name"]
out = ROOT / "data" / "raw" / "nasa_glc.csv"


def check(path):
    import pandas as pd
    cols = list(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in REQUIRED if c not in cols]
    print("columns:", cols)
    print("MISSING REQUIRED:", missing or "none", "| missing optional:", [c for c in OPTIONAL if c not in cols])
    return not missing


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        sys.exit(0 if check(sys.argv[2]) else 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (research script) Python-urllib"})
    try:
        data = urllib.request.urlopen(req, timeout=180).read()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Download failed ({e}). Do the MANUAL DOWNLOAD in this script's docstring.")
    if b"event_date" not in data[:3000]:
        sys.exit("Downloaded file does not look like the GLC CSV (no event_date header). Do the MANUAL DOWNLOAD in the docstring.")
    out.write_bytes(data)
    print(f"saved {out} ({len(data)/1e6:.1f} MB). NOTE: this legacy export ends in 2016; get COOLR for later years.")
    check(out)


if __name__ == "__main__":
    main()
