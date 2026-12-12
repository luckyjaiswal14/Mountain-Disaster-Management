#!/usr/bin/env python3
"""Download India ADM2 (district) boundaries from geoBoundaries to the path in configs/config.yaml.

Licence (read from the geoBoundaries API on 2026-12-11): Open Data Commons Open Database License 1.0 (ODbL),
source Pathways Data Pvt. Ltd. / lgdirectory.gov.in, year represented 2021. Attribute geoBoundaries and keep the licence.
Run on YOUR machine; no token needed:
  python scripts/fetch_boundaries.py

The first version failed with HTTP 403 on the metadata API; this one sends a browser-like User-Agent and falls back
to the direct snapshot file URL. UNTESTED edit (written without being able to run it).

MANUAL FALLBACK (if both automatic routes fail):
  1. Open https://www.geoboundaries.org/countryDownloads.html , choose India, ADM2, gbOpen, download the GeoJSON.
  2. Save it EXACTLY as  data/external/boundaries/geoBoundaries-IND-ADM2.geojson  (= paths.boundaries_geojson in configs/config.yaml).
  The loader (src/data/regions.py) reads feature property "shapeName" (or "NAME_2") and the geometry; nothing else is needed.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.inventory import load_config  # noqa: E402

API = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/"
# Direct snapshot URL read from the API response on 2026-12-11 (may change when geoBoundaries publishes a new snapshot).
SNAPSHOT = ("https://www.geoboundaries.org/data/snapshots/1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/"
            "gbOpen/IND/ADM2/geoBoundaries-IND-ADM2.geojson")
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; landslide-study) Python-urllib", "Accept": "application/json,*/*"}
MANUAL = ("Download manually: https://www.geoboundaries.org/countryDownloads.html -> India, ADM2, gbOpen (GeoJSON) and save as "
          "data/external/boundaries/geoBoundaries-IND-ADM2.geojson")


def get(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def main():
    cfg = load_config()
    out = ROOT / cfg["paths"]["boundaries_geojson"]
    out.parent.mkdir(parents=True, exist_ok=True)
    url, licence = SNAPSHOT, "ODbL 1.0 (verify on geoBoundaries)"
    try:
        meta = json.loads(get(API))
        url = meta["gjDownloadURL"]
        licence = meta.get("boundaryLicense")
        print("licence:", licence, "| source:", meta.get("boundarySource"), "| year:", meta.get("boundaryYearRepresented"))
    except Exception as e:  # noqa: BLE001
        print(f"metadata API failed ({e}); trying the direct snapshot URL")
    try:
        print("downloading", url)
        data = get(url)
    except urllib.error.URLError as e:
        sys.exit(f"Download failed ({e}). {MANUAL}")
    if data[:1] != b"{":
        sys.exit("Response is not GeoJSON (HTML page or git-lfs pointer). " + MANUAL)
    out.write_bytes(data)
    names = sorted({f["properties"].get("shapeName", "") for f in json.loads(data)["features"]})
    print(f"saved {out} ({len(data)/1e6:.1f} MB, {len(names)} districts)")
    print("Uttarakhand-looking names to check against configs/config.yaml aliases:",
          [n for n in names if any(k in n.lower() for k in ("chamoli", "dehra", "dun", "hardwar", "haridwar", "garhwal", "pauri", "rudra", "tehri", "uttarkashi", "kashi"))])


if __name__ == "__main__":
    main()
