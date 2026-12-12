#!/usr/bin/env python3
"""Download earthquakes for the region from the USGS ComCat FDSN API (public domain) to data/external/quakes.csv.

Seismicity is a weak, rare trigger for the period/region; the pipeline merges `quake_30d_max_mag`
(max magnitude within `radius_km` of the cell in the 30 days before the event) and the quality report
will show whether it carries any signal. Needs internet; run on your machine.
Usage: python scripts/fetch_usgs_quakes.py --start 2015-01-01 --end 2025-12-31 --out data/external/quakes.csv
"""
import argparse
import io
import sys

import pandas as pd
import requests

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--lat", type=float, default=30.4)
    ap.add_argument("--lon", type=float, default=79.0)
    ap.add_argument("--radius-km", type=float, default=150)
    ap.add_argument("--minmag", type=float, default=3.0)
    ap.add_argument("--out", default="data/external/quakes.csv")
    a = ap.parse_args()
    p = dict(format="csv", starttime=a.start, endtime=a.end, latitude=a.lat, longitude=a.lon,
             maxradiuskm=a.radius_km, minmagnitude=a.minmag, orderby="time-asc")
    r = requests.get(URL, params=p, timeout=120)
    if r.status_code != 200:
        sys.exit(f"USGS error {r.status_code}: {r.text[:200]}")
    df = pd.read_csv(io.StringIO(r.text))
    df.to_csv(a.out, index=False)
    print(f"{len(df)} events M>={a.minmag} within {a.radius_km} km -> {a.out}")


if __name__ == "__main__":
    main()
