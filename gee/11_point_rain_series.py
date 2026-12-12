#!/usr/bin/env python3
"""Daily rainfall lags (day t, t-1, ... ) at points, for rainfall features (src/features/rainfall_features.py).

Input : CSV with point_id, latitude, longitude, date (YYYY-MM-DD)     (data/processed/gee_points_events.csv)
Output: Drive CSV `point_rain_series` -> data/external/gee/point_rain_series.csv
Columns: chirps_lag_00..59 (UCSB-CHG/CHIRPS/DAILY, 0.05 deg, mm/day), imerg_lag_00..59 (NASA/GPM_L3/IMERG_V07, 0.1 deg, mm/day = sum of
half-hourly mm/h x 0.5). lag_00 is the EVENT DAY itself (windows end on the event day; the Python side applies any end offset).

  python gee/11_point_rain_series.py --project YOUR_CLOUD_PROJECT --points data/processed/gee_points_events.csv

CAVEATS: both products define the day in UTC while reported event dates are local (IST = UTC+5:30), so night-time rain can fall on
the neighbouring day; a 0.05-0.1 deg pixel (5-10 km) smooths mountain rainfall; IMERG V07 starts 2000-06; the 'Final' run has
~3.5 months latency. The two products are exported so Phase 3 can report their agreement. NOT executed in the build sandbox.
"""
import argparse

import ee
import pandas as pd

from gee_common import record_submission

NLAG = 60


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--points", default="data/processed/gee_points_events.csv")
    ap.add_argument("--folder", default="landslide_phase2")
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    pts = pd.read_csv(a.points)
    record_submission("11_point_rain_series", a.points, len(pts))   # lets phase3 warn if the panel changes later
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    imerg = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")

    def per_point(f):
        t = ee.Date(f.get("date"))
        ch = ee.Image.cat([chirps.filterDate(t.advance(-k, "day"), t.advance(1 - k, "day")).sum().rename(f"chirps_lag_{k:02d}") for k in range(NLAG)])
        im = ee.Image.cat([imerg.filterDate(t.advance(-k, "day"), t.advance(1 - k, "day")).sum().multiply(0.5).rename(f"imerg_lag_{k:02d}") for k in range(NLAG)])
        g = f.geometry()
        d1 = ch.reduceRegion(ee.Reducer.first(), g, 5566)
        d2 = im.reduceRegion(ee.Reducer.first(), g, 11132)
        return f.set(d1).set(d2)

    for i in range(0, len(pts), a.chunk):
        part = pts.iloc[i:i + a.chunk]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]),
                                              {"point_id": str(r.point_id), "date": str(r.date)[:10]}) for r in part.itertuples()])
        name = f"point_rain_series_{i // a.chunk:02d}"
        t = ee.batch.Export.table.toDrive(collection=fc.map(per_point), description=name, folder=a.folder, fileNamePrefix=name, fileFormat="CSV")
        t.start()
        print("started", name, t.id)
    print("Download Drive/landslide_phase2/point_rain_series_*.csv into data/external/gee/ then run: python main.py phase2")


if __name__ == "__main__":
    main()
