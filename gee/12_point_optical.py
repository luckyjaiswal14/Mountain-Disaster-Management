#!/usr/bin/env python3
"""Time-varying optical features and soil moisture with the 30-day leakage gap.

Input : CSV point_id, latitude, longitude, date   (data/processed/gee_points_panel.csv, positives AND negatives)
Output: Drive CSV `point_optical_NN` (one per chunk) -> data/external/gee/point_optical_*.csv

Leakage rule 1/7: every optical composite spans [t-365, t-GAP] (GAP=30 days) and the exact window is exported as
`opt_window_start`/`opt_window_end`; `src/data/panel.validate_optical_gap` re-checks it and aborts if any row violates it.
No post-event imagery can enter. Soil moisture (ERA5-Land, mean of days t-7..t-1) ends before the sample day.
Features: MODIS MOD13Q1 NDVI/EVI (250 m, from 2000-02), Landsat 8/9 NDVI/NBR/NDMI/BSI (30 m, from 2013-04; empty earlier -> missing),
valid-observation counts, and `ndvi_anomaly` = window mean minus the same window one year earlier.

  python gee/12_point_optical.py --project YOUR_CLOUD_PROJECT --probe 3        # FIRST: evaluates 3 points now and prints any error
  python gee/12_point_optical.py --project YOUR_CLOUD_PROJECT                  # all chunks (default 100 points per task)
  python gee/12_point_optical.py --project YOUR_CLOUD_PROJECT --only-chunks 0,1   # re-submit just the failed chunks

TYPE FIX: all bands are cast to Float before the empty-window placeholder is merged in (the first version failed with 'Mismatched type for band NDVI: Expected Short, actual Float').
ROBUSTNESS CHANGES (untested; the earlier version failed in tasks point_optical_00 and _01):
  * Likely root cause: for sample dates before 2013-04 the Landsat window is EMPTY, and the MODIS one-year-earlier window is empty for the first
    events after 2000. `median()`/`mean()` of an empty collection is an image with NO bands, so `.select("NDVI")` / `normalizedDifference`
    raised an error and killed the whole task. Now every window collection gets a fully-masked placeholder image so bands always exist and such
    points simply come out empty (NaN after download).
  * Landsat is filtered by date and location BEFORE cloud masking (was masked over the whole archive first), computed once (was twice),
    and everything is sampled with one reduceRegion with tileScale=4.
  * Smaller tasks: 100 points per task (was 400).
If a task still fails: Earth Engine Tasks page (https://code.earthengine.google.com/tasks) -> click the failed task -> read the error text.
Typical ones: "User memory limit exceeded" -> lower --chunk (e.g. 50); "Computation timed out" -> lower --chunk;
"Collection query aborted" / "Image.select: Band pattern ... did not match" -> send me the message.
Snow in winter composites depresses NDVI: keep month in the model inputs or report it.
"""
import argparse

import ee
import pandas as pd

from gee_common import add_indices, landsat_prep, landsat_raw, record_submission

MODIS_BANDS = ["NDVI", "EVI", "SummaryQA"]
L_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
NAMES = ["modis_ndvi", "modis_evi", "modis_n_valid", "modis_ndvi_anomaly", "l_ndvi", "l_nbr", "l_ndmi", "l_bsi", "l_n_valid", "sm_era5_d7"]


def with_placeholder(col, bands):
    """Append a fully masked image with the given bands so reducers on an empty window still return an image that HAS those bands."""
    dummy = ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(ee.Image.constant(0))
    return col.merge(ee.ImageCollection([dummy]))


def build(a):
    modis = ee.ImageCollection("MODIS/061/MOD13Q1").select(MODIS_BANDS)
    ls_raw = landsat_raw()
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")

    def modis_window(start, end):
        c = modis.filterDate(start, end).map(lambda i: i.toFloat().updateMask(i.select("SummaryQA").lte(1)))   # toFloat: MOD13Q1 bands are Int16, the placeholder is Float
        c = with_placeholder(c, MODIS_BANDS)
        return c.select(["NDVI", "EVI"]).mean().multiply(0.0001), c.select("NDVI").count()

    def per_point(f):
        t = ee.Date(f.get("date"))
        end = t.advance(-a.gap, "day")
        start = end.advance(-a.window, "day")
        g = f.geometry()
        m, mn = modis_window(start, end)
        m_prev, _ = modis_window(start.advance(-1, "year"), end.advance(-1, "year"))
        lc = with_placeholder(ls_raw.filterDate(start, end).filterBounds(g).map(lambda i: landsat_prep(i).toFloat()), L_BANDS)
        l_img = add_indices(lc.median())
        vals = ee.Image.cat([
            m.rename(["modis_ndvi", "modis_evi"]), mn.rename("modis_n_valid"),
            m.select("NDVI").subtract(m_prev.select("NDVI")).rename("modis_ndvi_anomaly"),
            l_img.select(["ndvi", "nbr", "ndmi", "bsi"]).rename(["l_ndvi", "l_nbr", "l_ndmi", "l_bsi"]),
            lc.count().select("blue").rename("l_n_valid"),
            era5.filterDate(t.advance(-7, "day"), t).mean().rename("sm_era5_d7")])
        out = vals.reduceRegion(reducer=ee.Reducer.first(), geometry=g, scale=a.scale, maxPixels=1e8, tileScale=4)
        defaults = ee.Dictionary.fromLists(NAMES, [None] * len(NAMES))   # same columns on every row, empty when no data
        return f.set(defaults.combine(out)).set({"opt_window_start": start.format("YYYY-MM-dd"), "opt_window_end": end.format("YYYY-MM-dd")})

    return per_point


def to_fc(part):
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {"point_id": str(r.point_id), "date": str(r.date)[:10]})
                                 for r in part.itertuples()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--points", default="data/processed/gee_points_panel.csv")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--window", type=int, default=335)
    ap.add_argument("--folder", default="landslide_phase2")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--scale", type=float, default=30, help="sampling scale in m (points: nearest pixel)")
    ap.add_argument("--only-chunks", help="comma-separated chunk numbers to (re-)submit, e.g. 0,1")
    ap.add_argument("--probe", type=int, default=0, help="evaluate the first N points interactively, print result/error, export nothing")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    pts = pd.read_csv(a.points)
    per_point = build(a)
    if a.probe:
        # also probe the earliest dates, where Landsat/MODIS windows are empty (the failure case)
        sub = pd.concat([pts.sort_values("date").head(a.probe), pts.sort_values("date").tail(a.probe)])
        res = to_fc(sub).map(per_point).getInfo()
        for f in res["features"]:
            print(f["properties"])
        print("probe OK: no error for", len(sub), "points (earliest and latest dates)")
        return
    record_submission("12_point_optical", a.points, len(pts))   # lets phase3 warn if the panel changes later
    chunks = range(0, len(pts), a.chunk)
    if a.only_chunks:
        want = {int(x) for x in a.only_chunks.split(",")}
        chunks = [i for i in chunks if i // a.chunk in want]
    for i in chunks:
        name = f"point_optical_{i // a.chunk:02d}"
        t = ee.batch.Export.table.toDrive(collection=to_fc(pts.iloc[i:i + a.chunk]).map(per_point), description=name, folder=a.folder,
                                          fileNamePrefix=name, fileFormat="CSV")
        t.start(); print("started", name, t.id)
    print("Download Drive/landslide_phase2/point_optical_*.csv into data/external/gee/ then run: python main.py phase3")


if __name__ == "__main__":
    main()
