#!/usr/bin/env python3
"""Extract time-dependent features for every (cell, date) row of the panel-points table.

Input : an Earth Engine table asset (upload data/processed/panel_points.csv via the Code Editor
        Assets > New > Table upload; columns row_id, cell_id, latitude, longitude, date YYYY-MM-DD, label).
        Pass its id with --points users/you/panel_points.
Output: one Drive CSV per year, `event_features_<year>`, one row per input row_id.

Features per row (t = event/sample date; every window ends on or before t, see LEAKAGE notes):
  rain_lag_00..rain_lag_59 : CHIRPS daily rain (mm) on day t - k (+ rain_end_offset). UCSB-CHG/CHIRPS/DAILY, 0.05 deg.
  imerg_lag_0..6           : GPM IMERG V07 daily rain (mm), day t - k. NASA/GPM_L3/IMERG_V07, 0.1 deg. (cross-check of CHIRPS)
  sm_era5_d1, sm_era5_d7   : ERA5-Land volumetric soil water layer 1 (m3/m3), day t-1 and mean of t-7..t-1.
                             ECMWF/ERA5_LAND/DAILY_AGGR, 0.1 deg.
  sm_smap_d7               : SMAP L4 surface soil moisture mean over t-7..t-1 (NASA/SMAP/SPL4SMGP/008, 9 km, from 2015-03).
  l8_*  : Landsat 8/9 C2 L2 composite over [t-365, t-gap]  -> ndvi, nbr, ndwi, ndmi, bsi, n_valid
  l8_dnbr, l8_dndvi: difference to the composite over [t-730, t-365-gap]  (slow disturbance signal, NOT the event itself)
  s2_*  : same for Sentinel-2 L2A + Cloud Score+ (NaN before ~2019 because no valid scenes)
  hansen_loss_frac_prior   : fraction of cell with Hansen forest loss in years <= year(t)-1
  ghsl_built_frac          : GHSL built-up surface fraction, epoch 2015 for t<2020 else 2020 (JRC/GHSL/P2023A/GHS_BUILT_S)
  dw_built_frac, dw_trees_frac, dw_bare_frac : Dynamic World label fractions over [t-365, t-gap]
LEAKAGE: optical composites stop `gap` days before t, so the landslide scar cannot appear in them.
Usage: python gee/02_export_event_features.py --project P --points users/you/panel_points --years 2015-2025
"""
import argparse

import ee
from gee_common import add_indices, cell_box, composite, init, landsat_collection, load_cfg, s2_collection


def build(points, cfg, ls, s2):
    f = cfg["features"]
    nlag, off, gap = f["rain_lag_days"], f["rain_end_offset_days"], f["optical_gap_days"]
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    imerg = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")
    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008").select("sm_surface")
    hansen = ee.Image("UMD/hansen/global_forest_change_2024_v1_12").select("lossyear")
    ghsl = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S")
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")

    def per_point(feat):
        t = ee.Date(feat.get("date")).advance(-off, "day")
        lat, lon = ee.Number(feat.get("latitude")), ee.Number(feat.get("longitude"))
        box = cell_box(lat, lon, cfg)
        # --- rainfall: one multi-band daily stack, sampled once (cheap) ---
        stack = ee.Image.cat([
            chirps.filterDate(t.advance(-k, "day"), t.advance(1 - k, "day")).sum().rename(f"rain_lag_{k:02d}")
            for k in range(nlag)])
        out = feat.set(stack.reduceRegion(ee.Reducer.mean(), box, 5566))
        # IMERG daily totals, 7 days. Half-hourly mm/hr -> daily mm = sum * 0.5
        for k in range(7):
            d = imerg.filterDate(t.advance(-k, "day"), t.advance(1 - k, "day")).sum().multiply(0.5)
            out = out.set(f"imerg_lag_{k}", d.reduceRegion(ee.Reducer.mean(), box, 11132).get("precipitation"))
        # --- soil moisture ---
        out = out.set("sm_era5_d1", era5.filterDate(t.advance(-1, "day"), t).mean().reduceRegion(ee.Reducer.mean(), box, 11132).get("volumetric_soil_water_layer_1"))
        out = out.set("sm_era5_d7", era5.filterDate(t.advance(-7, "day"), t).mean().reduceRegion(ee.Reducer.mean(), box, 11132).get("volumetric_soil_water_layer_1"))
        out = out.set("sm_smap_d7", smap.filterDate(t.advance(-7, "day"), t).mean().reduceRegion(ee.Reducer.mean(), box, 9000).get("sm_surface"))
        # --- optical composites that END `gap` days before t ---
        end = t.advance(-gap, "day")
        for tag, col, scale in (("l8", ls, 30), ("s2", s2, 20)):
            cur, n = composite(col, end.advance(-(365 - gap), "day"), end, box)
            prev, _ = composite(col, end.advance(-(365 - gap) - 365, "day"), end.advance(-365, "day"), box)
            stack = cur.addBands(n).addBands(cur.select("ndvi").subtract(prev.select("ndvi")).rename("dndvi")) \
                       .addBands(cur.select("nbr").subtract(prev.select("nbr")).rename("dnbr"))
            vals = stack.reduceRegion(ee.Reducer.mean(), box, scale)
            for b in ("ndvi", "nbr", "ndwi", "ndmi", "bsi", "n_valid", "dndvi", "dnbr"):
                out = out.set(f"{tag}_{b}", vals.get(b))
        # --- slow land-cover change, time-aware ---
        year = ee.Number(t.get("year"))
        loss = hansen.gt(0).And(hansen.lte(year.subtract(2001))).rename("loss")  # lossyear<=year-1 -> value<=year-2001
        out = out.set("hansen_loss_frac_prior", loss.reduceRegion(ee.Reducer.mean(), box, 30).get("loss"))
        epoch = ee.Number(ee.Algorithms.If(year.lt(2020), 2015, 2020))
        built = ghsl.filter(ee.Filter.calendarRange(epoch, epoch, "year")).first().select("built_surface")
        out = out.set("ghsl_built_frac", built.divide(10000).reduceRegion(ee.Reducer.mean(), box, 100).get("built_surface"))
        dwc = dw.filterDate(end.advance(-365, "day"), end).filterBounds(box).select(["built", "trees", "bare"]).mean()
        dv = dwc.reduceRegion(ee.Reducer.mean(), box, 10)
        out = out.set("dw_built_frac", dv.get("built")).set("dw_trees_frac", dv.get("trees")).set("dw_bare_frac", dv.get("bare"))
        return out.setGeometry(None)

    return points.map(per_point)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--points", required=True, help="Earth Engine table asset id of the uploaded panel points")
    ap.add_argument("--years", default="2015-2025")
    ap.add_argument("--config", default="configs/real_data.yaml")
    ap.add_argument("--folder", default="gee_exports")
    ap.add_argument("--dry-run", action="store_true", help="evaluate 3 rows of the first year and print them")
    a = ap.parse_args()
    init(a.project)
    cfg = load_cfg(a.config)
    y0, y1 = (int(x) for x in a.years.split("-"))
    pts = ee.FeatureCollection(a.points)
    ls, s2 = landsat_collection(), s2_collection()
    for y in range(y0, y1 + 1):
        sub = pts.filter(ee.Filter.stringStartsWith("date", str(y))).map(
            lambda f: f.setGeometry(ee.Geometry.Point([ee.Number(f.get("longitude")), ee.Number(f.get("latitude"))])))
        res = build(sub, cfg, ls, s2)
        if a.dry_run:
            print(ee.Feature(res.first()).getInfo()["properties"])
            return
        ee.batch.Export.table.toDrive(res, description=f"event_features_{y}", folder=a.folder,
                                      fileNamePrefix=f"event_features_{y}", fileFormat="CSV").start()
        print("started", y)


if __name__ == "__main__":
    main()
