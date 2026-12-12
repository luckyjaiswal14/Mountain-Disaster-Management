#!/usr/bin/env python3
"""Static terrain + land-cover features at arbitrary points (events now, negatives in Phase 3).

Input : CSV with point_id, latitude, longitude  (data/processed/gee_points_events.csv)
Output: Drive CSV `static_point_features` -> download to data/external/gee/static_point_features.csv

  earthengine authenticate            # once, in your terminal; never paste tokens anywhere
  python gee/10_static_point_features.py --project YOUR_CLOUD_PROJECT --points data/processed/gee_points_events.csv

Datasets (verify availability in your account; collection ids as of writing, NOT executed in the build sandbox):
  COPERNICUS/DEM/GLO30 (30 m)        -> elevation, slope, aspect (sin/cos), curvature (Laplacian proxy), relief_std_500m
  MERIT/Hydro/v1_0_1 (~90 m)         -> upa (km2), twi_approx, stream_dist_m (streams = upa >= --stream-km2)
  ESA/WorldCover/v200 (10 m, 2021)   -> fractions of tree/shrub/grass/crop/built/bare within 500 m
  JRC/GHSL/P2023A/GHS_BUILT_S (2020) -> built_surface_frac_2020 (m2 built per 100 m cell / 10000)
TEMPORAL CAVEAT: land cover and built-up are single-year snapshots (2020/2021) applied to events 2005-2025. They are static
context, not event-time conditions; the paper must say so. Time-varying optical features (NDVI etc., with the 30-day gap)
are Phase 3. TWI here is approximate (MERIT upstream area / 90 m over Copernicus slope); no lithology/soil is exported (no GEE source).
"""
import argparse

import ee
import pandas as pd

from gee_common import record_submission


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--points", default="data/processed/gee_points_events.csv")
    ap.add_argument("--stream-km2", type=float, default=1.0)
    ap.add_argument("--buffer-m", type=float, default=500)
    ap.add_argument("--folder", default="landslide_phase2")
    ap.add_argument("--prefix", default="static", help="export file prefix; use static_j5km etc. for jittered-label sensitivity runs")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    pts = pd.read_csv(a.points)
    record_submission("10_static_point_features", a.points, len(pts))   # lets phase3 warn if the panel changes later
    if len(pts) > 4500:
        raise SystemExit("More than 4500 points: split the CSV (Earth Engine request size limits).")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {"point_id": str(r.point_id)}) for r in pts.itertuples()])

    col = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    dem = col.mosaic().setDefaultProjection(col.first().projection()).rename("elevation")
    slope = ee.Terrain.slope(dem).rename("slope")
    asp = ee.Terrain.aspect(dem)
    aspect_sin, aspect_cos = asp.multiply(3.141592653589793 / 180).sin().rename("aspect_sin"), asp.multiply(3.141592653589793 / 180).cos().rename("aspect_cos")
    curv = dem.convolve(ee.Kernel.laplacian8(normalize=False)).rename("curvature_laplacian")   # proxy: sign/rank only
    relief = dem.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.circle(500, "meters")).rename("relief_std_500m")
    terrain = ee.Image.cat([dem, slope, aspect_sin, aspect_cos, curv, relief])

    hydro = ee.Image("MERIT/Hydro/v1_0_1")
    upa = hydro.select("upa").rename("upa_km2")
    stream = upa.gte(a.stream_km2).selfMask()
    stream_dist = stream.fastDistanceTransform(256).sqrt().multiply(90).rename("stream_dist_m")   # pixel distance x ~90 m
    a_spec = upa.multiply(1e6).divide(90)                                                          # specific catchment area, m
    twi = a_spec.divide(slope.max(0.5).multiply(3.141592653589793 / 180).tan()).log().rename("twi_approx")
    hyd = ee.Image.cat([upa, twi, stream_dist])

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    classes = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50, "bare": 60, "snow": 70, "water": 80}  # snow/water used to drop implausible negatives
    wc_frac = ee.Image.cat([wc.eq(v).rename(f"wc_{k}_frac") for k, v in classes.items()])
    ghsl = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020").select("built_surface").divide(10000).rename("built_surface_frac_2020")

    pt = lambda img, scale, red=ee.Reducer.first(): img.reduceRegions(fc, red, scale)
    out = pt(terrain, 30)
    # join the other layers by point_id (client-side merge afterwards is simpler and safer: export separate tables)
    tasks = {"terrain": out, "hydro": pt(hyd, 90),
             "landcover": wc_frac.reduceRegions(fc.map(lambda f: f.buffer(a.buffer_m)), ee.Reducer.mean(), 10).map(lambda f: f.setGeometry(None)),
             "ghsl": pt(ghsl, 100)}
    for name, table in tasks.items():
        t = ee.batch.Export.table.toDrive(collection=table, description=f"{a.prefix}_{name}", folder=a.folder,
                                          fileNamePrefix=f"{a.prefix}_{name}", fileFormat="CSV")
        t.start()
        print("started export", name, t.id)
    print("When all four finish, download Drive/landslide_phase2/static_*.csv into data/external/gee/ then run: python main.py phase2")


if __name__ == "__main__":
    main()
