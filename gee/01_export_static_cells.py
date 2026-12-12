#!/usr/bin/env python3
"""Export the 1 km cell grid + STATIC / slowly varying features for the study district.

Output: Drive CSV `rudraprayag_static_cells` with one row per cell inside the district.
Features (all per-cell means unless stated), with provenance:
  elevation, slope, slope_max, aspect_sin/cos, curvature, relief_std : Copernicus GLO-30 DEM (COPERNICUS/DEM/GLO30)
  elev_srtm_diff   : mean(GLO-30 - SRTM) metres, QA only (DEM agreement check; not a model feature)
  twi              : ln(upstream_area / tan(slope)) with MERIT Hydro upa (MERIT/Hydro/v1_0_1), approximation
  wc_*             : ESA WorldCover v200 (2021) class fractions (tree, shrub, grass, crop, built, bare, water)
  hansen_loss_*    : Hansen GFC cumulative loss fraction, per loss year (time-aware features are built in script 02)
  road_dist_km     : NOT in Earth Engine. Added locally by scripts/fetch_osm_roads.py (OSM, ODbL).
Usage:
  python gee/01_export_static_cells.py --project YOUR_GCP_PROJECT [--region-asset users/you/rudraprayag]
"""
import argparse
import math

import ee
from gee_common import init, load_cfg, region_geometry

HANSEN = "UMD/hansen/global_forest_change_2024_v1_12"  # if not found in your catalog use ..._2023_v1_11


def build_grid(cfg, geom):
    r = cfg["region"]
    b = geom.bounds()
    coords = ee.List(ee.List(b.coordinates().get(0)))
    ll, ur = ee.List(coords.get(0)), ee.List(coords.get(2))
    lon0, lat0, lon1, lat1 = ee.Number(ll.get(0)), ee.Number(ll.get(1)), ee.Number(ur.get(0)), ee.Number(ur.get(1))
    olat, olon, dlat, dlon = r["grid_origin"]["lat"], r["grid_origin"]["lon"], r["cell_deg_lat"], r["cell_deg_lon"]
    row0, row1 = lat0.subtract(olat).divide(dlat).floor(), lat1.subtract(olat).divide(dlat).ceil()
    col0, col1 = lon0.subtract(olon).divide(dlon).floor(), lon1.subtract(olon).divide(dlon).ceil()

    def per_row(row):
        row = ee.Number(row)

        def per_col(col):
            col = ee.Number(col)
            lat = row.add(0.5).multiply(dlat).add(olat)
            lon = col.add(0.5).multiply(dlon).add(olon)
            box = ee.Geometry.Rectangle([lon.subtract(dlon / 2), lat.subtract(dlat / 2),
                                         lon.add(dlon / 2), lat.add(dlat / 2)], None, False)
            return ee.Feature(box, {"cell_id": row.multiply(10000).add(col).int(), "latitude": lat, "longitude": lon})
        return ee.List.sequence(col0, col1.subtract(1)).map(per_col)

    cells = ee.FeatureCollection(ee.List.sequence(row0, row1.subtract(1)).map(per_row).flatten())
    return cells.filterBounds(geom)  # keeps cells touching the district (edge cells are partial; see docs)


def static_image(geom):
    dem_c = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    proj = dem_c.first().select(0).projection()
    dem = dem_c.mosaic().setDefaultProjection(proj).resample("bilinear").reproject("EPSG:32644", None, 30)
    slope = ee.Terrain.slope(dem).rename("slope")
    aspect = ee.Terrain.aspect(dem)
    asp_s = aspect.multiply(math.pi / 180).sin().rename("aspect_sin")
    asp_c = aspect.multiply(math.pi / 180).cos().rename("aspect_cos")
    # mean-curvature proxy: Laplacian of the DEM / (res^2); positive = concave (convergent flow)
    curv = dem.convolve(ee.Kernel.laplacian8(1, False)).divide(8 * 30 * 30).rename("curvature")
    srtm = ee.Image("USGS/SRTMGL1_003").reproject("EPSG:32644", None, 30)
    diff = dem.subtract(srtm).rename("elev_srtm_diff")
    upa = ee.Image("MERIT/Hydro/v1_0_1").select("upa").rename("upa_km2")  # upstream area, 90 m
    tanb = slope.multiply(math.pi / 180).tan().max(0.01)
    twi = upa.multiply(1e6).max(90 * 90).divide(tanb).log().rename("twi")
    wc = ee.Image("ESA/WorldCover/v200").select("Map")
    classes = {"wc_tree": 10, "wc_shrub": 20, "wc_grass": 30, "wc_crop": 40, "wc_built": 50, "wc_bare": 60, "wc_water": 80}
    wc_bands = [wc.eq(v).rename(k) for k, v in classes.items()]
    hansen = ee.Image(HANSEN)
    loss_year = hansen.select("lossyear")  # 1..N => 2001..2000+N
    loss_bands = [loss_year.eq(y - 2000).rename(f"hansen_loss_{y}") for y in range(2014, 2025)]
    mean_bands = [dem.rename("elevation"), slope, asp_s, asp_c, curv, twi, diff] + wc_bands + loss_bands
    other = [slope.rename("slope_max"), dem.rename("relief_std")]
    return ee.Image.cat(mean_bands + other)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--region-asset")
    ap.add_argument("--config", default="configs/real_data.yaml")
    ap.add_argument("--folder", default="gee_exports")
    ap.add_argument("--dry-run", action="store_true", help="only print the cell count and band names")
    a = ap.parse_args()
    init(a.project)
    cfg = load_cfg(a.config)
    geom = region_geometry(cfg, a.region_asset)
    cells = build_grid(cfg, geom)
    img = static_image(geom)
    names = img.bandNames().getInfo()
    n_mean = len(names) - 2
    mean_names, max_names, std_names = names[:n_mean], ["slope_max"], ["relief_std"]
    red = (ee.Reducer.mean().forEach(mean_names)
           .combine(ee.Reducer.max().forEach(max_names), "", False)
           .combine(ee.Reducer.stdDev().forEach(std_names), "", False))
    out = img.reduceRegions(collection=cells, reducer=red, scale=30, crs="EPSG:32644")
    print("bands:", names)
    print("cells in district:", cells.size().getInfo())
    if a.dry_run:
        print("first cell:", out.first().getInfo()["properties"])
        return
    task = ee.batch.Export.table.toDrive(out, description="rudraprayag_static_cells", folder=a.folder,
                                         fileNamePrefix="rudraprayag_static_cells", fileFormat="CSV")
    task.start()
    print("export started: check https://code.earthengine.google.com/tasks ; download CSV to data/external/")


if __name__ == "__main__":
    main()
