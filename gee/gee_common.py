"""Shared helpers for the Earth Engine export scripts.

Authentication: run `earthengine authenticate` ONCE in your own terminal (browser sign-in with your
Google account), then `ee.Initialize(project=<your cloud project>)`. Never paste tokens into chat or code.
These scripts were written against the public Earth Engine Python API but could NOT be executed in the
build sandbox (no Earth Engine access there). Run the dry-run checks in docs/REAL_DATA.md first.
"""
import sys
from pathlib import Path

import ee
import yaml

ROOT = Path(__file__).resolve().parents[1]


def record_submission(script, points_csv, n_points):
    """Remember which points file (sha256) an export script ran on, so `python main.py phase3` can warn about stale exports."""
    sys.path.insert(0, str(ROOT))
    from src.data import manifest
    manifest.record_submission(script, points_csv, ROOT / "data" / "external" / "gee", n_points)


def init(project):
    try:
        ee.Initialize(project=project)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Earth Engine init failed ({e}). Run `earthengine authenticate` and pass --project.")


def load_cfg(path="configs/real_data.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def region_geometry(cfg, region_asset=None):
    if region_asset:
        return ee.FeatureCollection(region_asset).geometry()
    gaul = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(
        ee.Filter.stringContains("ADM2_NAME", cfg["region"]["gaul_name_contains"]))
    return gaul.geometry()


def cell_box(lat, lon, cfg):
    r = cfg["region"]
    return ee.Geometry.Rectangle([lon - r["cell_deg_lon"] / 2, lat - r["cell_deg_lat"] / 2,
                                  lon + r["cell_deg_lon"] / 2, lat + r["cell_deg_lat"] / 2], None, False)


# ---------- optical: cloud masking + indices (formulae justified in docs/REAL_DATA.md) ----------
def _landsat_prep(img):
    qa = img.select("QA_PIXEL")
    bad = qa.bitwiseAnd(1 << 1).Or(qa.bitwiseAnd(1 << 3)).Or(qa.bitwiseAnd(1 << 4)).Or(qa.bitwiseAnd(1 << 5))
    sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
    return sr.rename(["blue", "green", "red", "nir", "swir1", "swir2"]).updateMask(bad.Not())


def landsat_prep(img):
    """Public alias of the cloud/shadow/snow masking + scaling used for Landsat C2 L2."""
    return _landsat_prep(img)


def landsat_raw():
    """Unmasked L8+L9 Collection 2 Level 2. Filter by date/bounds BEFORE mapping `_landsat_prep` (much cheaper per point)."""
    return ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))


def landsat_collection():
    return landsat_raw().map(_landsat_prep)


def s2_collection():
    """Sentinel-2 L2A harmonised + Cloud Score+ (cs_cdf >= 0.6). L2A coverage over India is reliable from ~2018-12."""
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    linked = s2.linkCollection(csp, ["cs_cdf"])

    def prep(img):
        sr = img.select(["B2", "B3", "B4", "B8", "B11", "B12"]).multiply(0.0001)
        return sr.rename(["blue", "green", "red", "nir", "swir1", "swir2"]).updateMask(img.select("cs_cdf").gte(0.6))
    return linked.map(prep)


def add_indices(img):
    nd = lambda a, b, n: img.normalizedDifference([a, b]).rename(n)
    bsi = img.expression("((S1 + R) - (N + B)) / ((S1 + R) + (N + B))",
                         {"S1": img.select("swir1"), "R": img.select("red"), "N": img.select("nir"),
                          "B": img.select("blue")}).rename("bsi")
    return ee.Image.cat([nd("nir", "red", "ndvi"), nd("nir", "swir2", "nbr"), nd("green", "nir", "ndwi"),
                         nd("nir", "swir1", "ndmi"), bsi])


def composite(col, start, end, geom):
    c = col.filterDate(start, end).filterBounds(geom)
    # n_valid is exported so the quality report can show how many clear observations back each value
    return add_indices(c.median()), c.count().select("blue").rename("n_valid")
