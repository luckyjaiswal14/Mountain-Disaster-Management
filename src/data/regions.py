"""Region flags: in_domain, in_garhwal, in_rudraprayag (+ district name when polygons are available).

Preferred: district polygons (geoBoundaries ADM2, see scripts/fetch_boundaries.py).
Fallbacks, each recorded per row in `region_method`:
  district_code : the source's own district code (Bhusanket slide_no) for Garhwal membership only
  bbox_approx   : coarse boxes from config (upper-bound quality, NOT a district boundary)
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("regions")


def _norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def _in_box(df, b):
    return df.lat.between(b["lat_min"], b["lat_max"]) & df.lon.between(b["lon_min"], b["lon_max"])


def load_polygons(path):
    """Return list of (name, shapely geometry) from a GeoJSON file, or None if the file is absent / shapely missing.
    A git-lfs pointer file (tiny text) is detected and rejected with a clear message."""
    p = Path(path)
    if not p.exists():
        return None
    if p.stat().st_size < 1000 and b"git-lfs" in p.read_bytes():
        raise ValueError(f"{p} is a git-lfs pointer, not the data. Download the real file with scripts/fetch_boundaries.py")
    try:
        from shapely.geometry import shape
    except ImportError:
        log.warning("shapely not installed: polygon assignment skipped (pip install shapely)")
        return None
    gj = json.load(open(p, encoding="utf-8"))
    return [(f["properties"].get("shapeName") or f["properties"].get("NAME_2") or "", shape(f["geometry"])) for f in gj["features"]]


def assign(df, cfg, root=Path(".")):
    out = df.copy()
    st = cfg["study"]
    out["in_domain"] = _in_box(out, st["domain_bbox"]) & out.lat.notna()
    # the box also covers parts of Himachal/Nepal/Tibet; drop records that the source itself labels as another state
    out["in_domain"] &= ~out.state.fillna("").astype(str).str.upper().isin([x.upper() for x in st.get("exclude_state_labels", [])])
    out["in_garhwal"], out["in_rudraprayag"] = False, False
    out["region_method"] = "none"
    polys = load_polygons(Path(root) / cfg["paths"]["boundaries_geojson"])
    info = {"polygons": False, "matched_garhwal": [], "matched_rudraprayag": [], "n_polygons": 0}
    if polys:
        from shapely.geometry import Point
        from shapely.strtree import STRtree
        names = [n for n, _ in polys]
        geoms = [g for _, g in polys]
        tree = STRtree(geoms)
        gar = {_norm(a) for a in st["garhwal_district_aliases"]}
        rud = {_norm(a) for a in st["rudraprayag_aliases"]}
        info.update(polygons=True, n_polygons=len(polys),
                    matched_garhwal=sorted({n for n in names if _norm(n) in gar}),
                    matched_rudraprayag=sorted({n for n in names if _norm(n) in rud}))
        for i in out.index[out.in_domain]:
            pt = Point(out.at[i, "lon"], out.at[i, "lat"])
            hit = [j for j in tree.query(pt, predicate="intersects")]
            if not hit:
                out.at[i, "region_method"] = "polygon_none"
                continue
            nm = names[hit[0]]
            out.at[i, "district"] = nm
            out.at[i, "in_garhwal"] = _norm(nm) in gar
            out.at[i, "in_rudraprayag"] = _norm(nm) in rud
            out.at[i, "region_method"] = "polygon"
        return out, info
    # a district code printed by the source wins over the box; the box is used only when there is no code
    code = out.district_code_raw.fillna("").str.upper()
    has_code = code != ""
    gar = {c.upper() for c in st["garhwal_slide_codes"]}
    rud = {c.upper() for c in st["rudraprayag_slide_codes"]}
    out["in_garhwal"] = out.in_domain & np.where(has_code, code.isin(gar), _in_box(out, st["garhwal_bbox"]))
    out["in_rudraprayag"] = out.in_domain & np.where(has_code, code.isin(rud), _in_box(out, st["rudraprayag_bbox"]))
    out.loc[out.in_domain, "region_method"] = np.where(has_code[out.in_domain], "district_code", "bbox_approx")
    return out, info
