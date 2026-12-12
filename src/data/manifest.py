"""Guard against merging Earth Engine exports that were made for an OLDER panel.

`python main.py phase3` rewrites data/processed/gee_points_panel.csv whenever inputs change (new inventory, new negatives).
Point ids can repeat across versions while the coordinates/dates differ, so an old export would merge silently and be wrong.
Two independent checks, both only WARN loudly (they never delete or fix anything):
  1. Submission record: each gee/1x script stores the sha256 of the points CSV it was run on in data/external/gee/submissions.json;
     phase3 compares it with the sha256 of the current gee_points_panel.csv.
  2. Content check: every merged block is compared with the current panel by point_id (stale ids, coverage) and, where the export
     carries them, by date/latitude/longitude.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(panel_points_csv, out_json, n_positives: int) -> dict:
    df = pd.read_csv(panel_points_csv)
    man = {"panel_file": Path(panel_points_csv).name, "sha256": file_sha(panel_points_csv), "n_rows": int(len(df)),
           "n_positives": int(n_positives), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(out_json).write_text(json.dumps(man, indent=2))
    return man


def record_submission(script: str, points_csv, ext_dir, n_points: int) -> None:
    """Called by the gee scripts right before they start export tasks."""
    f = Path(ext_dir) / "submissions.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(f.read_text()) if f.exists() else {}
    d[script] = {"points_file": Path(points_csv).name, "sha256": file_sha(points_csv), "n_points": int(n_points),
                 "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}
    f.write_text(json.dumps(d, indent=2))


def check_submissions(ext_dir, manifest: dict) -> list[str]:
    f = Path(ext_dir) / "submissions.json"
    if not f.exists():
        return ["no data/external/gee/submissions.json: cannot confirm which panel the exports were made for (exports from before this guard existed, or made by hand). "
                "Re-submit the gee/10, 11, 12 scripts if the panel changed since."]
    out = []
    for script, rec in json.loads(f.read_text()).items():
        if rec.get("points_file") == manifest["panel_file"] and rec["sha256"] != manifest["sha256"]:
            out.append(f"STALE: {script} was submitted on an OLDER {rec['points_file']} ({rec['n_points']} points, {rec['submitted']}); "
                       f"the current panel has {manifest['n_rows']} rows. Cancel old tasks, re-run the script, download the new exports.")
    return out


def check_block(name: str, blk: pd.DataFrame, panel: pd.DataFrame) -> list[str]:
    """Compare one merged export block with the current panel. `panel` needs point_id (+ optional latitude, longitude, date)."""
    ids = set(panel["point_id"].astype(str))
    bid = blk["point_id"].astype(str)
    out = []
    stale = int((~bid.isin(ids)).sum())
    cover = bid.isin(ids).sum() / max(len(ids), 1)
    if stale:
        out.append(f"{name}: {stale} export rows have point_ids that are NOT in the current panel (export from an older panel?)")
    if cover < 0.98:
        out.append(f"{name}: covers only {100 * cover:.1f}% of the current panel's points (missing chunks, failed tasks, or an older panel)")
    p = panel.assign(point_id=panel["point_id"].astype(str)).drop_duplicates("point_id").set_index("point_id")
    b = blk.assign(point_id=bid).drop_duplicates("point_id").set_index("point_id")
    common = b.index.intersection(p.index)
    if len(common):
        for col, tol in (("latitude", 1e-4), ("longitude", 1e-4)):
            if col in b and col in p:
                bad = int((np.abs(b.loc[common, col].astype(float) - p.loc[common, col].astype(float)) > tol).sum())
                if bad:
                    out.append(f"{name}: {bad} points have a different {col} than the current panel (older panel with reused ids)")
        if "date" in b and "date" in p:
            bad = int((b.loc[common, "date"].astype(str).str[:10] != p.loc[common, "date"].astype(str).str[:10]).sum())
            if bad:
                out.append(f"{name}: {bad} points have a different date than the current panel (older panel with reused ids)")
    return out
