#!/usr/bin/env python3
"""Real-data panel builder. Three steps, run in order (each prints what it needs if inputs are missing):

  audit   : label feasibility table + road-bias report (needs static cells CSV from GEE + your inventory CSV)
  points  : writes data/processed/panel_points.csv (upload this to Earth Engine as a table asset)
  merge   : merges GEE event exports -> data/processed/real_panel.csv + outputs/reports/feature_quality.md

  python scripts/build_real_panel.py audit  --cells data/external/cells_with_roads.csv
  python scripts/build_real_panel.py points --cells data/external/cells_with_roads.csv
  python scripts/build_real_panel.py merge  --cells data/external/cells_with_roads.csv --events 'data/external/event_features_*.csv' [--quakes data/external/quakes.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_real import labels as L  # noqa: E402
from data_real import merge as M  # noqa: E402
from data_real import panel as P  # noqa: E402
from data_real import quality as Q  # noqa: E402
from feature_engineering.real_features import REAL_FEATURE_SETS  # noqa: E402


def load(cfg_path, cells_path):
    cfg = yaml.safe_load(open(cfg_path))
    try:
        cells = pd.read_csv(cells_path)
    except FileNotFoundError:
        sys.exit(f"Cells CSV not found: {cells_path}. Run gee/01_export_static_cells.py, download the CSV, "
                 "then scripts/fetch_osm_roads.py.")
    return cfg, cells


def snapped_events(cfg, cells):
    lc = cfg["labels"]
    ev = L.load_inventory(ROOT / lc["csv"], lc["columns"])
    return L.snap_to_cells(ev, cells, lc["snap_max_km"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["audit", "points", "merge"])
    ap.add_argument("--config", default="configs/real_data.yaml")
    ap.add_argument("--cells", required=True)
    ap.add_argument("--events", default="data/external/event_features_*.csv")
    ap.add_argument("--quakes")
    a = ap.parse_args()
    cfg, cells = load(a.config, a.cells)
    s, e = cfg["period"]["start"], cfg["period"]["end"]
    out = ROOT / "outputs" / "reports"; out.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    ev = snapped_events(cfg, cells)
    sel = L.select_labels(ev, s, e, cfg["labels"]["max_location_accuracy_km"], cfg["labels"].get("keep_triggers"))

    if a.step == "audit":
        tab = L.feasibility_table(ev, s, e)
        bias = L.road_bias_report(sel, cells)
        md = ["# Label feasibility audit (REAL inventory)", f"period {s} to {e}; cells in region: {len(cells)}", "",
              tab.to_markdown(index=False), "", f"Selected for modelling (accuracy <= {cfg['labels']['max_location_accuracy_km']} km): {len(sel)} cell-days", "",
              "## Road bias", "```", json.dumps(bias, indent=2), "```", "",
              "Rule of thumb: with fewer than ~100 positives, per-fold PR-AUC is unstable and deep models are not defensible."]
        (out / "label_audit.md").write_text("\n".join(md)); print("\n".join(md))
    elif a.step == "points":
        if len(sel) == 0:
            sys.exit("0 usable events after filtering: modelling is not feasible with this inventory. See outputs/reports/label_audit (run audit).")
        pts = P.build_points(cells, sel, s, e, cfg, cfg["panel"]["seed"])
        pts.to_csv(ROOT / "data/processed/panel_points.csv", index=False)
        print(f"{len(pts)} points ({int(pts.label.sum())} positives) -> data/processed/panel_points.csv")
    else:
        pts = pd.read_csv(ROOT / "data/processed/panel_points.csv")
        df = M.build_panel(pts, M.read_event_exports(a.events), cells, a.quakes, cfg["features"]["rain_lag_days"])
        df.to_csv(ROOT / "data/processed/real_panel.csv", index=False)
        cols = sorted({c for v in REAL_FEATURE_SETS.values() for c in v if c in df})
        (out / "feature_quality.md").write_text(Q.report(df, cols))
        print(f"panel rows={len(df)} positives={int(df.historical_disaster_label.sum())}; report -> outputs/reports/feature_quality.md")


if __name__ == "__main__":
    main()
