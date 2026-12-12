#!/usr/bin/env python3
"""Pipeline entry point (real-data track, Phases 1-6). Run from the project folder, in your activated .venv.

  python main.py phase1   inventory -> de-duplicate -> regions -> audit -> decision gate   (reports/results/)
  python main.py phase2   event points for Earth Engine/OSM + feature availability        [--scenario permissive]
  python main.py phase3   negatives, panel, feature merge, leakage report
  python main.py phase4   baselines (needs data/processed/panel_features.csv)
  python main.py phase5   RF / GB / MLP / ensembles                                         [--quick] [--save]
  python main.py holdout  70/30 GROUPED hold-out of the Phase 5 model set                [--test-size 0.3] [--leaky-compare]
  python main.py fivemodel  RF/XGBoost/MLP/LightGBM/ExtraTrees on the same 70/30 split, CIs, confusion matrices, curves   [--quick]
  python main.py phase6   figures, interpretability, bias and label-displacement analyses
Phase 7 (dashboard): streamlit run app/streamlit_app.py.  Step-by-step order: docs/RUN_CHECKLIST.md.
Common option: --config configs/config.yaml
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data import audit, collect_data, decision_gate, deduplicate, inventory, manifest, negatives, panel, preprocess, regions  # noqa: E402
from src.evaluation import five_model, holdout, run_baselines, run_models, run_phase6  # noqa: E402

log = logging.getLogger("main")


def phase1(cfg_path):
    cfg = inventory.load_config(cfg_path)
    np.random.seed(cfg["seed"])
    raw = collect_data.collect(cfg, ROOT)
    if raw.empty:
        sys.exit("No source files found. See docs/PHASE1.md for what to download (nothing is fabricated).")
    inv_dir, tdir, rdir = (ROOT / cfg["paths"][k] for k in ("inventory_dir", "tables_dir", "results_dir"))
    for d in (inv_dir, tdir, rdir):
        d.mkdir(parents=True, exist_ok=True)
    inventory.save(raw, inv_dir / "inventory_raw.csv")
    df, info = regions.assign(raw, cfg, ROOT)
    dd = cfg["dedup"]
    # de-duplicate only inside the Uttarakhand domain; outside records are kept in the file but never merged
    sub = df[df.in_domain].copy()
    sub = deduplicate.deduplicate(sub, dd["date_tolerance_days"], dd["distance_km"], dd["source_priority"], dd["within_source_km"])
    df["is_duplicate"] = False
    df["duplicate_of"] = ""
    df.loc[sub.index, "is_duplicate"] = sub["is_duplicate"].to_numpy()
    df.loc[sub.index, "duplicate_of"] = sub["duplicate_of"].to_numpy()
    sens = deduplicate.duplicate_sensitivity(df[df.in_domain], dd["sensitivity"], dd["source_priority"], dd["within_source_km"])
    inventory.save(df, inv_dir / "inventory_deduplicated.csv")
    kept = df[audit.usable_mask(df) & df.in_domain & ~df.is_duplicate]
    tabs = {"per_source": audit.per_source(df), "accuracy": audit.accuracy_distribution(kept),
            "missing": audit.missing_values(df), "years": audit.region_breakdown(kept)}
    for k, t in tabs.items():
        t.to_csv(tdir / f"audit_{k}.csv", index=k == "years")
    sens.to_csv(tdir / "audit_dedup_sensitivity.csv", index=False)
    (rdir / "data_audit.md").write_text(audit.render_markdown(df, info, sens, tabs, cfg), encoding="utf-8")
    gate = decision_gate.run(df, cfg)
    (rdir / "decision_gate.json").write_text(json.dumps(gate, indent=2, default=str))
    md = decision_gate.render_markdown(gate, cfg, provisional=not info["polygons"])
    (rdir / "decision_gate.md").write_text(md, encoding="utf-8")
    if raw.attrs.get("missing_sources"):
        print("Enabled sources with no file (skipped):", raw.attrs["missing_sources"])
    print((rdir / "data_audit.md").read_text(encoding="utf-8")); print(md)


def phase2(cfg_path, scenario):
    """Event points for Earth Engine / OSM, then merge whatever feature blocks exist (never fabricates a missing one)."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / cfg["paths"]["inventory_dir"] / "inventory_deduplicated.csv"
    if not f.exists():
        sys.exit("Run `python main.py phase1` first.")
    inv = pd.read_csv(f, parse_dates=["event_date", "date_end"])
    ev = preprocess.select_events(inv, cfg, scenario)
    proc = ROOT / "data" / "processed"; proc.mkdir(parents=True, exist_ok=True)
    ev.to_csv(proc / "events_garhwal.csv", index=False)
    pts = preprocess.gee_points(ev)
    pts.to_csv(proc / "gee_points_events.csv", index=False)
    print(f"{len(ev)} events ({int(ev.in_rudraprayag.sum())} in Rudraprayag), scenario={scenario} -> data/processed/gee_points_events.csv")
    ext = ROOT / "data" / "external" / "gee"
    merged = ev[["point_id", "event_date", "lat", "lon", "district", "in_rudraprayag", "region_method", "source", "location_accuracy_km", "trigger_class"]].copy()
    merged["point_id"] = merged["point_id"].astype(str)
    for name, blk in (("rainfall", preprocess.rain_block(ext, offset=0)), ("static", preprocess.static_block(ext)),
                      ("anthropogenic", preprocess.anth_block(ROOT, pts))):
        if blk is None:
            print(f"  {name}: not available yet (see reports/results/feature_availability.md)")
            continue
        blk.to_csv(proc / f"features_{name}.csv", index=False)
        merged = merged.merge(blk, on="point_id", how="left")
        print(f"  {name}: merged {blk.shape[1] - 1} columns")
    have_any = merged.shape[1] > 10
    if have_any:
        merged.to_csv(proc / "phase2_event_features.csv", index=False)
    rdir = ROOT / cfg["paths"]["results_dir"]; rdir.mkdir(parents=True, exist_ok=True)
    md = preprocess.availability(ROOT, merged if have_any else None)
    (rdir / "feature_availability.md").write_text(md, encoding="utf-8"); print(md)


def phase4(cfg_path):
    """Baselines only. Needs data/processed/panel_features.csv (real exports merged by phase3); never fabricates a panel."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / "data" / "processed" / "panel_features.csv"
    if not f.exists():
        sys.exit("data/processed/panel_features.csv not found: run the Earth Engine/OSM exports and `python main.py phase3` (docs/PHASE3.md).")
    df = pd.read_csv(f)
    res = run_baselines.run(df, cfg, ROOT / cfg["paths"]["tables_dir"])
    md = run_baselines.render(res, cfg)
    (ROOT / cfg["paths"]["results_dir"] / "phase4_baselines.md").write_text(md, encoding="utf-8")
    print(md)


def phase5(cfg_path, quick=False, save=False):
    """RF / GB / MLP / ensembles on the real merged panel (never on fixtures). --quick skips leave-one-year-out (many folds)."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / "data" / "processed" / "panel_features.csv"
    if not f.exists():
        sys.exit("data/processed/panel_features.csv not found: finish the exports and `python main.py phase3` first.")
    df = pd.read_csv(f)
    schemes = ["spatial_block_cv", "leave_rudraprayag_out"] if quick else None
    res = run_models.run(df, cfg, ROOT / cfg["paths"]["tables_dir"], schemes)
    md = run_models.render(res, cfg)
    (ROOT / cfg["paths"]["results_dir"] / "phase5_models.md").write_text(md, encoding="utf-8"); print(md)
    if save:
        print(run_models.save_models(df, cfg, ROOT / "models"))


def holdout_phase(cfg_path, test_size=0.3, leaky=False):
    """70/30 grouped hold-out (blocks + compact date-clusters kept whole). Fit/tune on 70 % only; report CIs. See src/evaluation/holdout.py."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / "data" / "processed" / "panel_features.csv"
    if not f.exists():
        sys.exit("data/processed/panel_features.csv not found: finish the exports and `python main.py phase3` first.")
    df = pd.read_csv(f)
    res = holdout.run(df, cfg, ROOT / cfg["paths"]["tables_dir"], test_size, leaky_compare=leaky)
    md = holdout.render(res, cfg, test_size)
    (ROOT / cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["paths"]["results_dir"] / "holdout_70_30.md").write_text(md, encoding="utf-8"); print(md)


def fivemodel_phase(cfg_path, quick=False):
    """Five-model comparison on the grouped 70/30 hold-out. Needs `python main.py holdout` first (reuses its split file). See src/evaluation/five_model.py."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / "data" / "processed" / "panel_features.csv"
    if not f.exists():
        sys.exit("data/processed/panel_features.csv not found: run `python main.py phase3` first.")
    out = ROOT / "reports" / "five_model"
    split = ROOT / cfg["paths"]["tables_dir"] / "holdout_split_assignment.csv"
    if not split.exists():
        print("holdout_split_assignment.csv not found: the split is recomputed with the same seed (run `python main.py holdout` to store it).")
    five_model.run(pd.read_csv(f), cfg, out, split_file=split, quick=quick)
    res = json.loads((out / "metrics.json").read_text())
    names = [k for k in res if not k.startswith("_")]
    md = five_model.render(res, [m for m in five_model.HEADLINE if m in names])
    (ROOT / cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["paths"]["results_dir"] / "five_model_holdout.md").write_text(md, encoding="utf-8"); print(md)
    try:
        five_model.figures(res, json.loads((out / "curves.json").read_text()), ROOT / "reports" / "figures", [m for m in five_model.HEADLINE if m in names])
    except ImportError:
        print("matplotlib missing: figures skipped.")


def phase6(cfg_path):
    """Figures, interpretability, bias and label-displacement analyses on the real panel (run phase5 first for OOF-based plots)."""
    cfg = inventory.load_config(cfg_path)
    f = ROOT / "data" / "processed" / "panel_features.csv"
    if not f.exists():
        sys.exit("data/processed/panel_features.csv not found: finish the exports and `python main.py phase3` first.")
    df = pd.read_csv(f)
    ev = ROOT / "data" / "processed" / "events_garhwal.csv"
    events = pd.read_csv(ev) if ev.exists() else None
    res = run_phase6.run(df, cfg, ROOT, events)
    md = run_phase6.render(res)
    (ROOT / cfg["paths"]["results_dir"] / "phase6_report.md").write_text(md, encoding="utf-8"); print(md)


LEAKAGE_RULES = """| # | Rule (project brief) | Where enforced |
|---|---|---|
| 1 | Optical features end >= 30 days before the event | `gee/12_point_optical.py` window [t-365, t-30]; `panel.validate_optical_gap` aborts on violation |
| 2 | Rainfall windows end on the event day (event-day classification) | `rainfall_features.py` (end_offset_days=0); offset 1 reserved for a separate day-ahead experiment |
| 3 | Negatives are season-matched | `negatives.sample_negatives` (day-of-year +/- window); re-checked by `verify_negatives` |
| 4 | No negatives within +/-3 days of known events | `negatives.Exclusion` (whole inventory incl. duplicates, within the radius); re-checked |
| 5 | No spatial overlap between train and validation blocks | `block_id` (10 km) written to the panel; used as CV groups in Phase 6 |
| 6 | Imputation, scaling, selection, resampling only on training folds | NOT done in Phase 3: features keep NaN; weights are stored, not applied. Enforced in Phase 4-6 pipelines |
| 7 | No post-event imagery | same as 1; land cover/GHSL are single-year snapshots (2020/21) documented as static context |
"""


def phase3(cfg_path):
    """Negatives, panel table, feature merge, plausibility filter, road-bias weights, leakage report. No models."""
    cfg = inventory.load_config(cfg_path)
    proc = ROOT / "data" / "processed"
    evf = proc / "events_garhwal.csv"
    invf = ROOT / cfg["paths"]["inventory_dir"] / "inventory_deduplicated.csv"
    if not (evf.exists() and invf.exists()):
        sys.exit("Run `python main.py phase1` and `python main.py phase2` first.")
    ev = pd.read_csv(evf, parse_dates=["event_date", "date_end"])
    inv = pd.read_csv(invf, parse_dates=["event_date", "date_end"])
    pos = pd.DataFrame({"point_id": ev.point_id.astype(str), "latitude": ev.lat, "longitude": ev.lon, "date": ev.event_date.dt.strftime("%Y-%m-%d")})
    poly = rpoly = None
    polys = regions.load_polygons(ROOT / cfg["paths"]["boundaries_geojson"])
    if polys:
        from shapely.ops import unary_union
        gar = {regions._norm(a) for a in cfg["study"]["garhwal_district_aliases"]}
        sel = [g for n, g in polys if regions._norm(n) in gar]
        poly = unary_union(sel) if sel else None
        rsel = [g for n, g in polys if regions._norm(n) in {regions._norm(a) for a in cfg["study"]["rudraprayag_aliases"]}]
        rpoly = unary_union(rsel) if rsel else None
    neg, st = negatives.sample_negatives(pos, inv, cfg, poly)
    checks = negatives.verify_negatives(neg, pos, inv, cfg)
    pan = panel.build_panel(ev, neg, cfg["panel"]["block_km"], rpoly, cfg["study"]["rudraprayag_bbox"])
    pan.to_csv(proc / "panel_points.csv", index=False)
    pan[["point_id", "latitude", "longitude", "date"]].to_csv(proc / "gee_points_panel.csv", index=False)
    ext = ROOT / "data" / "external" / "gee"
    man = manifest.write_manifest(proc / "gee_points_panel.csv", proc / "panel_manifest.json", int((pan.label == 1).sum()))
    guard = manifest.check_submissions(ext, man) if ext.exists() else []
    feat, notes = pan.copy(), []
    for name, blk in (("rainfall", preprocess.rain_block(ext, 0)), ("static", preprocess.static_block(ext)),
                      ("optical", preprocess.optical_block(ext)), ("anthropogenic", preprocess.anth_block(ROOT, pan))):
        if blk is None:
            notes.append(f"{name}: not available yet")
            continue
        if name != "anthropogenic":
            guard += manifest.check_block(name, blk, pan)
        feat = feat.merge(blk.drop(columns=[c for c in blk.columns if c in ("date", "latitude", "longitude") and c in feat]), on="point_id", how="left")
        notes.append(f"{name}: merged {blk.shape[1] - 1} columns for {blk.point_id.nunique()} points")
    gap_info, filt, wnote = {"checked": False}, None, "road weights: need OSM road_dist_km"
    merged_any = feat.shape[1] > pan.shape[1]
    if merged_any:
        gap_info = panel.validate_optical_gap(feat, cfg["optical"]["gap_days"])
        feat, filt = panel.plausibility_filter(feat, cfg["panel"]["plausibility"])
        if "road_dist_km" in feat:
            rw = cfg["panel"]["road_weight"]
            feat["road_bias_weight"] = panel.road_bias_weights(feat, rw["n_bins"], tuple(rw["clip"]))
            n, p_ = feat[feat.label == 0], feat[feat.label == 1]
            wnote = (f"road weights: median road distance km - positives {p_.road_dist_km.median():.2f}, negatives unweighted {n.road_dist_km.median():.2f}, "
                     f"negatives weighted {panel.weighted_median(n.road_dist_km.dropna(), feat.loc[n.road_dist_km.notna().index, 'road_bias_weight']):.2f}")
        feat.to_csv(proc / "panel_features.csv", index=False)
    for g in guard:
        log.warning("PANEL/EXPORT MISMATCH: %s", g)
    rdir = ROOT / cfg["paths"]["results_dir"]; rdir.mkdir(parents=True, exist_ok=True)
    md = ["# Phase 3: panel construction and leakage report", "",
          "No model has been trained and no performance number exists. Negatives are SAMPLED non-events, not confirmed landslide-free observations.", "",
          LEAKAGE_RULES, "## Panel", "",
          f"positives {int((pan.label == 1).sum())}; negatives {len(neg)} (A: same place, other date = {int((neg.neg_type == 'A').sum())}; "
          f"B: other place = {int((neg.neg_type == 'B').sum())}); requested {st['requested']}, failed {st['failed']}; "
          f"Type B region method: {st['type_b_region_method']}" + (" (APPROXIMATE box; fetch polygons and re-run)" if st["type_b_region_method"] != "polygon" else ""), "",
          "## Independent re-check of the sampling rules", "",
          f"- negatives violating the +/-{cfg['panel']['exclusion_days']} day / {cfg['panel']['exclusion_radius_km']} km exclusion: **{checks['violating_exclusion']}**",
          f"- negatives outside the season window: **{checks['outside_season_window']}**; duplicate rows: {checks['duplicate_rows']}; coincident with a positive: {checks['coincide_with_positive']}",
          f"- month share positives: {checks['month_share_pos']}", f"- month share negatives: {checks['month_share_neg']}", "",
          "## Feature merge", ""] + [f"- {n}" for n in notes] + ["", "## Panel / export consistency guard", ""] + (
              [f"- **WARNING** {g}" for g in guard] or ["- no mismatch detected between the exports and the current panel"]) + ["", "## Other merge checks", ""] + [
          f"- optical gap check: {gap_info}", f"- plausibility filter (negatives dropped): {filt}", f"- {wnote}", "",
          "## Design cautions", "",
          "- Type A rows share static features with their positive, so only date-varying features can separate them; Type B is the easier spatial task. Report them separately.",
          "- Random Type B sites in a mountain district include rarely visited terrain where slides would not be reported: this is the reporting-bias problem, not a fix for it.",
          "- Block ids and years are stored for spatial-block and leave-one-year-out CV (Phase 6). One storm (2013-06-16) holds a large share of positives; split by event cluster."]
    (rdir / "phase3_leakage_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["phase1", "phase2", "phase3", "phase4", "phase5", "holdout", "fivemodel", "phase6"])
    ap.add_argument("--quick", action="store_true", help="phase5: skip leave-one-year-out; fivemodel: 40 bootstrap draws (smoke test only)")
    ap.add_argument("--save", action="store_true", help="phase5: also save full-panel models to models/")
    ap.add_argument("--test-size", type=float, default=0.3, help="holdout: share of rows in the test set (default 0.3 = 70/30)")
    ap.add_argument("--leaky-compare", action="store_true", help="holdout: also score a naive random-row 70/30 split, labelled LEAKY")
    ap.add_argument("--scenario", default="permissive", choices=["permissive", "accuracy_documented"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    {"phase1": lambda: phase1(a.config), "phase2": lambda: phase2(a.config, a.scenario), "phase3": lambda: phase3(a.config), "phase4": lambda: phase4(a.config), "phase5": lambda: phase5(a.config, a.quick, a.save), "holdout": lambda: holdout_phase(a.config, a.test_size, a.leaky_compare), "fivemodel": lambda: fivemodel_phase(a.config, a.quick), "phase6": lambda: phase6(a.config)}[a.phase]()
