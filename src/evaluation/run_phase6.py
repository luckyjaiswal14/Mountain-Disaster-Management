"""Phase 6 runner: figures from OOF predictions, interpretability, reporting-bias and label-uncertainty analyses.
Runs only on the real merged panel (and the OOF files written by Phase 5). Nothing here fabricates data; absent inputs are reported."""
from __future__ import annotations

import copy
import glob
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import preprocess
from src.evaluation import bias_analysis as B
from src.evaluation import interpretability as I
from src.evaluation import reporting as R
from src.evaluation import run_models
from src.evaluation import spatial_validation as V
from src.models.gradient_boosting import GBModel

log = logging.getLogger("phase6")


def _pdp_plot(pdps, outdir):
    fig, axes = plt.subplots(1, len(pdps), figsize=(3.2 * len(pdps), 3), sharey=True, squeeze=False)
    for ax, (f, d) in zip(axes[0], pdps.items()):
        ax.plot(d[f], d.mean_predicted_probability); ax.set_xlabel(f, fontsize=8)
    axes[0][0].set_ylabel("mean predicted probability")
    fig.suptitle("Partial dependence (model association, not causal)", fontsize=9)
    return R._save(fig, Path(outdir) / "partial_dependence.png")


def run(df: pd.DataFrame, cfg: dict, root: Path, events: pd.DataFrame | None = None) -> dict:
    p6 = cfg["phase6"]
    tdir, fdir = root / cfg["paths"]["tables_dir"], root / "reports" / "figures"
    fdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
    notes, files = [], []
    # 1. curves / calibration / confusion from Phase-5 OOF files
    oofs = sorted(glob.glob(str(tdir / "oof_*.csv")))
    if not oofs:
        notes.append("- No `oof_*.csv` found: run `python main.py phase5` first for PR/ROC/calibration/confusion outputs.")
    for f in oofs:
        tag = Path(f).stem.replace("oof_", ""); oof = pd.read_csv(f)
        if oof.label.nunique() < 2:
            continue
        files += R.curves(oof, fdir, tag); files.append(R.calibration_plot(oof, fdir, tag))
        ct = R.confusion_tables(oof)
        if len(ct):
            ct.to_csv(tdir / f"confusion_{tag}.csv"); notes.append(f"- confusion counts at each model's native alert rule: reports/tables/confusion_{tag}.csv")
    # 2. interpretability
    models, fs = run_models.build(cfg, df)
    splits = V.spatial_block_cv(df, cfg["baselines"]["cv"]["n_splits"], cfg["seed"])
    for name in ("RF", "GB"):
        feat, grp = I.cv_permutation_importance(models[name], df, splits, models[name].features, p6["perm_repeats"], cfg["seed"])
        if len(feat):
            feat.to_csv(tdir / f"perm_importance_{name}.csv"); grp.to_csv(tdir / f"perm_importance_groups_{name}.csv")
            files.append(R.bar_with_ci(feat, fdir, f"perm_importance_{name}", f"{name}: permutation importance (PR-AUC drop)", "mean PR-AUC drop, test folds"))
            files.append(R.bar_with_ci(grp, fdir, f"perm_importance_groups_{name}", f"{name}: feature groups", "mean PR-AUC drop, test folds"))
    gb_full = copy.deepcopy(models["GB"]).fit(df, df.label.to_numpy())
    tc = I.tree_contributions(gb_full, df)
    if tc is not None:
        tc.to_csv(tdir / "gb_mean_abs_contributions.csv", header=["mean_abs_contribution"])
    else:
        notes.append("- XGBoost not installed: SHAP-style contributions skipped (permutation importance still produced).")
    rf_full = copy.deepcopy(models["RF"]).fit(df, df.label.to_numpy())
    top = list(rf_full.importances().index[:p6["pdp_top"]])
    files.append(_pdp_plot({f: I.partial_dependence(rf_full, df, f) for f in top}, fdir))
    notes.append("- Importances and partial dependence come from models fit for description; they show association with the sampled labels, not causes.")
    # 3. reporting bias
    if "road_dist_km" in df and "neg_type" in df:
        rd = B.road_diagnostics(df); rd.to_csv(tdir / "bias_road_diagnostics.csv", index=False)
        notes.append("- road-distance contrasts: reports/tables/bias_road_diagnostics.csv (positives closer to roads than Type A negatives is impossible by construction: same place)")
    else:
        notes.append("- road_dist_km missing: bias diagnostics skipped (run OSM extraction).")
    # 4. label-accuracy subsets
    mk = lambda: GBModel("GB", models["GB"].features, 150, 0.05, 5.0, tune=False, seed=cfg["seed"])
    sens = []
    if events is not None:
        d2 = B.attach_accuracy(df, events)
        for lab, mask in B.accuracy_subsets(d2).items():
            sub = d2[mask].reset_index(drop=True)
            if sub.label.sum() >= 10 and sub.block_id.nunique() >= 5:
                r = B.cv_pr_auc(mk(), sub, 5, cfg["seed"], p6["n_boot"]); r["setting"] = lab; sens.append(r)
            else:
                sens.append({"setting": lab, "n": len(sub), "n_pos": int(sub.label.sum()), "pr_auc": np.nan, "ci_low": np.nan, "ci_high": np.nan})
        notes.append("- accuracy subsets: only positives with a documented location accuracy can be filtered; undocumented ones (e.g. all shared-repo GSI rows) cannot, so these rows may be empty.")
    # 5. label displacement 1/5/10 km
    proc, ext = root / "data" / "processed", root / "data" / "external" / "gee"
    proc.mkdir(parents=True, exist_ok=True)
    osm = (root / "data/external/osm/roads.json", root / "data/external/osm/places.json")
    roads = places = None
    if all(p.exists() for p in osm):
        from src.features.anthropogenic_features import load_osm
        roads, places = load_osm(*osm)
    base = B.cv_pr_auc(mk(), df, 5, cfg["seed"], p6["n_boot"]); base["setting"] = "original labels (0 km)"; sens.append(base)
    todo = []
    for km in p6["jitter_km"]:
        jit = B.jitter_points(df, km, cfg["seed"])
        jit.to_csv(proc / f"gee_points_jitter_{km}km.csv", index=False)
        js = preprocess.static_block(ext, f"static_j{km}km")
        if js is None:
            todo.append(km); continue
        dj = B.apply_jitter(df, jit, js, roads, places)
        r = B.cv_pr_auc(mk(), dj, 5, cfg["seed"], p6["n_boot"]); r["setting"] = f"labels displaced {km} km"; sens.append(r)
    if todo:
        notes.append("- label-displacement runs still needed for " + ", ".join(f"{k} km" for k in todo) +
                     ": run `python gee/10_static_point_features.py --project P --points data/processed/gee_points_jitter_<km>km.csv --prefix static_j<km>km` and download the exports.")
    s = pd.DataFrame(sens)
    s.to_csv(tdir / "bias_label_sensitivity.csv", index=False)
    plot = s.dropna(subset=["pr_auc"])
    if len(plot):
        files.append(R.bias_sensitivity_plot(plot, fdir))
    return {"notes": notes, "files": files, "sensitivity": s, "features": fs}


def render(res) -> str:
    md = ["# Phase 6: evaluation figures, interpretability and bias analyses (EXPLORATORY)", "",
          "All figures use out-of-fold predictions on the sampled panel. Interpretability describes association, not causation. "
          "Whether the model learns environment or reporting cannot be settled by one analysis: read the road-only vs environmental vs reweighted "
          "comparisons (Phase 5), the road diagnostics and the displacement runs together.", "", "\n".join(res["notes"]), "",
          "## Label-location sensitivity (spatial-block CV, GB primary features, block-bootstrap CI)", "", res["sensitivity"].round(3).to_markdown(index=False), "",
          "## Files", ""] + [f"- {Path(f).name}" for f in res["files"]]
    return "\n".join(md) + "\n"
