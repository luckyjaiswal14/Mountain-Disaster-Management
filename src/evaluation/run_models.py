"""Phase 5 runner: baselines + RF + GB + MLP + soft voting + stacking under the three validation schemes (same rows for all models).
No real-data results exist until the merged panel does. Probabilities describe the sampled panel, not real-world risk."""
from __future__ import annotations

import json
import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import run_baselines as RB
from src.evaluation import spatial_validation as V
from src.models.baselines import LogisticBaseline
from src.models.ensemble import SoftVoting, Stacking
from src.models.gradient_boosting import GBModel
from src.models.mlp import MLPModel
from src.models.random_forest import RFModel
from src.models.rainfall_threshold import IDThreshold

log = logging.getLogger("models")


def resolve(cols, df, prod):
    out, dropped = [], []
    for c in cols:
        for cand in (c, f"{prod}_{c}"):
            if cand in df:
                out.append(cand); break
        else:
            dropped.append(c)
    return out, dropped


def build(cfg, df):
    ml, prod, seed = cfg["ml"], cfg["baselines"]["rain_product"], cfg["seed"]
    prim, d1 = resolve(ml["features_primary"], df, prod)
    anth, d2 = resolve(ml["features_anthro"], df, prod)
    if len(prim) < 3:
        raise SystemExit(f"only {len(prim)} primary features found in the panel ({d1} missing). Merge the exports first.")
    if d1 or d2:
        log.warning("features absent from the panel and skipped: %s", d1 + d2)
    tune_m = ml["ensemble_tune_members"]
    mk_rf = lambda f, tune: (lambda: RFModel("RF", f, ml["rf"]["n_estimators"], ml["rf"]["grid"], tune, ml["inner_splits"], seed))
    mk_gb = lambda f, tune: (lambda: GBModel("GB", f, ml["gb"]["n_estimators"], ml["gb"]["learning_rate"], ml["gb"]["reg_lambda"],
                                             ml["gb"]["grid"], tune, ml["inner_splits"], seed))
    mp = ml["mlp"]
    mk_mlp = lambda f: (lambda: MLPModel("MLP", f, mp["hidden"], mp["dropout"], mp["lr"], mp["max_epochs"], mp["batch_size"], mp["patience"],
                                         mp["val_block_share"], ml["mlp_min_train_positives"], seed))
    mk_lr = lambda f: (lambda: LogisticBaseline("LR", f))
    members = {"RF": mk_rf(prim, tune_m), "GB": mk_gb(prim, tune_m), "MLP": mk_mlp(prim)}
    ens_kw = dict(optional=("MLP", ml["mlp_min_train_positives"]), fallback=("LR", mk_lr(prim)), inner_splits=ml["inner_splits"], seed=seed)
    b = cfg["baselines"]
    models = {}
    for key, tag in (("kanungo_sharma_2014", "ID_KanungoSharma2014"), ("saha_bera_2024", "ID_SahaBera2024")):
        t = b["id_thresholds"][key]
        models[tag] = IDThreshold(tag, t["a"], t["b"], prod, b["id_durations_days"])
    models["Road_only_LR"] = LogisticBaseline("Road_only_LR", b["road_features"], log_features=b["road_features"])
    env, _ = resolve(b["environmental_features"], df, prod)
    models["Environmental_LR"] = LogisticBaseline("Environmental_LR", env)
    models["RF"] = mk_rf(prim, True)()
    models["GB"] = mk_gb(prim, True)()
    models["MLP"] = mk_mlp(prim)()
    models["SoftVoting"] = SoftVoting("SoftVoting", members, **ens_kw)
    models["Stacking"] = Stacking("Stacking", members, **ens_kw)
    if anth:
        models["RF_plus_anthro"] = mk_rf(prim + anth, True)()
        models["GB_plus_anthro"] = mk_gb(prim + anth, True)()
        if "road_bias_weight" in df:
            models["RF_plus_anthro_roadweighted"] = mk_rf(prim + anth, True)()
    return models, {"primary": prim, "anthro": anth, "dropped": d1 + d2}


def run(df, cfg, outdir: Path, schemes=None):
    b = cfg["baselines"]
    need = ["label", "block_id", "year", "in_rudraprayag"]
    miss = [c for c in need if c not in df]
    if miss:
        raise SystemExit(f"panel_features.csv lacks {miss}. Run `python main.py phase3` after the exports.")
    outdir.mkdir(parents=True, exist_ok=True)
    all_schemes = {"spatial_block_cv": lambda: V.spatial_block_cv(df, b["cv"]["n_splits"], cfg["seed"]),
                   "leave_one_year_out": lambda: V.leave_one_year_out(df), "leave_rudraprayag_out": lambda: V.leave_rudraprayag_out(df)}
    min_pos = cfg["gate"]["min_independent_test_positives"]
    tables, boots, notes = {}, [], []
    for sname in (schemes or all_schemes):
        splits = all_schemes[sname]()
        if not splits:
            notes.append(f"- {sname}: no usable folds"); continue
        models, fs = build(cfg, df)
        S, P, A, tested = RB._oof(models, df, splits, b["alert_rate"])
        ok = tested.copy()
        for m in models:
            ok &= np.isfinite(S[m])
        d, y = df[ok], df.label.to_numpy()[ok]
        rows = []
        for m in models:
            alert = A[m][ok] if np.isfinite(A[m][ok]).all() else None
            r = M.summarize(y, S[m][ok], P[m][ok] if np.isfinite(P[m][ok]).any() else None, alert, b["alert_rate"]); r["model"] = m
            rows.append(r)
        tab = pd.DataFrame(rows).set_index("model"); tab.to_csv(outdir / f"models_{sname}.csv"); tables[sname] = tab
        oof = d[["point_id", "label", "block_id"]].copy()          # out-of-fold predictions, reused by Phase 6 plots
        for m in models:
            oof[f"S_{m}"] = S[m][ok]; oof[f"P_{m}"] = P[m][ok]; oof[f"A_{m}"] = A[m][ok]
        oof.to_csv(outdir / f"oof_{sname}.csv", index=False)
        n_pos = int(y.sum())
        train_pos = min(int(df.label.to_numpy()[tr].sum()) for tr, _ in splits)
        notes.append(f"- **{sname}**: {len(d)} test rows, {n_pos} test positives -> "
                     + ("EXPLORATORY (< %d test positives)" % min_pos if n_pos < min_pos else "ok") + f"; smallest training fold has {train_pos} positives"
                     + (f" -> MLP is EXPLORATORY and left out of the ensembles in folds below {cfg['ml']['mlp_min_train_positives']}"
                        if train_pos < cfg["ml"]["mlp_min_train_positives"] else ""))
        if n_pos >= 2 and len(np.unique(y)) == 2:
            sc = {m: S[m][ok] for m in models}; g = d.block_id.to_numpy()
            bt = M.block_bootstrap(y, sc, g, "pr_auc", "ID_KanungoSharma2014", b["cv"]["n_boot"], cfg["seed"], b["alert_rate"]); bt.insert(0, "scheme", sname); boots.append(bt)
            singles = [m for m in ("RF", "GB", "MLP") if m in tab.index]
            best = tab.loc[singles, "pr_auc"].idxmax()
            sub = {m: sc[m] for m in ("SoftVoting", "Stacking", best)}
            bt2 = M.block_bootstrap(y, sub, g, "pr_auc", best, b["cv"]["n_boot"], cfg["seed"], b["alert_rate"]); bt2.insert(0, "scheme", sname + f" (ensembles vs best single = {best})"); boots.append(bt2)
    if boots:
        pd.concat(boots).to_csv(outdir / "models_bootstrap_ci.csv", index=False)
    return {"tables": tables, "notes": notes, "bootstrap": pd.concat(boots) if boots else None, "features": fs if tables else None}


def render(res, cfg):
    md = ["# Phase 5: ML, MLP and ensembles (REAL panel; EXPLORATORY unless a note says otherwise)", "",
          "Same test rows for all models within a scheme; out-of-fold predictions; paired block-bootstrap intervals. Ensembles are not assumed to help: "
          "an interval containing 0 means no demonstrated improvement. Probabilities describe the sampled panel (1:5), not real-world risk.",
          "", "\n".join(res["notes"]), ""]
    if res.get("features"):
        md += [f"Primary features ({len(res['features']['primary'])}): {', '.join(res['features']['primary'])}", "",
               f"Anthropogenic add-ons: {', '.join(res['features']['anthro']) or 'none'}; skipped (absent): {', '.join(res['features']['dropped']) or 'none'}", ""]
    for s, t in res["tables"].items():
        md += [f"## {s}", "", t.round(3).to_markdown(), ""]
    if res["bootstrap"] is not None:
        md += ["## PR-AUC block-bootstrap intervals and paired differences", "", res["bootstrap"].round(3).to_markdown(index=False), ""]
    return "\n".join(md) + "\n"


def save_models(df, cfg, outdir: Path):
    """Fit RF, GB and the baseline logistic models on ALL panel rows and save them with a manifest. These fits are for later demos
    (dashboard); they are NOT evaluation models. MLP is saved in Keras format; ensembles are re-created from config + seed, not pickled."""
    import joblib
    import sklearn
    outdir.mkdir(parents=True, exist_ok=True)
    models, fs = build(cfg, df)
    y = df.label.to_numpy()
    man = {"trained_on": "all panel rows (not an evaluation)", "n_rows": len(df), "n_positives": int(y.sum()), "seed": cfg["seed"],
           "python": platform.python_version(), "sklearn": sklearn.__version__, "features": fs, "files": {}}
    for name in ("Environmental_LR", "Road_only_LR", "RF", "GB"):
        m = models[name].fit(df, y)
        joblib.dump(m, outdir / f"{name}.joblib"); man["files"][name] = f"{name}.joblib"
    if int(y.sum()) >= cfg["ml"]["mlp_min_train_positives"]:
        m = models["MLP"].fit(df, y)
        m.model.save(outdir / "MLP.keras"); joblib.dump({"imp": m.imp, "sc": m.sc, "features": m.features}, outdir / "MLP_preprocess.joblib")
        man["files"]["MLP"] = "MLP.keras + MLP_preprocess.joblib"
    else:
        man["files"]["MLP"] = "not saved: fewer than %d positives (exploratory)" % cfg["ml"]["mlp_min_train_positives"]
    (outdir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man
