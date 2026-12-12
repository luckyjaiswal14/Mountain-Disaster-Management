#!/usr/bin/env python3
"""Honest evaluation on the REAL panel (data/processed/real_panel.csv).

Design (why it differs from run_ablation.py): real inventories have tens-to-hundreds of events, so a single
60/20/20 split leaves a handful of test positives. We instead use
  * spatial block K-fold (whole 10 km blocks held out)      -> generalisation to unseen places
  * leave-one-year-out                                      -> generalisation to unseen years
and pool out-of-fold predictions; CIs come from a spatial block bootstrap over the pooled predictions.
Everything is compared with baselines: prior, single-variable rainfall thresholds, rain-only logistic regression,
and a road-only model that detects reporting bias. Calibration is fitted INSIDE each training fold.

Usage: python training/run_real.py [--data data/processed/real_panel.csv] [--lstm] [--models lr,rf,xgb]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.metrics import block_bootstrap_pr_auc, ci, ece, recall_at_flagged  # noqa: E402
from feature_engineering.real_features import PRIMARY, REAL_FEATURE_SETS  # noqa: E402
from models.tabular import build  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402
from training.splits import block_ids  # noqa: E402

LABEL = "historical_disaster_label"


def make_model(name, y, seed):
    if name == "lr":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))])
    return build(name, seed, (y == 0).sum() / max(1, y.sum()))


def platt(pipe, X, y, seed):
    """Calibrate with a sigmoid fitted on inner cross-validated predictions of the TRAINING fold only."""
    n_splits = int(min(3, y.sum(), (y == 0).sum()))
    if n_splits < 2:
        return lambda s: s
    s_in = cross_val_predict(pipe, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    cal = LogisticRegression().fit(lg(s_in), y)
    return lambda s: cal.predict_proba(lg(s))[:, 1]


def folds(df, scheme, block_km, k=5, seed=0):
    if scheme == "spatial":
        g = block_ids(df, block_km)
        rng = np.random.default_rng(seed)
        ug = np.unique(g); perm = dict(zip(ug, rng.permutation(len(ug))))  # shuffle so folds are not geographic strips
        if len(ug) < 3:
            raise SystemExit(f"Only {len(ug)} spatial blocks at block_km={block_km}; reduce evaluation.block_km or use a larger region.")
        return list(GroupKFold(min(k, len(ug))).split(df, groups=pd.Series(g).map(perm).to_numpy()))
    years = pd.to_datetime(df["date"]).dt.year.to_numpy()
    return [(np.where(years != y)[0], np.where(years == y)[0]) for y in np.unique(years)
            if df[LABEL].to_numpy()[years == y].sum() > 0]


def oof_predict(df, cols, model, fl, seed):
    p = np.full(len(df), np.nan)
    X, y = df[cols], df[LABEL].to_numpy()
    for tr, te in fl:
        if y[tr].sum() < 3 or y[te].sum() == 0:
            continue
        m = make_model(model, y[tr], seed)
        cal = platt(m, X.iloc[tr], y[tr], seed)
        m.fit(X.iloc[tr], y[tr])
        p[te] = cal(m.predict_proba(X.iloc[te])[:, 1])
    return p


def oof_lstm(df, fl, seed, epochs=25):
    """Optional LSTM on the 60-day CHIRPS sequence (log1p, chronological) + static terrain; same folds."""
    from models import deep
    lag = [f"rain_lag_{k:02d}" for k in range(60)][::-1]  # oldest -> newest
    seq = np.log1p(np.nan_to_num(df[lag].to_numpy(float)))[:, :, None]
    stat = df[["slope", "twi", "elevation"]].to_numpy(float)
    stat = np.repeat(((stat - np.nanmean(stat, 0)) / (np.nanstd(stat, 0) + 1e-6))[:, None, :], 60, axis=1)
    X = np.nan_to_num(np.concatenate([seq, stat], 2)).astype("float32")
    y = df[LABEL].to_numpy(); p = np.full(len(df), np.nan)
    for tr, te in fl:
        if y[tr].sum() < 3 or y[te].sum() == 0:
            continue
        rng = np.random.default_rng(seed); idx = rng.permutation(tr); nv = max(1, len(idx) // 5)
        va, trn = idx[:nv], idx[nv:]
        m, s = deep.fit_seq_scaler(X[trn])
        m_ = deep.build_lstm(60, X.shape[2], seed)
        deep.fit(m_, (X[trn] - m) / s, y[trn], (X[va] - m) / s, y[va], epochs=epochs, seed=seed)
        p[te] = m_.predict((X[te] - m) / s, verbose=0)[:, 0]
    return p


def score(y, p, blocks):
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    return {"n_scored": int(ok.sum()), "n_pos": int(y.sum()), "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            "ece_on_sampled_prevalence": ece(y, np.clip(p, 0, 1)),
            "recall_top10pct": recall_at_flagged(y, p, 0.10), "recall_top20pct": recall_at_flagged(y, p, 0.20),
            "base_rate": float(y.mean())}


def failure_analysis(df, p, frac=0.2):
    ok = ~np.isnan(p); d = df[ok].copy(); d["p"] = p[ok]
    thr = np.quantile(d["p"], 1 - frac)
    d["flag"] = d["p"] >= thr
    pos = d[d[LABEL] == 1].copy()
    pos["year"] = pd.to_datetime(pos["date"]).dt.year; pos["month"] = pd.to_datetime(pos["date"]).dt.month
    out = {"flag_fraction": frac, "recall_by_year": pos.groupby("year")["flag"].mean().round(3).to_dict(),
           "recall_by_month": pos.groupby("month")["flag"].mean().round(3).to_dict(),
           "n_missed": int((~pos["flag"]).sum())}
    if "rain_3d" in pos:
        low = pos["rain_3d"] < d["rain_3d"].median()
        out["share_of_events_with_below_median_3d_rain"] = float(low.mean())
        out["recall_when_rain_below_median"] = float(pos[low]["flag"].mean()) if low.any() else None
    if "elevation" in d:
        d["elev_band"] = pd.qcut(d["elevation"], 3, labels=["low", "mid", "high"], duplicates="drop")
        out["false_positive_rate_by_elevation"] = d[d[LABEL] == 0].groupby("elev_band", observed=True)["flag"].mean().round(3).to_dict()
    out["worst_missed_events"] = pos[~pos["flag"]].nsmallest(10, "p")[["date", "cell_id", "p"] + [c for c in ("rain_3d", "slope") if c in pos]].round(3).astype(str).to_dict("records")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/real_panel.csv")
    ap.add_argument("--config", default="configs/real_data.yaml")
    ap.add_argument("--models", default="lr,rf,xgb")
    ap.add_argument("--schemes", default="spatial,temporal")
    ap.add_argument("--lstm", action="store_true")
    ap.add_argument("--out", default="outputs/reports")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = yaml.safe_load(open(ROOT / a.config))["evaluation"]
    try:
        df = pd.read_csv(a.data)
    except FileNotFoundError:
        sys.exit(f"{a.data} not found. Build it with scripts/build_real_panel.py (see docs/REAL_DATA.md). "
                 "This script refuses to run on synthetic data.")
    if not (df["data_source"] == "real").all():
        sys.exit("Panel contains non-real rows; refusing to produce results.")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y = df[LABEL].to_numpy(); n_pos = int(y.sum())
    blocks = block_ids(df, cfg["block_km"])
    per_year = df[df[LABEL] == 1].groupby(pd.to_datetime(df["date"]).dt.year).size().to_dict()
    exploratory = n_pos < 5 * cfg["min_test_positives"]
    res = {"n_rows": len(df), "n_pos": n_pos, "positives_per_year": {int(k): int(v) for k, v in per_year.items()},
           "exploratory": exploratory, "schemes": {}}
    for scheme in a.schemes.split(","):
        fl = folds(df, scheme, cfg["block_km"])
        r, preds = {}, {}
        # baselines that need no fitting
        for b in ("rainfall", "rain_3d", "rain_7d", "rain_15d", "api_k09"):
            if b in df and df[b].notna().any():
                preds[f"baseline_threshold|{b}"] = df[b].fillna(df[b].min()).to_numpy(float)
        for fs, cols in REAL_FEATURE_SETS.items():
            cols = [c for c in cols if c in df and df[c].notna().mean() > 0.5]
            if not cols:
                r[fs] = {"skipped": "no usable columns"}; continue
            for m in a.models.split(","):
                preds[f"{fs}|{m}"] = oof_predict(df, cols, m, fl, 0)
        if a.lstm:
            preds["lstm|rain60+terrain"] = oof_lstm(df, fl, 0)
        scored = {k: v for k, v in preds.items() if (~np.isnan(v)).sum() > 0}
        # common rows so paired comparisons are fair
        common = np.all([~np.isnan(v) for v in scored.values()], axis=0) if scored else np.array([], bool)
        yc, bc = y[common], blocks[common]
        for k, v in scored.items():
            r[k] = score(yc, v[common], bc)
        boots = block_bootstrap_pr_auc(yc, {k: v[common] for k, v in scored.items()}, bc, cfg["n_boot"], 0)
        for k in scored:
            r[k]["pr_auc_ci95"] = ci(boots[k]) if len(boots[k]) else None
        n = min(len(v) for v in boots.values()) if boots else 0
        paired = {}
        ref = "baseline_threshold|rain_3d"
        for k in scored:
            if k != ref and ref in boots and n:
                paired[f"{k} minus {ref}"] = ci(boots[k][:n] - boots[ref][:n])
        res["schemes"][scheme] = {"n_folds": len(fl), "rows_scored": int(common.sum()), "results": r,
                                  "paired_pr_auc_diff_vs_rain3d_ci95": paired}
        best = f"{PRIMARY}|rf"
        if best in scored:
            res["schemes"][scheme]["failure_analysis_primary_rf"] = failure_analysis(df, scored[best], 0.2)
    (out / "real_results.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "real_results.md").write_text(to_md(res, cfg))
    print((out / "real_results.md").read_text())


def to_md(res, cfg):
    L = ["# Real-data results", "",
         f"rows={res['n_rows']}, positives={res['n_pos']}, positives per year={res['positives_per_year']}", ""]
    if res["exploratory"]:
        L += [f"> **EXPLORATORY.** Fewer than {5 * cfg['min_test_positives']} positives in total: intervals are wide, model rankings are not "
              "reliable, and no accuracy claim should be made from these numbers.", ""]
    for s, b in res["schemes"].items():
        L += [f"## Scheme: {s} ({b['n_folds']} folds, {b['rows_scored']} rows scored)", "",
              "| model | PR-AUC [95% block-bootstrap CI] | ROC-AUC | Brier | ECE* | recall@top10% | recall@top20% |", "|---|---|---|---|---|---|---|"]
        for k, v in b["results"].items():
            if "pr_auc" not in v:
                continue
            c = v.get("pr_auc_ci95"); cs = f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "n/a"
            br, ec = ("n/a", "n/a") if k.startswith("baseline") else (f"{v['brier']:.3f}", f"{v['ece_on_sampled_prevalence']:.3f}")
            L.append(f"| {k} | {v['pr_auc']:.3f} {cs} | {v['roc_auc']:.3f} | {br} | {ec} | {v['recall_top10pct']:.2f} | {v['recall_top20pct']:.2f} |")
        first = next((v for v in b["results"].values() if "base_rate" in v), None)
        if first:
            L.append(f"\nPrior (no-skill) PR-AUC = base rate = {first['base_rate']:.3f}. *ECE is on the SAMPLED class balance, not real-world prevalence.")
        L += ["", "Paired PR-AUC difference vs the 3-day rainfall threshold (interval containing 0 = gain not demonstrated):", ""]
        L += [f"- {k}: [{v[0]:.3f}, {v[1]:.3f}]" for k, v in b["paired_pr_auc_diff_vs_rain3d_ci95"].items()]
        if "failure_analysis_primary_rf" in b:
            L += ["", "Failure analysis (primary RF, top-20% alert budget):", "```", json.dumps(b["failure_analysis_primary_rf"], indent=2, default=str), "```"]
    return "\n".join(L)


if __name__ == "__main__":
    main()
