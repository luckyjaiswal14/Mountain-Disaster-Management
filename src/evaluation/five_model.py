"""Five-model comparison on the grouped 70/30 hold-out (Phase 5c). EXPLORATORY.

Models (headline five): Random Forest, XGBoost, MLP, LightGBM, Extra Trees. Two extra reference models (RBF-SVM, logistic regression) are
fitted with the same protocol and reported separately.

Protocol (one protocol for every model, nothing touches the test rows until scoring):
  1. The 70/30 split is the SAME grouped split as `holdout.py` (read from reports/tables/holdout_split_assignment.csv; recomputed with
     `holdout.grouped_split` if that file is missing).
  2. Every model is tuned on TRAIN only with grouped inner folds (blocks never straddle inner train/validation), then refitted on all TRAIN.
  3. A grouped 5-fold out-of-fold (OOF) prediction on TRAIN gives the data on which operating thresholds are chosen
     (max accuracy, max F1, max balanced accuracy). Probability 0.5 is reported as well. The test set is never used to choose a threshold.
  4. Test metrics get 95 % block-bootstrap intervals (whole 10 km blocks resampled).
Accuracy must be read against the majority-class baseline (share of negatives in the test set): the test set is imbalanced (~1:5).
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve)

from src.evaluation import holdout as H
from src.evaluation import run_models as RM

log = logging.getLogger("five_model")

HEADLINE = ["RF", "XGBoost", "MLP", "LightGBM", "ExtraTrees"]
EXTRA = ["SVM-RBF", "LogReg"]
THRESH_KINDS = ("t05", "acc", "f1", "bacc")
THRESH_LABEL = {"t05": "p>=0.5", "acc": "max accuracy (train OOF)", "f1": "max F1 (train OOF)", "bacc": "max balanced acc. (train OOF)"}
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


# ------------------------------------------------------------------ model wrappers
class _Wrap:
    def __init__(self, est):
        self.est = est

    def fit(self, X, y, sample_weight=None):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)


class SKModel:
    """Generic scikit-learn style model with grouped inner-fold grid search on TRAIN only."""

    def __init__(self, name, make, grid, features, seed, n_inner=3):
        self.name, self.make, self.grid, self.f, self.seed, self.n_inner = name, make, grid, list(features), seed, n_inner
        self.best_params_ = None

    def fit(self, d, y):
        from src.models.tuning import grid_search
        X = d[self.f].astype(float)
        self.best_params_, _ = grid_search(lambda **k: _Wrap(self.make(**k)), self.grid, X, np.asarray(y),
                                           d.block_id.to_numpy(), self.n_inner, self.seed)
        self.e = self.make(**self.best_params_).fit(X, y)
        return self

    def predict_proba(self, d):
        return self.e.predict_proba(d[self.f].astype(float))[:, 1]


def make_models(features, cfg):
    """Return {name: zero-arg factory}. LightGBM is imported lazily so the rest of the package works without it."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from src.models.gradient_boosting import GBModel
    from src.models.mlp import MLPModel
    from src.models.random_forest import RFModel

    ml, seed = cfg["ml"], cfg["seed"]
    inner = ml.get("inner_splits", 3)
    fm = cfg.get("five_model", {})
    lgb_cfg, et_cfg = fm.get("lightgbm", {}), fm.get("extra_trees", {})

    def lgbm(**k):
        from lightgbm import LGBMClassifier
        return Pipeline([("i", SimpleImputer(strategy="median")),
                         ("c", LGBMClassifier(n_estimators=lgb_cfg.get("n_estimators", 300), learning_rate=lgb_cfg.get("learning_rate", 0.03),
                                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=lgb_cfg.get("reg_lambda", 5.0),
                                              class_weight="balanced", random_state=seed, verbose=-1, n_jobs=1, **k))])

    def pipe(clf):
        return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()), ("c", clf)])

    return {
        "RF": lambda: RFModel("RF", features, ml["rf"]["n_estimators"], ml["rf"]["grid"], True, inner, seed),
        "XGBoost": lambda: GBModel("GB", features, ml["gb"]["n_estimators"], ml["gb"]["learning_rate"], ml["gb"]["reg_lambda"],
                                   ml["gb"]["grid"], True, inner, seed),
        "MLP": lambda: MLPModel("MLP", features, ml["mlp"]["hidden"], ml["mlp"]["dropout"], ml["mlp"]["lr"], ml["mlp"]["max_epochs"],
                                ml["mlp"]["batch_size"], ml["mlp"]["patience"], ml["mlp"]["val_block_share"],
                                ml.get("mlp_min_train_positives", 150), seed),
        "LightGBM": lambda: SKModel("LightGBM", lgbm, lgb_cfg.get("grid", {"num_leaves": [7, 15], "min_child_samples": [10, 30]}), features, seed, inner),
        "ExtraTrees": lambda: SKModel("ET", lambda **k: Pipeline([("i", SimpleImputer(strategy="median")),
                                      ("c", ExtraTreesClassifier(n_estimators=et_cfg.get("n_estimators", 300), class_weight="balanced_subsample",
                                                                 random_state=seed, n_jobs=-1, **k))]),
                                      et_cfg.get("grid", {"max_depth": [6, None], "min_samples_leaf": [1, 5]}), features, seed, inner),
        "SVM-RBF": lambda: SKModel("SVM", lambda **k: pipe(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, **k)),
                                   {"C": [0.3, 1, 3], "gamma": ["scale", 0.01]}, features, seed, inner),
        "LogReg": lambda: SKModel("LR", lambda **k: pipe(LogisticRegression(class_weight="balanced", max_iter=3000, **k)),
                                  {"C": [0.1, 1, 10]}, features, seed, inner),
    }


# ------------------------------------------------------------------ metrics
def pick_threshold(o, y, kind):
    """Operating threshold on TRAIN out-of-fold scores. First maximum wins (lowest threshold)."""
    best_v, best_t = None, 0.5
    for t in GRID:
        a = o >= t
        if kind == "acc":
            v = (a == y).mean()
        elif kind == "f1":
            tp = (a & (y == 1)).sum()
            v = 2 * tp / (a.sum() + y.sum()) if a.sum() else 0.0
        else:   # balanced accuracy
            v = 0.5 * ((a & (y == 1)).sum() / y.sum() + ((~a) & (y == 0)).sum() / (y == 0).sum())
        if best_v is None or v > best_v + 1e-12:
            best_v, best_t = v, float(t)
    return best_t


def metrics_at(y, p, t):
    a = p >= t
    tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
    fn, tn = int(((~a) & (y == 1)).sum()), int(((~a) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "prec": prec, "rec": rec, "f1": f1, "acc": (tp + tn) / len(y), "bacc": 0.5 * (rec + spec),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _boot_draws(blocks, n_boot, seed):
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    return [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(n_boot)]


def _safe(y, p, t):
    try:
        return metrics_at(y, p, t)
    except ValueError:      # a resample with a single class: skip
        return None


# ------------------------------------------------------------------ main
def run(df, cfg, outdir, models=None, split_file=None, quick=False):
    """Fit every model on TRAIN, score TEST. Writes test_preds.csv, train_oof.csv, metrics.json, curves.json under `outdir`."""
    warnings.filterwarnings("ignore")
    seed = cfg["seed"]
    fm = cfg.get("five_model", {})
    n_boot = 40 if quick else fm.get("n_boot", 500)
    df = df.reset_index(drop=True)
    prim, dropped = RM.resolve(cfg["ml"]["features_primary"], df, cfg["baselines"]["rain_product"])
    if len(prim) < 3:
        raise SystemExit(f"only {len(prim)} primary features found ({dropped} missing). Run phase3 first.")
    if split_file is not None and Path(split_file).exists():
        sp = pd.read_csv(split_file)
        df = df.merge(sp[["point_id", "set"]], on="point_id", how="left")
        if df["set"].isna().any():
            raise SystemExit("hold-out split file does not cover every panel row: re-run `python main.py holdout`.")
        tr_i, te_i = np.where(df.set == "train")[0], np.where(df.set == "test")[0]
    else:
        tr_i, te_i, _ = H.grouped_split(df, fm.get("test_size", 0.3), seed)
    H.check_disjoint(df, tr_i, te_i)
    tr, te = df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
    ytr, yte = tr.label.to_numpy(), te.label.to_numpy()
    makers = make_models(prim, cfg)
    names = models or (HEADLINE + EXTRA)
    from src.models.tuning import inner_group_folds
    folds = inner_group_folds(tr.block_id.to_numpy(), ytr, fm.get("oof_folds", 5), seed)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    test_out = te[["point_id", "label", "block_id"]].copy()
    oof_out = tr[["point_id", "label", "block_id"]].copy()
    params = {}
    for name in names:
        log.info("fitting %s", name)
        mk = makers[name]
        oof = np.full(len(tr), np.nan)
        for a, b in folds:
            oof[b] = mk().fit(tr.iloc[a].reset_index(drop=True), ytr[a]).predict_proba(tr.iloc[b].reset_index(drop=True))
        m = mk().fit(tr, ytr)
        test_out["P_" + name] = m.predict_proba(te)
        oof_out["O_" + name] = oof
        bp = getattr(m, "best_params_", None) or getattr(m, "best", None)
        params[name] = {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in bp.items()} if isinstance(bp, dict) else {}
    test_out.to_csv(outdir / "test_preds.csv", index=False)
    oof_out.to_csv(outdir / "train_oof.csv", index=False)
    summarize(test_out, oof_out, names, outdir, n_boot, seed, prim, params)
    pi = permutation_importance(tr, te, prim, seed)
    cp = outdir / "curves.json"
    curves = json.loads(cp.read_text())
    curves.update(pi)
    cp.write_text(json.dumps(curves))
    return outdir


GROUPS = {"Rainfall": ("rain_", "antecedent", "api_"), "Terrain": ("elevation", "slope", "aspect", "curvature", "twi", "stream_dist", "relief"),
          "Vegetation/soil moisture": ("ndvi", "sm_"), "Land cover": ("wc_",)}


def permutation_importance(tr, te, features, seed, repeats=20):
    """Descriptive importance of a Random Forest fitted on TRAIN: mean drop in TEST PR-AUC when one feature (or a group) is shuffled.
    Association with the sampled labels only, not causal. Returns {'perm_feat', 'perm_group', 'rf_base'} for the dashboard."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median").fit(tr[features])
    Xtr, Xte = imp.transform(tr[features]), imp.transform(te[features])
    rf = RandomForestClassifier(300, max_features="sqrt", min_samples_leaf=1, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    rf.fit(Xtr, tr.label)
    y = te.label.to_numpy()
    base = average_precision_score(y, rf.predict_proba(Xte)[:, 1])
    rng = np.random.default_rng(0)

    def drop(cols):
        d = []
        for _ in range(repeats):
            X = Xte.copy()
            for c in cols:
                j = features.index(c)
                X[:, j] = rng.permutation(X[:, j])
            d.append(base - average_precision_score(y, rf.predict_proba(X)[:, 1]))
        return float(np.mean(d))
    groups = {}
    for g, keys in GROUPS.items():
        cols = [c for c in features if any(k in c for k in keys)]
        if cols:
            groups[f"{g} ({len(cols)} vars)"] = cols
    return {"perm_feat": {c: drop([c]) for c in features}, "perm_group": {g: drop(c) for g, c in groups.items()}, "rf_base": float(base)}


def summarize(te, tr, names, outdir, n_boot, seed, features=None, params=None):
    """Thresholds from TRAIN OOF, metrics + block-bootstrap CIs on TEST. Writes metrics.json and curves.json. Pure function of the CSVs."""
    y, ytr = te.label.to_numpy(), tr.label.to_numpy()
    draws = _boot_draws(te.block_id.to_numpy(), n_boot, seed)
    out = {"_meta": {"n_test": int(len(y)), "n_test_pos": int(y.sum()), "majority_baseline_acc": float(1 - y.mean()),
                     "n_train": int(len(ytr)), "n_train_pos": int(ytr.sum()), "n_boot": n_boot, "seed": seed,
                     "features": list(features or []), "best_params": params or {}}}
    for m in names:
        p, o = te["P_" + m].to_numpy(), tr["O_" + m].to_numpy()
        ok = np.isfinite(o)
        r = {"train_oof_pr_auc": float(average_precision_score(ytr[ok], o[ok]))}
        for kind in THRESH_KINDS:
            t = 0.5 if kind == "t05" else pick_threshold(o[ok], ytr[ok], kind)
            r[kind] = metrics_at(y, p, t)
            r[kind]["thr"] = float(t)
            D = [d for d in (_safe(y[i], p[i], t) for i in draws) if d]
            r[kind]["ci"] = {k: [float(np.nanpercentile([d[k] for d in D], 2.5)), float(np.nanpercentile([d[k] for d in D], 97.5))]
                             for k in ("pr_auc", "roc_auc", "brier", "prec", "rec", "f1", "acc", "bacc")}
        out[m] = r
    (Path(outdir) / "metrics.json").write_text(json.dumps(out, indent=1))
    curves = {}
    for m in names:
        p = te["P_" + m].to_numpy()
        pr, rc, _ = precision_recall_curve(y, p)
        curves[m + "_pr"] = _thin(rc[::-1], pr[::-1])
        f, t, _ = roc_curve(y, p)
        curves[m + "_roc"] = _thin(f, t)
    (Path(outdir) / "curves.json").write_text(json.dumps(curves))
    flat_tables(out, names, Path(outdir))
    return out


def _thin(x, yv, n=45):
    i = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return [(round(float(x[j]), 3), round(float(yv[j]), 3)) for j in i]


def flat_tables(res, names, outdir):
    """CSV tables: metrics with CIs per model and operating point, and confusion matrices."""
    rows, conf = [], []
    for m in names:
        for kind in THRESH_KINDS:
            r = res[m][kind]
            row = {"model": m, "operating_point": THRESH_LABEL[kind], "threshold": r["thr"], "train_oof_pr_auc": res[m]["train_oof_pr_auc"]}
            for k in ("pr_auc", "roc_auc", "brier", "prec", "rec", "f1", "acc", "bacc"):
                row[k] = r[k]
                row[k + "_lo"], row[k + "_hi"] = r["ci"][k]
            rows.append(row)
            conf.append({"model": m, "operating_point": THRESH_LABEL[kind], "threshold": r["thr"],
                         "TN": r["tn"], "FP": r["fp"], "FN": r["fn"], "TP": r["tp"]})
    pd.DataFrame(rows).to_csv(outdir / "five_model_metrics.csv", index=False)
    pd.DataFrame(conf).to_csv(outdir / "five_model_confusion.csv", index=False)


def render(res, names=None):
    """Markdown report. Numbers are copied from `res` (metrics.json); nothing is hard-coded."""
    meta = res["_meta"]
    names = names or [k for k in res if not k.startswith("_")]
    L = ["# Five-model comparison, grouped 70/30 hold-out (EXPLORATORY)\n",
         f"Test set: {meta['n_test']} rows, {meta['n_test_pos']} positives. **Majority-class baseline accuracy: {meta['majority_baseline_acc']:.3f}** "
         "(predict 'no landslide' everywhere). Accuracy alone is therefore a weak measure here; read PR-AUC, recall and balanced accuracy.",
         f"Thresholds are chosen on the TRAIN out-of-fold predictions only. Intervals: 95 % block bootstrap ({meta['n_boot']} resamples, whole 10 km blocks).\n",
         "## Threshold-free metrics (test)\n", "| Model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Brier |", "|---|---|---|---|"]
    for m in names:
        r = res[m]["t05"]
        ci = r["ci"]
        L.append(f"| {m} | {r['pr_auc']:.3f} [{ci['pr_auc'][0]:.3f}, {ci['pr_auc'][1]:.3f}] | {r['roc_auc']:.3f} [{ci['roc_auc'][0]:.3f}, {ci['roc_auc'][1]:.3f}] | {r['brier']:.3f} |")
    for kind in THRESH_KINDS:
        L += [f"\n## Operating point: {THRESH_LABEL[kind]}\n", "| Model | thr | Accuracy [95 % CI] | Balanced acc. | Precision | Recall | F1 | TN | FP | FN | TP |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in names:
            r = res[m][kind]
            ci = r["ci"]["acc"]
            L.append(f"| {m} | {r['thr']:.2f} | {r['acc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {r['bacc']:.3f} | {r['prec']:.3f} | {r['rec']:.3f} | {r['f1']:.3f} | "
                     f"{r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} |")
    best = max(names, key=lambda m: res[m]["acc"]["acc"])
    L += ["\n## Reading the numbers\n",
          f"- Best accuracy at the train-OOF accuracy-maximising threshold: **{best} {res[best]['acc']['acc']:.3f}** against the {meta['majority_baseline_acc']:.3f} majority baseline. "
          "That is a modest gain over a trivial classifier, with a wide interval; it is not a 'high-accuracy' result.",
          "- Accuracy-maximising thresholds trade recall for accuracy (most positives are missed). The F1 / balanced-accuracy rows show the other end of that trade-off.",
          "- Differences between the top models are within the bootstrap intervals: do not claim a winner.",
          "- One split, one season-matched sample (about 1:5), one region. Probabilities are not real-world risk. EXPLORATORY."]
    return "\n".join(L) + "\n"


def figures(res, curves, figdir, names=None):
    """PR / ROC curves and confusion-matrix panels (matplotlib, optional)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = Path(figdir); figdir.mkdir(parents=True, exist_ok=True)
    names = names or [k for k in res if not k.startswith("_")]
    meta = res["_meta"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for m in names:
        xs, ys = zip(*curves[m + "_pr"]); ax[0].plot(xs, ys, label=m)
        xs, ys = zip(*curves[m + "_roc"]); ax[1].plot(xs, ys, label=m)
    ax[0].axhline(meta["n_test_pos"] / meta["n_test"], ls=":", c="grey", label="prevalence")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    ax[1].plot([0, 1], [0, 1], ls=":", c="grey")
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(figdir / "five_model_curves.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.9))
    for a, m in zip(np.atleast_1d(axs), names):
        r = res[m]["acc"]
        a.imshow([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], cmap="Blues")
        for i, row in enumerate([[r["tn"], r["fp"]], [r["fn"], r["tp"]]]):
            for j, v in enumerate(row):
                a.text(j, i, v, ha="center", va="center", fontsize=9)
        a.set(title=f"{m}\nthr {r['thr']:.2f}", xticks=[0, 1], yticks=[0, 1], xticklabels=["no", "yes"], yticklabels=["no", "yes"])
        a.set_xlabel("predicted", fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel("actual")
    fig.tight_layout(); fig.savefig(figdir / "five_model_confusion.png", dpi=150); plt.close(fig)
