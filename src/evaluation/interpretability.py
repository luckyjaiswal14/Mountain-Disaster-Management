"""Interpretability. Everything here is DESCRIPTIVE association, never causal.
 * cv_permutation_importance : drop in PR-AUC when a feature (or a whole group) is shuffled in the TEST fold of each spatial CV fold
 * tree_contributions        : mean |SHAP-style contribution| from XGBoost's native pred_contribs (no extra dependency)
 * partial_dependence        : manual PDP for any model with predict_proba (grid = 5th-95th percentile)
Correlated features share importance, so the group view (rainfall / terrain / vegetation / land cover / anthropogenic) is the safer read."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from src.evaluation.metrics import pr_auc


def group_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("rain", "api_k", "antecedent", "intensity")):
        return "rainfall"
    if n.startswith("sm_"):
        return "soil_moisture"
    if any(k in n for k in ("ndvi", "evi", "nbr", "ndmi", "bsi")):
        return "vegetation"
    if any(k in n for k in ("road", "settlement", "built")):
        return "anthropogenic"
    if n.startswith("wc_"):
        return "land_cover"
    if any(k in n for k in ("elev", "slope", "aspect", "curv", "twi", "stream", "relief", "upa")):
        return "terrain"
    return "other"


def cv_permutation_importance(model, df, splits, features, n_repeats=5, seed=42):
    """Returns (per-feature table, per-group table); importance = mean PR-AUC drop across folds (SD across folds)."""
    rng = np.random.default_rng(seed)
    y = df.label.to_numpy()
    groups = {}
    for f in features:
        groups.setdefault(group_of(f), []).append(f)
    f_rows, g_rows = [], []
    for k, (tr, te) in enumerate(splits):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        m = copy.deepcopy(model).fit(df.iloc[tr], y[tr])
        test = df.iloc[te]
        base = pr_auc(y[te], m.predict_proba(test))
        for name, cols in [(f, [f]) for f in features] + [(g, c) for g, c in groups.items()]:
            drops = []
            for _ in range(n_repeats):
                t = test.copy()
                perm = rng.permutation(len(t))
                for c in cols:
                    t[c] = t[c].to_numpy()[perm]            # rows permuted jointly within a group, so intra-group correlation is kept
                drops.append(base - pr_auc(y[te], m.predict_proba(t)))
            (f_rows if len(cols) == 1 and name in features else g_rows).append({"fold": k, "name": name, "drop": float(np.mean(drops))})
    def agg(rows):
        d = pd.DataFrame(rows)
        if d.empty:
            return d
        return d.groupby("name")["drop"].agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
    return agg(f_rows), agg(g_rows)


def tree_contributions(gb_model, df) -> pd.Series | None:
    """Mean |contribution| per feature from XGBoost pred_contribs; None when the sklearn fallback backend is in use."""
    if getattr(gb_model, "backend", "") != "xgboost":
        return None
    import xgboost as xgb
    X = df[gb_model.features].astype(float)
    c = gb_model.est.est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    return pd.Series(np.abs(c).mean(axis=0), index=gb_model.features).sort_values(ascending=False)


def partial_dependence(model, df, feature, n_grid=20):
    x = df[feature].astype(float)
    grid = np.unique(np.nanpercentile(x, np.linspace(5, 95, n_grid)))
    out = []
    for v in grid:
        t = df.copy(); t[feature] = v
        out.append(float(np.nanmean(model.predict_proba(t))))
    return pd.DataFrame({feature: grid, "mean_predicted_probability": out})
