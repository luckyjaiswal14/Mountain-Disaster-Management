"""Metrics, block-bootstrap confidence intervals and paired comparisons. Single-class folds give NaN, never 0."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _two_class(y):
    y = np.asarray(y)
    return len(np.unique(y)) == 2


def pr_auc(y, s):
    ok = np.isfinite(s)
    return average_precision_score(np.asarray(y)[ok], np.asarray(s)[ok]) if _two_class(np.asarray(y)[ok]) else np.nan


def roc_auc(y, s):
    ok = np.isfinite(s)
    return roc_auc_score(np.asarray(y)[ok], np.asarray(s)[ok]) if _two_class(np.asarray(y)[ok]) else np.nan


def brier(y, p):
    ok = np.isfinite(p)
    return brier_score_loss(np.asarray(y)[ok], np.asarray(p)[ok]) if ok.any() else np.nan


def precision_recall_f1(y, alert):
    y, a = np.asarray(y).astype(bool), np.asarray(alert).astype(bool)
    tp = (y & a).sum()
    p = tp / a.sum() if a.sum() else np.nan
    r = tp / y.sum() if y.sum() else np.nan
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else np.nan
    return p, r, f


def recall_at_alert_rate(y, s, rate=0.2):
    """Share of positives caught when the top `rate` fraction of rows (highest score) raises an alert. Ties broken by rank."""
    s, y = np.asarray(s, float), np.asarray(y).astype(bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if not y.any():
        return np.nan
    k = max(1, int(round(rate * len(s))))
    top = np.argsort(-s, kind="stable")[:k]
    return y[top].sum() / y.sum()


def calibration_table(y, p, n_bins=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, float)}).dropna()
    if d.empty:
        return pd.DataFrame()
    d["bin"] = pd.qcut(d.p.rank(method="first"), min(n_bins, len(d)), labels=False)
    return d.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index()


METRICS = {"pr_auc": lambda y, s, p, a, rate: pr_auc(y, s), "roc_auc": lambda y, s, p, a, rate: roc_auc(y, s),
           "recall_at_alert_rate": lambda y, s, p, a, rate: recall_at_alert_rate(y, s, rate)}


def summarize(y, score, proba=None, alert=None, rate=0.2):
    row = {"n": len(y), "n_pos": int(np.sum(y)), "pr_auc": pr_auc(y, score), "roc_auc": roc_auc(y, score),
           "brier": brier(y, proba) if proba is not None else np.nan, f"recall_at_{int(rate * 100)}pct_alerts": recall_at_alert_rate(y, score, rate)}
    if alert is not None:
        row["precision"], row["recall"], row["f1"] = precision_recall_f1(y, alert)
    return row


def block_bootstrap(y, scores: dict, groups, metric="pr_auc", reference=None, n_boot=500, seed=42, rate=0.2):
    """Resample spatial blocks with replacement. Returns per-model percentile CIs and paired difference CIs vs `reference`.
    A paired CI that contains 0 means: no demonstrated improvement."""
    y, groups = np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    fn = METRICS[metric]
    draws = {m: [] for m in scores}
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        for m, s in scores.items():
            draws[m].append(fn(y[ii], np.asarray(s)[ii], None, None, rate))
    out = []
    for m, d in draws.items():
        d = np.array(d, float)
        out.append({"model": m, "metric": metric, "point": fn(y, np.asarray(scores[m]), None, None, rate),
                    "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5), "vs": "", "no_demonstrated_improvement": np.nan})
        if reference and m != reference:
            diff = d - np.array(draws[reference], float)
            lo, hi = np.nanpercentile(diff, 2.5), np.nanpercentile(diff, 97.5)
            out.append({"model": m, "metric": metric, "point": out[-1]["point"] - fn(y, np.asarray(scores[reference]), None, None, rate),
                        "ci_low": lo, "ci_high": hi, "vs": f"paired difference vs {reference}", "no_demonstrated_improvement": bool(lo <= 0 <= hi)})
    return pd.DataFrame(out)
