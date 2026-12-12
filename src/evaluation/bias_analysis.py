"""Reporting-bias and label-uncertainty analyses.

Question: does a model learn landslide-prone environments, or where slides are reported (near roads and people)?
Evidence offered here (none of it proves either): road-distance contrasts, road-only vs environmental performance (run_models),
reweighted vs unweighted (run_models), subsets by documented location accuracy, and displacement of label locations by 1/5/10 km.
Reporting frequency is never read as true occurrence frequency.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.evaluation import metrics as M
from src.evaluation import spatial_validation as V
from src.features import anthropogenic_features as AF

R_KM = 6371.0088


def road_diagnostics(df: pd.DataFrame, col="road_dist_km") -> pd.DataFrame:
    """Positives vs negatives (all, Type A, Type B): medians, share within 0.5/1/2 km of a road, Mann-Whitney p (positives closer)."""
    rows = []
    pos = df[df.label == 1][col].dropna()
    for name, neg in (("all negatives", df[df.label == 0]), ("Type A negatives (same place)", df[df.neg_type == "A"]), ("Type B negatives (other places)", df[df.neg_type == "B"])):
        n = neg[col].dropna()
        if len(pos) < 5 or len(n) < 5:
            continue
        p = mannwhitneyu(pos, n, alternative="less").pvalue
        rows.append({"comparison": f"positives vs {name}", "n_pos": len(pos), "n_neg": len(n), "median_pos_km": pos.median(), "median_neg_km": n.median(),
                     "pos_within_0.5km": (pos <= 0.5).mean(), "neg_within_0.5km": (n <= 0.5).mean(), "pos_within_1km": (pos <= 1).mean(),
                     "neg_within_1km": (n <= 1).mean(), "p_positives_closer": p})
    return pd.DataFrame(rows)


def attach_accuracy(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Documented location accuracy for positives, inherited by their Type A negatives; Type B stays NaN (no label location)."""
    acc = dict(zip(events.point_id.astype(str), events.location_accuracy_km))
    out = panel.copy()
    out["location_accuracy_km"] = out.point_id.map(acc)
    a = out.parent_point_id.map(acc)
    out.loc[out.neg_type == "A", "location_accuracy_km"] = a[out.neg_type == "A"]
    return out


def accuracy_subsets(df: pd.DataFrame, thresholds=(1, 5, 10)):
    """Row masks that keep (a) positives with documented accuracy <= X km and their Type A negatives, plus all Type B negatives."""
    keepB = df.neg_type == "B"
    out = {}
    for x in thresholds:
        out[f"documented accuracy <= {x} km"] = keepB | (df.location_accuracy_km <= x)
    out["all (accuracy mostly undocumented)"] = pd.Series(True, index=df.index)
    return out


def displace(lat, lon, km, rng):
    b = rng.uniform(0, 2 * np.pi, len(lat))
    dlat = km * np.cos(b) / 111.0
    dlon = km * np.sin(b) / (111.0 * np.cos(np.radians(lat)))
    return np.asarray(lat) + dlat, np.asarray(lon) + dlon


def jitter_points(panel: pd.DataFrame, km: float, seed=42) -> pd.DataFrame:
    """Displace each POSITIVE by exactly `km` in a random direction; its Type A negatives get the same displacement (they share its location).
    Type B negatives are untouched. Returns only the displaced rows (point_id, latitude, longitude, date, orig_*)."""
    rng = np.random.default_rng(seed)
    pos = panel[panel.label == 1]
    la, lo = displace(pos.latitude.to_numpy(), pos.longitude.to_numpy(), km, rng)
    disp = pd.DataFrame({"parent": pos.point_id.to_numpy(), "nlat": la, "nlon": lo})
    a = panel[panel.neg_type == "A"].merge(disp, left_on="parent_point_id", right_on="parent")
    p = pos.merge(disp, left_on="point_id", right_on="parent")
    out = pd.concat([p, a])
    return pd.DataFrame({"point_id": out.point_id.to_numpy(), "latitude": out.nlat.to_numpy(), "longitude": out.nlon.to_numpy(),
                         "date": out.date.to_numpy(), "orig_latitude": out.latitude.to_numpy(), "orig_longitude": out.longitude.to_numpy()})


def apply_jitter(panel: pd.DataFrame, jit: pd.DataFrame, jit_static: pd.DataFrame | None, roads=None, places=None) -> pd.DataFrame:
    """Panel whose displaced rows carry the static features (and OSM features) of the displaced location. Rainfall/optical stay original:
    they are pixel-scale products, so a few km of displacement is mostly absorbed (documented limitation)."""
    out = panel.copy().set_index("point_id")
    if jit_static is not None:
        s = jit_static.drop_duplicates("point_id").set_index("point_id")
        cols = [c for c in s.columns if c in out.columns]
        out.loc[s.index.intersection(out.index), cols] = s.loc[s.index.intersection(out.index), cols]
    if roads is not None and places is not None:
        a = AF.anthropogenic_features(jit.assign(point_id=jit.point_id.astype(str)), roads, places).set_index("point_id")
        cols = [c for c in a.columns if c in out.columns]
        out.loc[a.index.intersection(out.index), cols] = a.loc[a.index.intersection(out.index), cols]
    return out.reset_index()


def cv_pr_auc(model, df, n_splits=5, seed=42, n_boot=200, rate=0.2):
    """One model under spatial-block CV -> pooled OOF PR-AUC with a block-bootstrap CI. Returns dict (exploratory flag included)."""
    y = df.label.to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, te in V.spatial_block_cv(df, n_splits, seed):
        if len(np.unique(y[tr])) < 2:
            continue
        oof[te] = copy.deepcopy(model).fit(df.iloc[tr], y[tr]).predict_proba(df.iloc[te])
    ok = np.isfinite(oof)
    bt = M.block_bootstrap(y[ok], {"m": oof[ok]}, df.block_id.to_numpy()[ok], "pr_auc", None, n_boot, seed, rate).iloc[0]
    return {"n": int(ok.sum()), "n_pos": int(y[ok].sum()), "pr_auc": bt.point, "ci_low": bt.ci_low, "ci_high": bt.ci_high}
