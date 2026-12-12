"""Small grid search with GROUP-aware inner folds (blocks never straddle inner train/validation). Score = PR-AUC."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import pr_auc


def inner_group_folds(groups, y, n_splits, seed=42):
    """GroupKFold on shuffled block order; folds whose validation part has a single class are dropped."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    n = min(n_splits, len(uniq))
    if n < 2:
        return []
    perm = dict(zip(uniq, np.random.default_rng(seed).permutation(len(uniq))))
    g = np.array([perm[x] for x in groups])
    out = []
    for tr, va in GroupKFold(n_splits=n).split(np.zeros(len(g)), groups=g):
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2:
            out.append((tr, va))
    return out


def grid_search(make, grid: dict, X, y, groups, n_splits=3, seed=42, sample_weight=None):
    """make(**params) -> unfitted estimator with fit(X, y, sample_weight=) / predict_proba. Returns best params (default if no valid folds)."""
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    folds = inner_group_folds(groups, np.asarray(y), n_splits, seed)
    if not folds:
        return combos[0], None
    best, best_s = combos[0], -np.inf
    for p in combos:
        sc = []
        for tr, va in folds:
            m = make(**p)
            w = None if sample_weight is None else sample_weight[tr]
            m.fit(X.iloc[tr], np.asarray(y)[tr], **({} if w is None else {"sample_weight": w}))
            sc.append(pr_auc(np.asarray(y)[va], m.predict_proba(X.iloc[va])[:, 1]))
        s = np.nanmean(sc)
        if s > best_s:
            best, best_s = p, s
    return best, best_s
