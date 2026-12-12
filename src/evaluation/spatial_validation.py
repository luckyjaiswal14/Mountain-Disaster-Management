"""Validation splits. Folds are built from GROUPS (10 km blocks), never random rows.

spatial_block_cv        : GroupKFold on block_id. Known limit: neighbouring blocks can still be correlated (edge effect); a
                          buffer around test blocks can be added later.
leave_one_year_out      : temporal; one calendar year of samples held out (groups by year).
leave_rudraprayag_out   : train on every non-Rudraprayag sample, test on Rudraprayag samples. Rows near the district border can
                          still be spatially close to training rows; this is documented, not hidden.
All return lists of (train_idx, test_idx) positional indices. Folds with a single class in test are dropped by the caller.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold


def spatial_block_cv(df, n_splits=5, seed=42):
    groups = df["block_id"].to_numpy()
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = dict(zip(uniq, rng.permutation(len(uniq))))              # seeded shuffle of block order
    g = np.array([perm[x] for x in groups])
    n = min(n_splits, len(uniq))
    return list(GroupKFold(n_splits=n).split(df, groups=g))


def leave_one_year_out(df, min_pos=1):
    out = []
    for y in sorted(df.year.unique()):
        te = np.where(df.year.to_numpy() == y)[0]
        if df.label.to_numpy()[te].sum() >= min_pos:
            out.append((np.where(df.year.to_numpy() != y)[0], te))
    return out


def leave_rudraprayag_out(df):
    r = df["in_rudraprayag"].to_numpy().astype(bool)
    if not r.any():
        return []
    return [(np.where(~r)[0], np.where(r)[0])]
