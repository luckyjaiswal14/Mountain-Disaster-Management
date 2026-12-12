"""Ensembles built from out-of-fold (OOF) predictions only.

OOF predictions come from GROUP-aware inner folds on the training rows (blocks never straddle an inner train/validation pair), so
weights (soft voting) and the meta model (stacking) never see a base learner's prediction on a row it was trained on.
Members are given as factories so every inner fold and the final refit use fresh, unfitted models.
The MLP is an optional member: it is used only when the training fold has >= `min_pos` positives, otherwise `fallback` replaces it
(project rule: do not force deep learning on thin data).
Honest caveat: ensembles are NOT assumed to beat their members; the runner reports paired block-bootstrap differences against the best member.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation.metrics import pr_auc
from src.models.tuning import inner_group_folds

log = logging.getLogger("ensemble")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def oof_matrix(factories: dict, df, y, sample_weight, n_splits, seed):
    """Returns (P, covered): P[n, k] OOF probabilities, covered[n] True where every member produced one."""
    y = np.asarray(y)
    P = np.full((len(df), len(factories)), np.nan)
    for tr, va in inner_group_folds(df["block_id"].to_numpy(), y, n_splits, seed):
        for k, (name, make) in enumerate(factories.items()):
            m = make().fit(df.iloc[tr], y[tr], None if sample_weight is None else sample_weight[tr])
            P[va, k] = m.predict_proba(df.iloc[va])
    return P, np.isfinite(P).all(axis=1)


class _Base:
    def __init__(self, name, factories, optional=None, fallback=None, inner_splits=3, seed=42):
        """optional=(member_name, min_train_positives); fallback=(member_name, factory) used when the optional member is not supported."""
        self.name, self.factories, self.optional, self.fallback = name, dict(factories), optional, fallback
        self.inner_splits, self.seed = inner_splits, seed
        self.members_used_, self.members_ = None, None

    def _active(self, n_pos):
        f = dict(self.factories)
        if self.optional and n_pos < self.optional[1]:
            f.pop(self.optional[0], None)
            if self.fallback:
                f[self.fallback[0]] = self.fallback[1]
        return f

    def _fit_members(self, f, df, y, sw):
        self.members_used_ = list(f)
        self.members_ = [make().fit(df, y, sw) for make in f.values()]

    def _member_probs(self, df):
        return np.column_stack([m.predict_proba(df) for m in self.members_])

    def score(self, df):
        return self.predict_proba(df)


class SoftVoting(_Base):
    """Probability averaging. Weights start equal; with weights='cv' they are chosen on a 0.1 simplex grid by OOF PR-AUC of the training fold."""

    def __init__(self, *a, weights="cv", **kw):
        super().__init__(*a, **kw)
        self.weights_mode, self.weights_ = weights, None

    def fit(self, df, y, sample_weight=None):
        y = np.asarray(y); sw = None if sample_weight is None else np.asarray(sample_weight, float)
        f = self._active(int(y.sum()))
        k = len(f)
        w = np.full(k, 1.0 / k)
        if self.weights_mode == "cv" and k > 1:
            P, cov = oof_matrix(f, df, y, sw, self.inner_splits, self.seed)
            if cov.sum() > 20 and len(np.unique(y[cov])) == 2:
                steps = [s / 10 for s in range(11)]
                best, bs = w, pr_auc(y[cov], P[cov] @ w)
                for c in itertools.product(steps, repeat=k - 1):
                    if sum(c) > 1 + 1e-9:
                        continue
                    cand = np.array(list(c) + [1 - sum(c)])
                    s = pr_auc(y[cov], P[cov] @ cand)
                    if s > bs + 1e-12 or (abs(s - bs) <= 1e-12 and np.abs(cand - 1 / k).sum() < np.abs(best - 1 / k).sum()):
                        best, bs = cand, s
                w = best
        self.weights_ = dict(zip(f, np.round(w, 3)))
        self._w = w
        self._fit_members(f, df, y, sw)
        return self

    def predict_proba(self, df):
        return self._member_probs(df) @ self._w


class Stacking(_Base):
    """Meta learner = logistic regression on logit(OOF probabilities) of the base learners (training rows only)."""

    def fit(self, df, y, sample_weight=None):
        y = np.asarray(y); sw = None if sample_weight is None else np.asarray(sample_weight, float)
        f = self._active(int(y.sum()))
        P, cov = oof_matrix(f, df, y, sw, self.inner_splits, self.seed)
        self.meta_rows_ = int(cov.sum())
        self.meta_fallback_ = not (cov.sum() > 20 and len(np.unique(y[cov])) == 2)
        if self.meta_fallback_:
            log.warning("too little OOF data for the meta learner: falling back to equal-weight averaging")
            self.meta = None
        else:
            self.meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(_logit(P[cov]), y[cov],
                                                                                             sample_weight=None if sw is None else sw[cov])
        self._fit_members(f, df, y, sw)
        return self

    def predict_proba(self, df):
        P = self._member_probs(df)
        return P.mean(axis=1) if self.meta is None else self.meta.predict_proba(_logit(P))[:, 1]

    def meta_coefficients(self):
        return None if self.meta is None else dict(zip(self.members_used_, self.meta.coef_[0].round(3)))
