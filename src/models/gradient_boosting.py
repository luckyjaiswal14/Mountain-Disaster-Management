"""Model B: gradient boosting. XGBoost when installed (regularised, scale_pos_weight, native NaN handling), otherwise scikit-learn
HistGradientBoosting. Small group-CV grid. Probabilities are for the SAMPLED panel, not real-world risk."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.random_forest import _Wrap
from src.models.tuning import grid_search

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:  # noqa: BLE001
    HAVE_XGB = False


class GBModel:
    def __init__(self, name, features, n_estimators=300, learning_rate=0.05, reg_lambda=5.0, grid=None, tune=True,
                 inner_splits=3, seed=42, n_jobs=1):
        self.name, self.features, self.n_estimators, self.lr, self.reg = name, list(features), n_estimators, learning_rate, reg_lambda
        self.grid, self.tune, self.inner_splits, self.seed, self.n_jobs = grid or {}, tune, inner_splits, seed, n_jobs
        self.best_params_, self.est, self.backend = {}, None, "xgboost" if HAVE_XGB else "sklearn_hgb"
        self._spw = 1.0

    def _make(self, **p):
        if HAVE_XGB:
            return _Wrap2(XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.lr, reg_lambda=self.reg, subsample=0.8,
                                        colsample_bytree=0.8, scale_pos_weight=self._spw, tree_method="hist", random_state=self.seed,
                                        n_jobs=self.n_jobs, eval_metric="logloss", **p))
        from sklearn.ensemble import HistGradientBoostingClassifier
        hp = dict(p); hp["max_depth"] = hp.get("max_depth", 3); hp.pop("min_child_weight", None)
        return _Wrap2(HistGradientBoostingClassifier(max_iter=self.n_estimators, learning_rate=self.lr, l2_regularization=self.reg,
                                                     class_weight="balanced", random_state=self.seed, **hp))

    def fit(self, df, y, sample_weight=None):
        X, y = df[self.features].astype(float), np.asarray(y)
        self._spw = float((y == 0).sum() / max((y == 1).sum(), 1))
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        self.best_params_ = {}
        if self.tune and self.grid:
            self.best_params_, _ = grid_search(lambda **p: self._make(**p), self.grid, X, y, df["block_id"].to_numpy(), self.inner_splits, self.seed, sw)
        self.est = self._make(**self.best_params_)
        self.est.fit(X, y, sample_weight=sw)
        return self

    def predict_proba(self, df):
        return self.est.predict_proba(df[self.features].astype(float))[:, 1]

    score = predict_proba

    def importances(self) -> pd.Series:
        e = self.est.est
        imp = getattr(e, "feature_importances_", None)
        return pd.Series(imp if imp is not None else np.nan, index=self.features).sort_values(ascending=False)


class _Wrap2:
    def __init__(self, est):
        self.est = est

    def fit(self, X, y, sample_weight=None):
        self.est.fit(X, y, **({} if sample_weight is None else {"sample_weight": sample_weight}))
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)
