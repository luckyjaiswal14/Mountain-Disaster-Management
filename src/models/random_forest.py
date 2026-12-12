"""Model A: Random Forest (class-weighted, small group-CV grid, impurity importances). Imputation lives inside the pipeline (per fit)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.models.tuning import grid_search


class RFModel:
    def __init__(self, name, features, n_estimators=300, grid=None, tune=True, inner_splits=3, seed=42, n_jobs=-1):
        self.name, self.features, self.n_estimators, self.grid = name, list(features), n_estimators, grid or {}
        self.tune, self.inner_splits, self.seed, self.n_jobs = tune, inner_splits, seed, n_jobs
        self.best_params_, self.pipe = {}, None

    def _make(self, **p):
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("rf", RandomForestClassifier(n_estimators=self.n_estimators, class_weight="balanced_subsample",
                                                       random_state=self.seed, n_jobs=self.n_jobs, **{f"{k}": v for k, v in p.items()}))])

    def fit(self, df, y, sample_weight=None):
        X, y = df[self.features].astype(float), np.asarray(y)
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        grid = {k: v for k, v in self.grid.items()}
        self.best_params_ = {}
        if self.tune and grid:
            wrap = lambda **p: _Wrap(self._make(**p), "rf__sample_weight")
            self.best_params_, _ = grid_search(wrap, grid, X, y, df["block_id"].to_numpy(), self.inner_splits, self.seed, sw)
        self.pipe = self._make(**self.best_params_)
        self.pipe.fit(X, y, **({} if sw is None else {"rf__sample_weight": sw}))
        return self

    def predict_proba(self, df):
        return self.pipe.predict_proba(df[self.features].astype(float))[:, 1]

    score = predict_proba

    def importances(self) -> pd.Series:
        return pd.Series(self.pipe.named_steps["rf"].feature_importances_, index=self.features).sort_values(ascending=False)


class _Wrap:
    """Lets grid_search pass sample_weight to a Pipeline step."""
    def __init__(self, pipe, key):
        self.pipe, self.key = pipe, key

    def fit(self, X, y, sample_weight=None):
        self.pipe.fit(X, y, **({} if sample_weight is None else {self.key: sample_weight}))
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)
