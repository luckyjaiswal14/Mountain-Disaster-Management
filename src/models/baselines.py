"""Statistical baselines. All fitting uses TRAINING rows only; imputation/scaling live inside the sklearn Pipeline so they are
re-fit per fold (leakage rule 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class LogisticBaseline:
    """Baseline 2 (road-only) and Baseline 4 (environmental) logistic regression."""

    def __init__(self, name, features, log_features=(), C=1.0, class_weight="balanced", seed=42):
        self.name, self.features, self.log_features = name, list(features), set(log_features)
        self.pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                              ("lr", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=seed))])

    def _X(self, df):
        missing = [c for c in self.features if c not in df]
        if missing:
            raise KeyError(f"{self.name}: missing feature columns {missing}")
        X = df[self.features].astype(float).copy()
        for c in self.log_features:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def fit(self, df, y, sample_weight=None):
        kw = {} if sample_weight is None else {"lr__sample_weight": np.asarray(sample_weight)}
        self.pipe.fit(self._X(df), np.asarray(y), **kw)
        return self

    def predict_proba(self, df):
        return self.pipe.predict_proba(self._X(df))[:, 1]

    def score(self, df):
        return self.predict_proba(df)

    def coefficients(self):
        return dict(zip(self.features, self.pipe.named_steps["lr"].coef_[0].round(4)))


class SusceptibilityPrior:
    """Baseline 3: a STATIC susceptibility value sampled at each point (a column you add from a published map).
    It ranks places, has no dated information, and must not be presented as a dynamic early-warning model."""

    def __init__(self, column="susceptibility", name="susceptibility_prior"):
        self.column, self.name = column, name

    def fit(self, df, y, sample_weight=None):
        return self

    def score(self, df):
        if self.column not in df:
            raise KeyError(f"{self.column} not in panel: sample your susceptibility raster at the panel points first")
        return df[self.column].to_numpy(float)
