"""Published rainfall intensity-duration (I-D) threshold baselines: I = a * D^-b, I in mm/h, D in hours.

Applicability warnings (state them in the paper):
  * fitted on gauge/daily data in specific areas (Kanungo & Sharma: Chamoli-Joshimath, 2009-2012, 81 events); we feed it 5-10 km
    satellite pixels, so exceedance is not like-for-like;
  * we only have daily totals, so I = cumulative_mm / (24 * D_days) is a MEAN intensity over the window, never an hourly peak;
  * the score is max over the scored durations of I_obs / I_threshold (>= 1 means 'exceeds the published threshold').
The rule has nothing to fit. For a probability (Brier score) `calibrate()` fits a 1-feature logistic map on TRAINING data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def threshold_mm_per_h(D_hours, a, b):
    return a * np.power(D_hours, -b)


def exceedance_ratio(df: pd.DataFrame, product: str, durations_days, a: float, b: float) -> pd.DataFrame:
    """Per-duration I_obs / I_thr (columns ratio_<D>d); NaN if the rainfall column is NaN (never imputed)."""
    out = {}
    for d in durations_days:
        i_obs = df[f"{product}_rain_{d}d"].to_numpy(float) / (24.0 * d)
        out[f"ratio_{d}d"] = i_obs / threshold_mm_per_h(24.0 * d, a, b)
    return pd.DataFrame(out, index=df.index)


class IDThreshold:
    def __init__(self, name, a, b, product="imerg", durations_days=(1, 3, 7)):
        self.name, self.a, self.b, self.product, self.durations = name, a, b, product, tuple(durations_days)
        self._cal = None

    def score(self, df) -> np.ndarray:
        r = exceedance_ratio(df, self.product, self.durations, self.a, self.b)
        return r.max(axis=1, skipna=False).to_numpy()

    def alert(self, df) -> np.ndarray:
        return self.score(df) >= 1.0

    def fit(self, df, y, sample_weight=None):
        """Optional probability calibration on the TRAINING fold only (logistic on log score)."""
        s = np.log(np.clip(self.score(df), 1e-6, None))
        ok = np.isfinite(s)
        self._cal = LogisticRegression(C=1e6, max_iter=1000).fit(s[ok].reshape(-1, 1), np.asarray(y)[ok],
                                                                  sample_weight=None if sample_weight is None else np.asarray(sample_weight)[ok])
        return self

    def predict_proba(self, df) -> np.ndarray:
        s = np.log(np.clip(self.score(df), 1e-6, None))
        p = np.full(len(df), np.nan)
        ok = np.isfinite(s)
        if self._cal is None:
            raise RuntimeError("call fit() on the training fold first to calibrate")
        p[ok] = self._cal.predict_proba(s[ok].reshape(-1, 1))[:, 1]
        return p


class AntecedentRule:
    """Kanungo & Sharma (2014) antecedent minima: alert if 10-day >= 55 mm AND/OR 20-day >= 185 mm (mode 'and' | 'or').
    Needs the lag columns, so it is evaluated from the Phase-2 rain series, not from the summary features."""
    def __init__(self, a10=55.0, a20=185.0, mode="and"):
        self.a10, self.a20, self.mode = a10, a20, mode

    def alert(self, ar10: np.ndarray, ar20: np.ndarray) -> np.ndarray:
        c10, c20 = ar10 >= self.a10, ar20 >= self.a20
        return (c10 & c20) if self.mode == "and" else (c10 | c20)
