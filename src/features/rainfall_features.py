"""Rainfall indicators from daily rain lag columns (lag 00 = event day).

Leakage rule (event-day classification): every window ENDS on the event day (end_offset_days = 0).
For a strict day-ahead experiment set end_offset_days = 1: the windows then end the day before.
Units: daily totals in mm/day. Intensity here is mean mm/day over the window (cumulative / D days). Published
I-D thresholds are in mm/h vs hours (Kanungo & Sharma 2014) - their units and duration definition must be checked
against the paper in Phase 4 before any conversion; nothing here pretends the two are the same.
Missing days propagate as NaN (no silent imputation; imputation belongs inside CV folds).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (1, 3, 7, 15, 30)


def lag_matrix(df: pd.DataFrame, prefix: str, end_offset_days: int = 0, n_max: int | None = None) -> np.ndarray:
    """Return array [rows, lags] with column 0 = day (t - end_offset). Columns are `<prefix>_lag_00..`."""
    cols = sorted(c for c in df.columns if c.startswith(f"{prefix}_lag_"))
    if not cols:
        raise KeyError(f"no columns named {prefix}_lag_NN")
    m = df[cols].to_numpy(float)
    m = m[:, end_offset_days:]
    return m[:, :n_max] if n_max else m


def rain_features(df: pd.DataFrame, prefix: str, end_offset_days: int = 0, k_api: float = 0.9) -> pd.DataFrame:
    """Daily, 3/7/15/30-day cumulative, intensity, antecedent and API features for one rainfall product."""
    R = lag_matrix(df, prefix, end_offset_days)
    if R.shape[1] < 30:
        raise ValueError(f"need >= 30 lags for the 30-day window, got {R.shape[1]}")
    s = lambda a, b: R[:, a:b].sum(axis=1)  # NaN-propagating
    out = {f"{prefix}_rain_{d}d": s(0, d) for d in WINDOWS}
    out[f"{prefix}_rain_1d"] = R[:, 0]
    for d in WINDOWS:
        out[f"{prefix}_intensity_{d}d"] = out[f"{prefix}_rain_{d}d"] / d          # mm/day averaged over D days
    out[f"{prefix}_antecedent_3_29d"] = s(3, 30)                               # days t-3..t-29: before the 3-day event window
    out[f"{prefix}_max_daily_7d"] = R[:, :7].max(axis=1)
    out[f"{prefix}_wet_days_30d"] = np.where(np.isnan(R[:, :30]).any(axis=1), np.nan, (R[:, :30] >= 1.0).sum(axis=1))
    n = R.shape[1]
    out[f"{prefix}_api_k{int(k_api * 10):02d}"] = (R * (k_api ** np.arange(n))).sum(axis=1)   # antecedent precipitation index
    res = pd.DataFrame(out, index=df.index)
    res[f"{prefix}_rain_1d"] = res[f"{prefix}_rain_1d"].astype(float)
    return res


def id_pairs(feats: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Long table of (duration D days, mean intensity mm/day, cumulative mm) per row, for I-D plots and threshold baselines."""
    parts = []
    for d in WINDOWS:
        parts.append(pd.DataFrame({"row": feats.index, "duration_days": d,
                                   "intensity_mm_per_day": feats[f"{prefix}_intensity_{d}d"].to_numpy(),
                                   "cumulative_mm": feats[f"{prefix}_rain_{d}d"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def antecedent_before_event(df: pd.DataFrame, prefix: str, days: int, end_offset_days: int = 0) -> np.ndarray:
    """Rain over the `days` days BEFORE the event day (lags 1..days, shifted by end_offset). Used for the Kanungo & Sharma (2014)
    10- and 20-day antecedent thresholds (their exact window definition is unverified, see configs/config.yaml)."""
    R = lag_matrix(df, prefix, end_offset_days)
    return R[:, 1:days + 1].sum(axis=1)
