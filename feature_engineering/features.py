"""M3 feature engineering: small, documented, individually testable functions.

All functions are pure (no I/O). Anything that learns parameters (imputation,
scaling) lives in the sklearn Pipeline built in models/tabular.py so it is fitted
on TRAIN ONLY, which prevents scaler leakage.
"""
import numpy as np
import pandas as pd

RAIN_WINDOWS = (1, 3, 7, 15, 30)  # days; antecedent rainfall windows


def ndvi(nir, red, eps=1e-9):
    """NDVI = (NIR - Red) / (NIR + Red). Sentinel-2: NIR=B8, Red=B4. Range [-1, 1]."""
    nir, red = np.asarray(nir, float), np.asarray(red, float)
    return (nir - red) / (nir + red + eps)


def vegetation_loss(ndvi_before, ndvi_after, eps=1e-6):
    """Fractional NDVI decrease in [0, 1]; gains count as zero loss.

    LEAKAGE WARNING: `ndvi_after` must be dated BEFORE the prediction time minus a
    gap. A landslide itself lowers NDVI, so post-event imagery leaks the label.
    """
    b, a = np.asarray(ndvi_before, float), np.asarray(ndvi_after, float)
    return np.clip((b - a) / (np.abs(b) + eps), 0, 1)


def built_up_change(frac_before, frac_after):
    """Increase in built-up area fraction (both in [0, 1]); decreases clipped to 0."""
    return np.clip(np.asarray(frac_after, float) - np.asarray(frac_before, float), 0, 1)


def rainfall_windows(daily_mm: pd.Series, windows=RAIN_WINDOWS, lag=0):
    """Cumulative rainfall over trailing windows. `daily_mm` indexed by date, one row per day.

    lag=1 excludes the current day (use it when the label horizon starts today).
    """
    s = daily_mm.shift(lag)
    return pd.DataFrame({f"rain_{w}d": s.rolling(w, min_periods=1).sum() for w in windows})


def minmax(x, lo=None, hi=None):
    x = np.asarray(x, float)
    lo = np.nanmin(x) if lo is None else lo
    hi = np.nanmax(x) if hi is None else hi
    return np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)


def human_disturbance_index(road_proximity_km, built_up_change_, vegetation_loss_, weights=None, road_scale_km=10.0):
    """Weighted mean of three components, each scaled to [0, 1].

    Roads: 1 - min(distance, road_scale_km)/road_scale_km (closer = more disturbed).
    Default equal weights are a transparent assumption, NOT an estimated quantity:
    run a weight-sensitivity analysis and also test the raw components (see docs).
    """
    w = np.array(weights if weights is not None else [1, 1, 1], float)
    w = w / w.sum()
    road = 1 - np.clip(np.asarray(road_proximity_km, float), 0, road_scale_km) / road_scale_km
    return w[0] * road + w[1] * np.clip(built_up_change_, 0, 1) + w[2] * np.clip(vegetation_loss_, 0, 1)


# Feature sets for the ablation ladder (section 5.2 of docs/ARCHITECTURE.md)
RAIN = ["rainfall", "rain_3d", "rain_7d", "rain_15d", "rain_30d"]
TERRAIN = ["slope", "elevation"]
HYDRO_SEISMIC = ["soil_moisture", "seismic_activity"]
ANTHRO = ["vegetation_loss", "built_up_change", "road_proximity", "human_disturbance_index", "ndvi"]
FEATURE_SETS = {
    "B0_rain_only": RAIN,
    "B1_rain_terrain": RAIN + TERRAIN,
    "B2_plus_soil_seismic": RAIN + TERRAIN + HYDRO_SEISMIC,
    "B3_full": RAIN + TERRAIN + HYDRO_SEISMIC + ANTHRO,
    "B4_terrain_anthro_no_rain": TERRAIN + ANTHRO,
}
FORBIDDEN_AS_FEATURES = {"historical_disaster_label", "risk_category", "data_source", "cell_id", "date"}
for _k, _v in FEATURE_SETS.items():
    assert not (set(_v) & FORBIDDEN_AS_FEATURES), _k
