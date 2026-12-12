"""Merge GEE exports into the modelling panel and derive rainfall features in Python (single source of truth)."""
import glob

import numpy as np
import pandas as pd

RAIN_WINDOWS = (1, 3, 7, 15, 30, 60)


def read_event_exports(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No Earth Engine event exports match {pattern}. Run gee/02_export_event_features.py and download the CSVs.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def rain_features(df, nlag=60):
    lag = [f"rain_lag_{k:02d}" for k in range(nlag)]
    miss = [c for c in lag if c not in df]
    if miss:
        raise ValueError(f"missing CHIRPS lag columns, e.g. {miss[:3]}")
    R = df[lag].to_numpy(float)
    out = {f"rain_{w}d": np.nansum(R[:, :w], axis=1) * np.where(np.isnan(R[:, :w]).all(axis=1), np.nan, 1) for w in RAIN_WINDOWS}
    out["rain_max_1d_in_30d"] = np.nanmax(R[:, :30], axis=1)
    # antecedent precipitation index, decay k=0.9 (a standard soil-wetness proxy)
    api = np.zeros(len(df))
    for k in range(nlag - 1, -1, -1):
        api = 0.9 * api + np.nan_to_num(R[:, k])
    out["api_k09"] = api
    out["rainfall"] = out.pop("rain_1d")
    return pd.DataFrame(out, index=df.index)


def quake_feature(panel, quakes_csv, radius_km=100.0):
    q = pd.read_csv(quakes_csv)
    q["time"] = pd.to_datetime(q["time"]).dt.tz_localize(None)
    res = np.zeros(len(panel))
    d = pd.to_datetime(panel["date"]).to_numpy()
    for i, (lat, lon, t) in enumerate(zip(panel.latitude, panel.longitude, d)):
        s = q[(q.time <= t) & (q.time > t - np.timedelta64(30, "D"))]
        if len(s):
            dist = np.hypot((s.latitude - lat) * 111, (s.longitude - lon) * 96)
            s = s[dist <= radius_km]
            res[i] = s.mag.max() if len(s) else 0.0
    return res


def build_panel(points, event_feats, cells, quakes_csv=None, nlag=60):
    ef = event_feats.drop(columns=[c for c in ("cell_id", "latitude", "longitude", "date", "label", "system:index", ".geo") if c in event_feats])
    df = points.merge(ef, on="row_id", how="left", validate="one_to_one")
    if df["rain_lag_00"].isna().all():
        raise ValueError("All CHIRPS values are NaN after merge: check row_id alignment of the export.")
    df = pd.concat([df, rain_features(df, nlag)], axis=1)
    static_cols = [c for c in cells.columns if c not in ("latitude", "longitude", ".geo", "system:index")]
    df = df.merge(cells[static_cols], on="cell_id", how="left")
    df["seismic_activity"] = quake_feature(df, quakes_csv) if quakes_csv else np.nan
    df["historical_disaster_label"] = df["label"].astype(int)
    df["data_source"] = "real"
    return df.drop(columns=["label"])
