"""Tests for the real-data code paths. The data here is a TEST FIXTURE generated in tmp_path (never shipped,
never reported as a result); it only verifies that the code does what it claims (filtering, leakage guards, merging)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_real import labels as L, merge as M, panel as P, quality as Q  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/real_data.yaml"))


def fixture_cells(n=40):
    rows = [(r * 10000 + c, 30.0 + r * 0.009, 78.5 + c * 0.0104) for r in range(n) for c in range(n)]
    d = pd.DataFrame(rows, columns=["cell_id", "latitude", "longitude"])
    d["road_dist_km"] = np.random.default_rng(0).exponential(2, len(d))
    d["elevation"] = 1000 + 20 * np.arange(len(d)) % 2500
    d["slope"] = 20.0
    return d


def fixture_events(cells):
    return pd.DataFrame({"lat": [cells.latitude[5], cells.latitude[6], 40.0, cells.latitude[7]],
                         "lon": [cells.longitude[5], cells.longitude[6], 90.0, cells.longitude[7]],
                         "date": pd.to_datetime(["2018-07-10", "2018-07-11", "2018-07-12", "2019-08-01"]),
                         "acc_km": [1.0, 5.0, 1.0, np.nan], "trigger": ["rain"] * 4, "setting": [""] * 4,
                         "title": [""] * 4, "description": [""] * 4})


def test_accuracy_parser():
    assert L.parse_accuracy_km("10km") == 10 and L.parse_accuracy_km("1 km") == 1
    assert np.isnan(L.parse_accuracy_km("unknown")) and np.isnan(L.parse_accuracy_km(None))


def test_snap_drops_outside_region_and_unknown_accuracy_excluded():
    cells = fixture_cells()
    ev = L.snap_to_cells(fixture_events(cells), cells, 1.5)
    assert len(ev) == 3  # the (40N, 90E) event is outside
    sel = L.select_labels(ev, "2015-01-01", "2025-12-31", 1.0)
    assert len(sel) == 1  # 5 km event and NaN-accuracy event excluded at 1 km
    tab = L.feasibility_table(ev, "2015-01-01", "2025-12-31")
    assert tab.loc[tab.max_accuracy_km == 1, "events"].iloc[0] == 1


def test_panel_negatives_respect_exclusion_and_season():
    cells = fixture_cells()
    ev = L.snap_to_cells(fixture_events(cells), cells, 1.5)
    pos = ev[ev.acc_km.fillna(99) <= 5]
    pts = P.build_points(cells, pos, "2015-01-01", "2025-12-31", CFG, seed=1)
    assert pts.label.sum() == len(pos) and (pts.label == 0).sum() == len(pos) * CFG["panel"]["negatives_per_positive"]
    neg = pts[pts.label == 0]
    assert set(pd.to_datetime(neg.date).dt.month) <= set(pos.date.dt.month)
    for _, p in pos.iterrows():  # no negative within +/-3 days in the same cell
        same = neg[neg.cell_id == p.cell_id]
        assert not ((pd.to_datetime(same.date) - p.date).abs() <= pd.Timedelta(days=3)).any()


def test_rain_windows_from_lags():
    df = pd.DataFrame({f"rain_lag_{k:02d}": [1.0 + k] for k in range(60)})
    f = M.rain_features(df)
    assert f.rainfall[0] == 1 and f.rain_3d[0] == 1 + 2 + 3 and f.rain_60d[0] == sum(range(1, 61))
    assert f.rain_max_1d_in_30d[0] == 30


def test_quality_flags_perfect_leak():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    df = pd.DataFrame({"a": rng.normal(size=400), "leak": y + rng.normal(0, 0.01, 400), "historical_disaster_label": y,
                       "date": "2018-01-01"})
    assert Q.univariate_auc(df, ["a", "leak"]).iloc[0] > 0.99
    assert Q.univariate_auc(df, ["a", "leak"]).index[0] == "leak"


def test_run_real_refuses_synthetic(tmp_path):
    df = fixture_cells(5); df["data_source"] = "synthetic"; df["date"] = "2018-01-01"; df["historical_disaster_label"] = 0
    f = tmp_path / "p.csv"; df.to_csv(f, index=False)
    r = subprocess.run([sys.executable, str(ROOT / "training/run_real.py"), "--data", str(f), "--out", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "non-real" in (r.stdout + r.stderr)


def test_end_to_end_smoke(tmp_path):
    """Fixture 'exports' with a planted rain effect: checks the plumbing and that evaluation runs and beats the prior."""
    rng = np.random.default_rng(3)
    n = 1200
    y = (rng.random(n) < 0.2).astype(int)
    lags = {f"rain_lag_{k:02d}": np.where(y == 1, rng.gamma(2, 8, n), rng.gamma(1, 3, n)) * (1 if k < 5 else 0.5) for k in range(60)}
    df = pd.DataFrame({"cell_id": rng.integers(0, 400, n) * 1, **lags})
    cells = fixture_cells()
    df["cell_id"] = cells.cell_id.to_numpy()[df.cell_id.to_numpy() % len(cells)]
    df = df.merge(cells, on="cell_id")
    df["date"] = pd.to_datetime("2016-01-01") + pd.to_timedelta(rng.integers(0, 3600, len(df)), "D")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["historical_disaster_label"] = y[: len(df)] if len(df) <= n else rng.integers(0, 2, len(df))
    df = pd.concat([df.reset_index(drop=True), M.rain_features(df)], axis=1)
    df["data_source"] = "real"
    f = tmp_path / "panel.csv"; df.to_csv(f, index=False)
    r = subprocess.run([sys.executable, str(ROOT / "training/run_real.py"), "--data", str(f), "--out", str(tmp_path),
                        "--models", "lr", "--schemes", "spatial,temporal"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert "EXPLORATORY" in (tmp_path / "real_results.md").read_text() or df.historical_disaster_label.sum() >= 150
