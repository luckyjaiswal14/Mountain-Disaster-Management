"""Phase 2 tests on in-memory TEST FIXTURES (hand-computable values); nothing here is data or a result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import preprocess  # noqa: E402
from src.features import anthropogenic_features as AF, rainfall_features as RF, terrain_features as TF  # noqa: E402


def lag_df(vals, prefix="imerg"):
    return pd.DataFrame([vals], columns=[f"{prefix}_lag_{k:02d}" for k in range(len(vals))])


def test_rain_windows_end_on_event_day_and_sum_correctly():
    v = [10.0, 5.0, 1.0] + [0.0] * 27 + [99.0] * 30     # lag0 = event day; lags 30..59 are huge and must NOT enter 30-day sums
    f = RF.rain_features(lag_df(v), "imerg")
    assert f.imerg_rain_1d[0] == 10 and f.imerg_rain_3d[0] == 16 and f.imerg_rain_7d[0] == 16
    assert f.imerg_rain_30d[0] == 16 and f.imerg_intensity_3d[0] == pytest.approx(16 / 3)
    assert f.imerg_antecedent_3_29d[0] == 0          # days t-3..t-29 are dry
    assert f.imerg_wet_days_30d[0] == 3


def test_end_offset_one_excludes_event_day():
    v = [50.0, 2.0, 1.0] + [0.0] * 57
    f0 = RF.rain_features(lag_df(v), "imerg", 0)
    f1 = RF.rain_features(lag_df(v), "imerg", 1)       # strict day-ahead: event-day rain (50) must vanish
    assert f0.imerg_rain_1d[0] == 50 and f1.imerg_rain_1d[0] == 2 and f1.imerg_rain_3d[0] == 3


def test_missing_rain_propagates_nan_not_zero():
    v = [np.nan, 5.0] + [0.0] * 58
    f = RF.rain_features(lag_df(v), "imerg")
    assert np.isnan(f.imerg_rain_3d[0]) and f.imerg_rain_30d.isna()[0]


def test_api_matches_hand_value():
    v = [10.0, 10.0] + [0.0] * 58
    assert RF.rain_features(lag_df(v), "imerg").imerg_api_k09[0] == pytest.approx(10 + 9)


def test_plane_slope_and_aspect():
    dx = 30.0
    z = np.tile(0.5 * dx * np.arange(20), (20, 1))           # rises toward the east at 0.5 -> faces west
    s, a = TF.slope_aspect(z, dx)
    assert s[10, 10] == pytest.approx(np.degrees(np.arctan(0.5)), abs=1e-6) and a[10, 10] == pytest.approx(270, abs=1e-6)
    zn = np.tile((0.5 * dx * np.arange(20))[:, None], (1, 20))  # rows increase southward -> rises to the south -> faces north
    assert TF.slope_aspect(zn, dx)[1][10, 10] == pytest.approx(0, abs=1e-6) or TF.slope_aspect(zn, dx)[1][10, 10] == pytest.approx(360, abs=1e-6)


def test_curvature_sign_and_flat_aspect():
    x = np.arange(-5, 6) * 10.0
    bowl = (x[None, :] ** 2 + x[:, None] ** 2) / 1000.0
    assert TF.curvature(bowl, 10.0)[5, 5] > 0                       # concave
    assert TF.curvature(-bowl, 10.0)[5, 5] < 0                      # convex
    assert np.isnan(TF.slope_aspect(np.ones((5, 5)), 30)[1]).all()


def test_twi_increases_with_area_and_decreases_with_slope():
    assert TF.twi(np.array([100]), np.array([10.0]), 30)[0] > TF.twi(np.array([10]), np.array([10.0]), 30)[0]
    assert TF.twi(np.array([100]), np.array([30.0]), 30)[0] < TF.twi(np.array([100]), np.array([10.0]), 30)[0]
    assert np.isfinite(TF.twi(np.array([1]), np.array([0.0]), 30)[0])


def roads_fixture():
    # one east-west road at lat 30.0 from lon 79.00 to 79.02 (about 1.9 km), plus a non-road way that must be ignored
    way = {"tags": {"highway": "tertiary"}, "geometry": [{"lat": 30.0, "lon": 79.00}, {"lat": 30.0, "lon": 79.02}]}
    path = {"tags": {"highway": "footway"}, "geometry": [{"lat": 30.1, "lon": 79.0}, {"lat": 30.1, "lon": 79.02}]}
    place = {"type": "node", "lat": 30.045, "lon": 79.01, "tags": {"place": "village"}}
    return [way, path], [place]


def test_anthropogenic_distances_and_density():
    roads, places = roads_fixture()
    pts = pd.DataFrame({"point_id": ["a", "b"], "latitude": [30.009, 30.1], "longitude": [79.01, 79.01]})
    f = AF.anthropogenic_features(pts, roads, places)
    assert f.road_dist_km[0] == pytest.approx(1.0, abs=0.05)         # 0.009 deg ~ 1.0 km north of the road
    assert f.road_dist_km[1] == pytest.approx(11.1, abs=0.3)         # the footway at lat 30.1 is NOT a road
    assert f.settlement_dist_km[0] == pytest.approx(4.0, abs=0.2)
    d = AF.road_density_km_per_km2(np.array([[30.0, 79.01]]), AF.densify_ways(roads[:1]), 50, 1.0)[0]
    assert d == pytest.approx(2.0 / np.pi, rel=0.15)                 # ~2 km of road inside a 1 km circle


def test_no_roads_is_an_error_not_nan():
    with pytest.raises(ValueError):
        AF.anthropogenic_features(pd.DataFrame({"point_id": ["a"], "latitude": [30.0], "longitude": [79.0]}), [], [])


def test_rain_block_and_static_block_read_exports(tmp_path):
    d = pd.DataFrame({"point_id": ["x"], "date": ["2013-06-16"], **{f"chirps_lag_{k:02d}": [1.0] for k in range(60)},
                      **{f"imerg_lag_{k:02d}": [2.0] for k in range(60)}})
    d.to_csv(tmp_path / "point_rain_series_00.csv", index=False)
    pd.DataFrame({"point_id": ["x"], "elevation": [1500.0], "slope": [20.0], "system:index": ["0"], ".geo": ["{}"]}).to_csv(tmp_path / "static_terrain.csv", index=False)
    r = preprocess.rain_block(tmp_path, 0)
    assert r.chirps_rain_7d[0] == 7 and r.imerg_rain_30d[0] == 60
    s = preprocess.static_block(tmp_path)
    assert list(s.columns) == ["point_id", "elevation", "slope"]
