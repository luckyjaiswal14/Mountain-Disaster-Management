"""Phase 3 tests on in-memory TEST FIXTURES (not data, not results)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import inventory, negatives, panel  # noqa: E402

CFG = inventory.load_config()


def fixture(n=12):
    rng = np.random.default_rng(1)
    pos = pd.DataFrame({"point_id": [f"P{i}" for i in range(n)], "latitude": rng.uniform(30.2, 30.8, n), "longitude": rng.uniform(78.8, 79.4, n),
                        "date": pd.to_datetime("2013-06-16") + pd.to_timedelta(rng.integers(0, 90, n), "D")})
    inv = pd.DataFrame({"event_date": pos.date, "date_end": pos.date, "lat": pos.latitude, "lon": pos.longitude})
    return pos.assign(date=pos.date.dt.strftime("%Y-%m-%d")), inv


def test_negatives_obey_exclusion_season_and_are_reproducible():
    pos, inv = fixture()
    a, st = negatives.sample_negatives(pos, inv, CFG)
    b, _ = negatives.sample_negatives(pos, inv, CFG)
    pd.testing.assert_frame_equal(a, b)                                   # seed -> identical output
    assert st["failed"] == {"A": 0, "B": 0} and len(a) == len(pos) * CFG["panel"]["negatives_per_positive"]
    chk = negatives.verify_negatives(a, pos, inv, CFG)
    assert chk["violating_exclusion"] == 0 and chk["outside_season_window"] == 0
    assert chk["duplicate_rows"] == 0 and chk["coincide_with_positive"] == 0
    typeA = a[a.neg_type == "A"].merge(pos, left_on="parent_point_id", right_on="point_id", suffixes=("", "_p"))
    assert (typeA.latitude == typeA.latitude_p).all() and (typeA.date != typeA.date_p).all()


def test_verifier_catches_a_planted_violation():
    pos, inv = fixture()
    bad = pd.DataFrame({"latitude": [pos.latitude[0]], "longitude": [pos.longitude[0]],
                        "date": [(pd.Timestamp(pos.date[0]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")]})
    assert negatives.verify_negatives(bad, pos, inv, CFG)["violating_exclusion"] == 1


def test_exclusion_uses_whole_inventory_not_only_positives():
    pos, inv = fixture(1)
    extra = pd.DataFrame({"event_date": [pd.Timestamp("2015-07-10")], "date_end": [pd.Timestamp("2015-07-10")], "lat": [30.5], "lon": [79.0]})
    ex = negatives.Exclusion(pd.concat([inv, extra]), 3, 10.0)
    assert ex.blocked(30.52, 79.0, "2015-07-12") and not ex.blocked(30.52, 79.0, "2015-07-14") and not ex.blocked(31.5, 79.0, "2015-07-10")


def test_optical_gap_validator():
    ok = pd.DataFrame({"date": ["2020-07-01"], "opt_window_end": ["2020-06-01"]})
    assert panel.validate_optical_gap(ok, 30)["min_gap_days"] == 30
    with pytest.raises(ValueError):
        panel.validate_optical_gap(pd.DataFrame({"date": ["2020-07-01"], "opt_window_end": ["2020-06-15"]}), 30)


def test_plausibility_filter_never_drops_positives():
    df = pd.DataFrame({"label": [1, 0, 0, 0], "elevation": [3000, 3200, 5000, 1000], "wc_snow_frac": [0.9, 0.0, 0.0, 0.8], "wc_water_frac": [0, 0, 0, 0]})
    out, r = panel.plausibility_filter(df, CFG["panel"]["plausibility"])
    assert (out.label == 1).sum() == 1 and len(out) == 2 and r == {"snow_or_water": 1, "above_highest_positive_plus_margin": 1}


def test_road_weights_balance_distributions():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"label": [1] * 300 + [0] * 900, "road_dist_km": np.r_[rng.exponential(0.5, 300), rng.exponential(3.0, 900)]})
    w = panel.road_bias_weights(df, 10, (0.05, 50.0))
    n = df[df.label == 0]
    assert (w[df.label == 1] == 1).all() and w[n.index].mean() == pytest.approx(1.0)
    assert abs(panel.weighted_median(n.road_dist_km, w[n.index]) - df[df.label == 1].road_dist_km.median()) < abs(n.road_dist_km.median() - df[df.label == 1].road_dist_km.median())


def test_block_ids_group_neighbours():
    b = panel.block_ids([30.500, 30.501, 30.9], [79.0, 79.001, 79.0], 10)
    assert b[0] == b[1] != b[2]
