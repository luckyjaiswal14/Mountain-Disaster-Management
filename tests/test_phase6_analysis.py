"""Phase 6 tests on a SYNTHETIC TEST FIXTURE: code paths, geometry and leakage-free plumbing, not scientific results."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import inventory  # noqa: E402
from src.evaluation import bias_analysis as B, interpretability as I, reporting as R, run_models, run_phase6  # noqa: E402
from src.evaluation import spatial_validation as V  # noqa: E402
from src.models.gradient_boosting import GBModel  # noqa: E402
from src.models.random_forest import RFModel  # noqa: E402
from test_phase4_baselines import fixture_panel  # noqa: E402
from test_phase5_models import small_cfg  # noqa: E402


def panel6(nb=30, per=12):
    df = fixture_panel(nb, per)
    rng = np.random.default_rng(3)
    b = df.block_id.str[1:].astype(int)
    df["latitude"], df["longitude"] = 30.2 + 0.05 * b, 79.0 + 0.001 * b
    kinds = np.where(df.label == 1, "", np.where(rng.random(len(df)) < 0.5, "A", "B"))
    df["neg_type"] = kinds
    df["parent_point_id"] = np.where(kinds == "A", "p" + df.block_id.str[1:] + "_0", "")
    df["signal"] = df.label * 5 + rng.normal(0, 0.5, len(df)); df["noise"] = rng.normal(size=len(df))
    return df


def test_feature_groups():
    g = I.group_of
    assert (g("imerg_rain_3d"), g("slope"), g("modis_ndvi"), g("wc_tree_frac"), g("road_dist_km"), g("sm_era5_d7")) == \
           ("rainfall", "terrain", "vegetation", "land_cover", "anthropogenic", "soil_moisture")


def test_permutation_importance_ranks_signal_above_noise():
    df = panel6(); feats = ["signal", "noise"]
    f, g = I.cv_permutation_importance(RFModel("RF", feats, 30, tune=False), df, V.spatial_block_cv(df, 4), feats, n_repeats=3)
    assert f.loc["signal", "mean"] > f.loc["noise", "mean"] + 0.05 and abs(f.loc["noise", "mean"]) < 0.05


def test_tree_contributions_and_pdp():
    df = panel6(); y = df.label.to_numpy(); feats = ["signal", "noise"]
    gb = GBModel("GB", feats, 30, 0.1, 1.0, tune=False).fit(df, y)
    tc = I.tree_contributions(gb, df)
    if gb.backend == "xgboost":
        assert tc.index[0] == "signal" and (tc >= 0).all()
    pd_ = I.partial_dependence(gb, df, "signal", 8)
    assert pd_.mean_predicted_probability.is_monotonic_increasing or pd_.mean_predicted_probability.iloc[-1] > pd_.mean_predicted_probability.iloc[0]


def hav(la0, lo0, la1, lo1):
    p0, p1 = np.radians(la0), np.radians(la1)
    a = np.sin((p1 - p0) / 2) ** 2 + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lo1 - lo0) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def test_jitter_displacement_distance_and_type_a_inherits():
    df = panel6()
    for km in (1, 5, 10):
        j = B.jitter_points(df, km, 7)
        d = hav(j.orig_latitude, j.orig_longitude, j.latitude, j.longitude)
        assert np.allclose(d, km, rtol=0.02)
        assert set(j.point_id) == set(df[(df.label == 1) | (df.neg_type == "A")].point_id)        # Type B never displaced
    j = B.jitter_points(df, 5, 7).merge(df[["point_id", "parent_point_id", "label"]], on="point_id")
    parent = j[j.label == 1].set_index("point_id")
    child = j[j.parent_point_id != ""].set_index("point_id")
    ch = child.join(parent[["latitude", "longitude"]], on="parent_point_id", rsuffix="_p")
    assert np.allclose(ch.latitude, ch.latitude_p) and np.allclose(ch.longitude, ch.longitude_p)   # same displacement as its positive
    assert B.jitter_points(df, 5, 7).equals(B.jitter_points(df, 5, 7))                             # seeded


def test_apply_jitter_replaces_only_displaced_rows():
    df = panel6(); j = B.jitter_points(df, 5, 1)
    js = pd.DataFrame({"point_id": j.point_id, "slope": -1.0})
    out = B.apply_jitter(df, j, js)
    disp = out.point_id.isin(j.point_id)
    assert (out.loc[disp, "slope"] == -1).all() and (out.loc[~disp, "slope"] != -1).all()


def test_attach_accuracy_and_subsets():
    df = panel6()
    ev = pd.DataFrame({"point_id": df[df.label == 1].point_id, "location_accuracy_km": np.where(np.arange((df.label == 1).sum()) % 2, 5.0, np.nan)})
    d = B.attach_accuracy(df, ev)
    assert d[d.neg_type == "B"].location_accuracy_km.isna().all()
    sub = B.accuracy_subsets(d, (1, 5))
    m = sub["documented accuracy <= 5 km"]
    assert (d[m & (d.label == 1)].location_accuracy_km <= 5).all() and m[d.neg_type == "B"].all() and not sub["documented accuracy <= 1 km"][d.label == 1].any()


def test_road_diagnostics_columns():
    r = B.road_diagnostics(panel6())
    assert {"median_pos_km", "median_neg_km", "p_positives_closer"} <= set(r.columns) and len(r) >= 2


def test_plots_written(tmp_path):
    rng = np.random.default_rng(0); y = (rng.random(300) < 0.3).astype(int)
    oof = pd.DataFrame({"label": y, "S_a": y + rng.normal(0, 1, 300), "P_a": np.clip(0.3 + 0.2 * y + rng.normal(0, .1, 300), 0, 1), "A_a": (rng.random(300) < 0.3).astype(float)})
    files = R.curves(oof, tmp_path, "t") + [R.calibration_plot(oof, tmp_path, "t")]
    assert all(Path(f).exists() and Path(f).stat().st_size > 1000 for f in files)
    assert R.confusion_tables(oof).loc["a"].sum() == 300


def test_phase6_end_to_end_on_fixture(tmp_path):
    df = panel6(30, 12); cfg = small_cfg()
    cfg["phase6"].update(perm_repeats=2, pdp_top=2, n_boot=20, jitter_km=[5, 10])
    run_models.run(df, cfg, tmp_path / cfg["paths"]["tables_dir"], ["spatial_block_cv"])
    ev = pd.DataFrame({"point_id": df[df.label == 1].point_id, "location_accuracy_km": 5.0})
    j = B.jitter_points(df, 5, cfg["seed"]); (tmp_path / "data/external/gee").mkdir(parents=True)
    pd.DataFrame({"point_id": j.point_id, "slope": df.set_index("point_id").loc[j.point_id, "slope"].to_numpy() + 1}).to_csv(tmp_path / "data/external/gee/static_j5km_terrain.csv", index=False)
    res = run_phase6.run(df, cfg, tmp_path, ev)
    s = res["sensitivity"]
    assert "labels displaced 5 km" in set(s.setting) and "labels displaced 10 km" not in set(s.setting) and "original labels (0 km)" in set(s.setting)
    assert any("10 km" in n and "still needed" in n for n in res["notes"])
    assert (tmp_path / "reports/figures/partial_dependence.png").exists() and (tmp_path / "reports/tables/perm_importance_RF.csv").exists()
    assert "association, not causation" in run_phase6.render(res) or "not causation" in run_phase6.render(res)
