"""Phase 4 tests. The panel below is a SYNTHETIC TEST FIXTURE that only exercises code paths; no number from it is a result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import inventory  # noqa: E402
from src.evaluation import metrics as M, run_baselines, spatial_validation as V  # noqa: E402
from src.models.rainfall_threshold import AntecedentRule, IDThreshold, exceedance_ratio, threshold_mm_per_h  # noqa: E402

CFG = inventory.load_config()


def fixture_panel(n_blocks=40, per=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_blocks):
        for k in range(per):
            y = int(k < 3)
            rows.append(dict(point_id=f"p{b}_{k}", label=y, block_id=f"b{b}", year=2010 + (b % 8), date=f"{2010 + b % 8}-07-{1 + k:02d}",
                             in_rudraprayag=b < 8, road_dist_km=rng.exponential(1 + 2 * (1 - y)), elevation=rng.normal(1500, 300),
                             slope=rng.normal(25 + 5 * y, 5), **{f"imerg_rain_{d}d": rng.gamma(2, 6 * d ** 0.6 * (1 + y)) for d in (1, 3, 7, 15, 30)},
                             imerg_antecedent_3_29d=rng.gamma(2, 20), imerg_api_k09=rng.gamma(2, 10)))
    return pd.DataFrame(rows)


def test_threshold_formula_and_ratio_hand_values():
    assert threshold_mm_per_h(24, 1.82, 0.23) == pytest.approx(0.8762, abs=1e-3)       # ~0.87 mm/h, as quoted in the paper abstract
    df = pd.DataFrame({"imerg_rain_1d": [24 * 0.87624], "imerg_rain_3d": [0.0], "imerg_rain_7d": [0.0]})
    r = exceedance_ratio(df, "imerg", (1, 3, 7), 1.82, 0.23)
    assert r.ratio_1d[0] == pytest.approx(1.0, abs=1e-3) and r.ratio_3d[0] == 0
    m = IDThreshold("ks", 1.82, 0.23, "imerg", (1, 3, 7))
    assert m.score(df)[0] == pytest.approx(1.0, abs=1e-3)


def test_threshold_nan_rain_gives_nan_not_alert():
    df = pd.DataFrame({"imerg_rain_1d": [np.nan], "imerg_rain_3d": [5.0], "imerg_rain_7d": [5.0]})
    assert np.isnan(IDThreshold("ks", 1.82, 0.23, "imerg").score(df)[0])


def test_antecedent_rule_modes():
    r_and, r_or = AntecedentRule(mode="and"), AntecedentRule(mode="or")
    a10, a20 = np.array([60.0, 60.0, 10.0]), np.array([200.0, 100.0, 10.0])
    assert r_and.alert(a10, a20).tolist() == [True, False, False] and r_or.alert(a10, a20).tolist() == [True, True, False]


def test_metrics_hand_values():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0]); s = np.array([.9, .8, .1, .7, .2, .3, .1, .2, .1, .0])
    assert M.recall_at_alert_rate(y, s, 0.2) == pytest.approx(0.5)             # top 2 rows: one of two positives
    assert M.precision_recall_f1(y, s >= 0.7)[:2] == (pytest.approx(2 / 3), 1.0)
    assert np.isnan(M.pr_auc(np.zeros(5), np.arange(5.0)))                      # single class -> NaN, not 0


def test_splits_do_not_share_blocks_or_years():
    df = fixture_panel()
    for tr, te in V.spatial_block_cv(df, 5):
        assert not set(df.block_id.iloc[tr]) & set(df.block_id.iloc[te])
    for tr, te in V.leave_one_year_out(df):
        assert not set(df.year.iloc[tr]) & set(df.year.iloc[te])
    (tr, te), = V.leave_rudraprayag_out(df)
    assert df.in_rudraprayag.iloc[te].all() and not df.in_rudraprayag.iloc[tr].any()


def test_bootstrap_paired_difference_flags_noise_and_signal():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(60), 10); y = (rng.random(600) < 0.25).astype(int)
    good = y + rng.normal(0, 0.5, 600); noise_a, noise_b = rng.normal(size=600), rng.normal(size=600)
    t = M.block_bootstrap(y, {"ref": noise_a, "other": noise_b, "good": good}, g, "pr_auc", "ref", n_boot=200)
    p = t[t.vs != ""].set_index("model")
    assert bool(p.loc["other", "no_demonstrated_improvement"]) is True and bool(p.loc["good", "no_demonstrated_improvement"]) is False


def test_runner_end_to_end_same_rows_and_exploratory_flag(tmp_path):
    df = fixture_panel()
    cfg = inventory.load_config()
    cfg["baselines"]["cv"]["n_boot"] = 50
    cfg["baselines"]["environmental_features"] = ["rain_3d", "rain_7d", "rain_30d", "antecedent_3_29d", "api_k09", "elevation", "slope"]
    res = run_baselines.run(df, cfg, tmp_path)
    for s in ("spatial_block_cv", "leave_one_year_out", "leave_rudraprayag_out"):
        t = res["tables"][s]
        assert t.n.nunique() == 1 and t.n_pos.nunique() == 1                       # every model scored on identical rows
        assert {"ID_KanungoSharma2014", "ID_SahaBera2024", "Road_only_LR", "Environmental_LR"} <= set(t.index)
    assert any("EXPLORATORY" in n for n in res["notes"] if "leave_rudraprayag_out" in n)   # 24 test positives < 30
    assert (tmp_path / "baseline_bootstrap_ci.csv").exists()
    assert "Units not verified" in run_baselines.render(res, cfg)


def test_missing_columns_fail_loudly(tmp_path):
    with pytest.raises(SystemExit):
        run_baselines.run(pd.DataFrame({"label": [0, 1]}), CFG, tmp_path)
