"""Phase 5 tests on a SYNTHETIC TEST FIXTURE: they check code paths and leakage guards, not model quality. No number here is a result."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import inventory  # noqa: E402
from src.evaluation import run_models  # noqa: E402
from src.models.ensemble import SoftVoting, Stacking, oof_matrix  # noqa: E402
from src.models.gradient_boosting import GBModel  # noqa: E402
from src.models.mlp import MLPModel  # noqa: E402
from src.models.random_forest import RFModel  # noqa: E402
from test_phase4_baselines import fixture_panel  # noqa: E402

FEATS = ["imerg_rain_3d", "imerg_rain_7d", "slope", "elevation"]


def small_cfg():
    c = copy.deepcopy(inventory.load_config())
    c["ml"]["rf"].update(n_estimators=20, grid={"max_depth": [3, None]})
    c["ml"]["gb"].update(n_estimators=20, grid={"max_depth": [2, 3]})
    c["ml"]["mlp"].update(max_epochs=3, patience=2)
    c["ml"]["inner_splits"] = 3
    c["baselines"]["cv"]["n_boot"] = 30
    c["baselines"]["environmental_features"] = ["rain_3d", "rain_7d", "slope", "elevation"]
    return c


def mk(df):
    y = df.label.to_numpy()
    return y


def test_rf_and_gb_fit_predict_importance_and_group_tuning():
    df = fixture_panel(30, 10); y = mk(df)
    rf = RFModel("RF", FEATS, 20, {"max_depth": [3, None]}).fit(df, y)
    gb = GBModel("GB", FEATS, 20, 0.1, 1.0, {"max_depth": [2, 3]}).fit(df, y)
    for m in (rf, gb):
        p = m.predict_proba(df)
        assert p.shape == (len(df),) and ((p >= 0) & (p <= 1)).all()
        assert set(m.importances().index) == set(FEATS)
    assert "max_depth" in rf.best_params_ and "max_depth" in gb.best_params_


def test_rf_handles_nan_via_in_pipeline_imputation():
    df = fixture_panel(20, 10); y = mk(df); df.loc[df.index[::7], "slope"] = np.nan
    assert np.isfinite(RFModel("RF", FEATS, 10, tune=False).fit(df, y).predict_proba(df)).all()


def test_mlp_architecture_early_stopping_block_validation_and_exploratory_flag():
    df = fixture_panel(30, 10); y = mk(df)
    m = MLPModel("MLP", FEATS, max_epochs=4, patience=2, min_train_positives=1000).fit(df, y)
    assert m.exploratory is True and m.used_validation_ and 1 <= m.epochs_run_ <= 4
    assert [l.__class__.__name__ for l in m.model.layers] == ["Dense", "BatchNormalization", "Dropout", "Dense", "Dropout", "Dense"]
    assert m.model.layers[0].units == 64 and m.model.layers[3].units == 32
    p = m.predict_proba(df); assert ((p >= 0) & (p <= 1)).all()
    assert MLPModel("MLP", FEATS, max_epochs=2, min_train_positives=5).fit(df, y).exploratory is False


class Spy:
    """Memorising model that records what it was fitted on and asked to predict (to prove meta-data is out-of-fold)."""
    log = []
    def __init__(self): self.fit_idx, self.pred_idx = set(), set(); Spy.log.append(self)
    def fit(self, df, y, sample_weight=None): self.fit_idx = set(df.point_id); self.map = dict(zip(df.point_id, y)); return self
    def predict_proba(self, df): self.pred_idx |= set(df.point_id); return np.array([self.map.get(i, 0.3) for i in df.point_id], float)


def test_stacking_and_voting_meta_data_is_out_of_fold_only():
    df = fixture_panel(30, 10); y = mk(df)
    Spy.log.clear()
    st = Stacking("S", {"a": Spy, "b": Spy}, inner_splits=3).fit(df, y)
    final = [s for s in Spy.log if s.fit_idx == set(df.point_id)]
    inner = [s for s in Spy.log if s not in final]
    assert inner and all(not (s.fit_idx & s.pred_idx) for s in inner)          # never predicted a row it was trained on
    assert all(not s.pred_idx for s in final)                                  # final members predict nothing during fit
    assert st.meta_rows_ > 0 and not st.meta_fallback_
    P, cov = oof_matrix({"a": Spy}, df, y, None, 3, 42)
    assert np.isfinite(P[cov]).all() and not np.isfinite(P[~cov]).any()
    # the memoriser's OOF output is the constant 0.3 (it never saw those rows), so a leak-free meta learner finds no signal in it
    assert np.allclose(P[cov], 0.3)


def test_soft_voting_weights_and_optional_mlp_substitution():
    df = fixture_panel(30, 10); y = mk(df)
    rf = lambda: RFModel("RF", FEATS, 10, tune=False)
    gb = lambda: GBModel("GB", FEATS, 10, 0.1, 1.0, tune=False)
    mlp = lambda: MLPModel("MLP", FEATS, max_epochs=2)
    from src.models.baselines import LogisticBaseline
    lr = lambda: LogisticBaseline("LR", FEATS)
    # too few positives for the MLP -> logistic regression takes its place
    sv = SoftVoting("sv", {"RF": rf, "GB": gb, "MLP": mlp}, optional=("MLP", 10_000), fallback=("LR", lr)).fit(df, y)
    assert sv.members_used_ == ["RF", "GB", "LR"] and sum(sv.weights_.values()) == pytest.approx(1.0, abs=0.02)
    sv2 = SoftVoting("sv", {"RF": rf, "GB": gb, "MLP": mlp}, optional=("MLP", 1), fallback=("LR", lr), weights="equal").fit(df, y)
    assert sv2.members_used_ == ["RF", "GB", "MLP"] and set(sv2.weights_.values()) == {0.333}
    p = sv2.predict_proba(df); assert ((p >= 0) & (p <= 1)).all()


def test_runner_end_to_end_on_fixture(tmp_path):
    df = fixture_panel(40, 12); cfg = small_cfg()
    res = run_models.run(df, cfg, tmp_path, ["spatial_block_cv", "leave_rudraprayag_out"])
    t = res["tables"]["spatial_block_cv"]
    assert {"RF", "GB", "MLP", "SoftVoting", "Stacking", "ID_KanungoSharma2014", "Road_only_LR"} <= set(t.index)
    assert t.n.nunique() == 1                                                  # identical test rows for every model
    assert any("MLP is EXPLORATORY" in n for n in res["notes"])                # fixture has < 150 training positives
    assert (tmp_path / "models_bootstrap_ci.csv").exists()
    assert "ensembles vs best single" in " ".join(res["bootstrap"].scheme.unique())


def test_save_models_writes_manifest(tmp_path):
    df = fixture_panel(30, 10); cfg = small_cfg()
    man = run_models.save_models(df, cfg, tmp_path)
    assert (tmp_path / "manifest.json").exists() and (tmp_path / "RF.joblib").exists() and "not saved" in man["files"]["MLP"]
