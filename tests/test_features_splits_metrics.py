import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from feature_engineering import features as F
from training.splits import make_split, check_no_leakage, block_ids
from evaluation.metrics import prior_shift, ece


def test_ndvi_and_losses():
    assert F.ndvi(0.5, 0.1) == pytest.approx(0.6667, abs=1e-3)
    assert F.vegetation_loss(0.8, 0.8) == 0 and F.vegetation_loss(0.4, 0.8) == 0
    assert F.vegetation_loss(0.8, 0.4) == pytest.approx(0.5, abs=1e-5)
    assert F.built_up_change(0.2, 0.1) == 0


def test_rain_windows_lag():
    s = pd.Series([1.0] * 10, index=pd.date_range("2020-01-01", periods=10))
    assert F.rainfall_windows(s, (3,)).iloc[5, 0] == 3
    assert F.rainfall_windows(s, (3,), lag=1).iloc[5, 0] == 3 and np.isnan(F.rainfall_windows(s, (3,), lag=1).iloc[0, 0])


def test_hdi_range():
    v = F.human_disturbance_index([0, 5, 50], [0, .5, 1], [0, .5, 1])
    assert (v >= 0).all() and (v <= 1).all() and v[0] < v[2]


def test_no_forbidden_features():
    assert not any(set(v) & F.FORBIDDEN_AS_FEATURES for v in F.FEATURE_SETS.values())


@pytest.fixture(scope="module")
def panel():
    import subprocess, tempfile
    d = tempfile.mkdtemp()
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_data.py"), "--out", d, "--config", str(ROOT / "configs/region.yaml")], check=True)
    return pd.read_csv(Path(d) / "synthetic_panel.csv")


@pytest.mark.parametrize("mode", ["time", "space", "strict"])
def test_splits_leak_free(panel, mode):
    sp = make_split(panel, mode)
    assert check_no_leakage(panel, sp, mode)
    assert all(len(v) > 0 for v in sp.values())


def test_leak_detector_catches_shared_block(panel):
    sp = make_split(panel, "space")
    sp["test"] = np.concatenate([sp["test"], sp["train"][:50]])
    with pytest.raises(AssertionError):
        check_no_leakage(panel, sp, "space")


def test_prior_shift_direction():
    p = prior_shift(np.array([0.5]), 0.5, 0.01)
    assert p[0] == pytest.approx(0.01, abs=1e-6)
