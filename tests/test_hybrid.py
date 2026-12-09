import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from models.deep import make_sequences
from models.hybrid import categorize, tune_weights, category_thresholds


def test_sequences_window_alignment():
    rain = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=40), "rain_mm": np.arange(40, dtype=float)})
    panel = pd.DataFrame({"date": ["2020-02-05"], "soil_moisture": [.2], "vegetation_loss": [.1], "human_disturbance_index": [.3]})
    X = make_sequences(panel, rain, 5)
    # 2020-02-05 is day index 35; window = days 31..35
    assert np.allclose(np.expm1(X[0, :, 0]), [31, 32, 33, 34, 35], atol=1e-3)
    with pytest.raises(ValueError):
        make_sequences(panel.assign(date="2021-01-01"), rain, 5)


def test_sequences_no_future_rain():
    rain = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=10), "rain_mm": [0.0] * 5 + [99.0] * 5})
    panel = pd.DataFrame({"date": ["2020-01-03"], "soil_moisture": [0], "vegetation_loss": [0], "human_disturbance_index": [0]})
    assert np.expm1(make_sequences(panel, rain, 3)[0, :, 0]).max() == 0


def test_categories_and_weights():
    s = np.linspace(0, 1, 1000); thr = category_thresholds(s)
    c = categorize(s, thr)
    assert (c == "CRITICAL").mean() == pytest.approx(0.02, abs=0.01) and c[0] == "LOW" and c[-1] == "CRITICAL"
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 400)
    P = np.column_stack([y * 0.6 + rng.random(400) * 0.4, rng.random(400)])
    w, _ = tune_weights(P, y); assert w[0] > w[1] and w.sum() == pytest.approx(1)
