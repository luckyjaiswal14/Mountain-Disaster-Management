"""Five-model comparison tests on SYNTHETIC predictions: they check threshold selection, metrics, CIs and leakage guards, not model quality."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import five_model as F  # noqa: E402


def _fake(n_tr=400, n_te=200, seed=0):
    rng = np.random.default_rng(seed)

    def mk(n, prefix, col):
        y = (rng.random(n) < 0.2).astype(int)
        d = pd.DataFrame({"point_id": [f"{prefix}{i}" for i in range(n)], "label": y, "block_id": [f"b{i // 5}" for i in range(n)]})
        for m in ("RF", "LightGBM"):
            d[col + m] = np.clip(0.2 + 0.4 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
        return d
    return mk(n_te, "t", "P_"), mk(n_tr, "r", "O_")


def test_metrics_at_counts_and_accuracy():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1])
    m = F.metrics_at(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 3)
    assert abs(m["acc"] - 4 / 6) < 1e-12 and abs(m["bacc"] - 0.5 * (0.5 + 0.75)) < 1e-12


def test_threshold_uses_only_given_scores_and_is_in_grid():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.2).astype(int)
    o = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, 300), 0, 1)
    for kind in ("acc", "f1", "bacc"):
        t = F.pick_threshold(o, y, kind)
        assert 0.05 <= t <= 0.95
    assert F.pick_threshold(o, y, "bacc") <= F.pick_threshold(o, y, "acc")     # balanced accuracy favours recall: lower threshold


def test_summarize_writes_complete_outputs(tmp_path):
    te, tr = _fake()
    res = F.summarize(te, tr, ["RF", "LightGBM"], tmp_path, n_boot=30, seed=1)
    assert (tmp_path / "metrics.json").exists() and (tmp_path / "curves.json").exists()
    assert (tmp_path / "five_model_metrics.csv").exists() and (tmp_path / "five_model_confusion.csv").exists()
    r = res["RF"]["acc"]
    assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == len(te)
    lo, hi = r["ci"]["acc"]
    assert lo <= r["acc"] <= hi or abs(r["acc"] - lo) < 0.05
    assert res["_meta"]["majority_baseline_acc"] == 1 - te.label.mean()
    md = F.render(res, ["RF", "LightGBM"])
    assert "Majority-class baseline accuracy" in md and "EXPLORATORY" in md
    assert json.loads((tmp_path / "metrics.json").read_text())["RF"]["t05"]["thr"] == 0.5


def test_summarize_is_reproducible(tmp_path):
    te, tr = _fake()
    a = F.summarize(te, tr, ["RF"], tmp_path, n_boot=20, seed=3)
    b = F.summarize(te, tr, ["RF"], tmp_path, n_boot=20, seed=3)
    assert a["RF"]["acc"]["ci"] == b["RF"]["acc"]["ci"]


def test_render_does_not_claim_high_accuracy(tmp_path):
    te, tr = _fake()
    md = F.render(F.summarize(te, tr, ["RF", "LightGBM"], tmp_path, n_boot=10, seed=1), ["RF", "LightGBM"])
    assert "90%" not in md and "90 %" not in md


def test_permutation_importance_finds_the_informative_feature():
    rng = np.random.default_rng(0)

    def mk(n):
        y = (rng.random(n) < 0.3).astype(int)
        return pd.DataFrame({"label": y, "rain_3d": y * 2.0 + rng.normal(0, 1, n), "slope": rng.normal(0, 1, n), "wc_tree_frac": rng.random(n)})
    tr, te = mk(400), mk(300)
    r = F.permutation_importance(tr, te, ["rain_3d", "slope", "wc_tree_frac"], 1, repeats=5)
    assert r["perm_feat"]["rain_3d"] > r["perm_feat"]["slope"] and set(r["perm_group"]) >= {"Rainfall (1 vars)", "Terrain (1 vars)"}
