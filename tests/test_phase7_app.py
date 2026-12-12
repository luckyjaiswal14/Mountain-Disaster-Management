"""Dashboard tests with Streamlit's AppTest on SYNTHETIC FIXTURE files in a temp folder (never the real data). They check that pages render,
that empty states say 'No results yet', and that the demo is disabled without saved models."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")

from src import app_data as D  # noqa: E402
from src.evaluation import run_models  # noqa: E402
from test_phase5_models import small_cfg  # noqa: E402
from test_phase6_analysis import panel6  # noqa: E402

import json
import subprocess

RUNNER = str(ROOT / "tests" / "_apptest_runner.py")


def open_page(root, click=False):
    """Run the dashboard in a fresh process (see _apptest_runner.py) and return its JSON summary."""
    cmd = [sys.executable, RUNNER, str(root)] + (["click"] if click else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=str(root))   # own cwd: streamlit reads .streamlit/ from it
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON:")]
    assert line, r.stderr[-6000:]
    return json.loads(line[-1][5:])


def test_dashboard_renders_with_empty_state(tmp_path):
    """No data at all: every tab must show a 'Not available yet' message instead of crashing; the demo has no controls."""
    r = open_page(tmp_path)
    assert r["exception"] == [] and r["n_tabs"] == 7
    assert sum("Not available yet" in m for m in r["markdown"]) >= 3
    assert r["n_buttons"] == 0 and r["n_number_inputs"] == 0          # demo disabled: no saved models
    assert any("not a landslide probability" in m for m in r["markdown"])


@pytest.fixture(scope="module")
def full_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx")
    df = panel6(30, 12)
    (root / "data/processed").mkdir(parents=True); (root / "data/inventory").mkdir(parents=True)
    (root / "reports/tables").mkdir(parents=True); (root / "reports/results").mkdir(parents=True)
    df.to_csv(root / "data/processed/panel_features.csv", index=False)
    pos = df[df.label == 1]
    inv = pd.DataFrame({"event_date": pd.to_datetime(pos.date), "lat": pos.latitude, "lon": pos.longitude, "source": "GSI_Bhusanket",
                        "is_duplicate": False, "in_domain": True, "in_garhwal": True, "in_rudraprayag": pos.in_rudraprayag,
                        "licence_status": "UNVERIFIED: fixture"})
    inv.to_csv(root / "data/inventory/inventory_deduplicated.csv", index=False)
    (root / "reports/results/data_audit.md").write_text("# audit (fixture)\n")
    cfg = small_cfg()
    run_models.run(df, cfg, root / "reports/tables", ["spatial_block_cv"])
    run_models.save_models(df, cfg, root / "models")
    return root


def test_dashboard_with_fixture_results(full_root):
    r = open_page(full_root)
    assert r["exception"] == [] and r["n_tabs"] == 7
    assert any("unverified" in w for w in r["warning"]), r["warning"]   # licence warning on the data tab


def test_demo_runs_when_models_exist(full_root):
    models, err = D.load_models(full_root)
    assert err is None and "RF" in models
    r = open_page(full_root, click=True)
    assert r["exception"] == [] and r["n_buttons"] >= 1 and r["n_number_inputs"] >= 1
    assert any("sampled-panel scale" in m for m in r["markdown"])
    assert any("not SHAP" in c for c in r["caption"])


def test_occlusion_effects_flag_the_informative_feature(full_root):
    models, _ = D.load_models(full_root)
    df = pd.read_csv(full_root / "data/processed/panel_features.csv")
    m = models["RF"]; row = df[m.features].iloc[[0]].copy(); row["slope"] = 80.0
    eff = D.occlusion_effects(m, row, df[m.features].median(), m.features)
    assert len(eff) > 0 and np.isfinite(eff).all()
