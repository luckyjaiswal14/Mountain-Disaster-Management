import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["latitude", "longitude", "rainfall", "soil_moisture", "slope", "elevation", "ndvi",
            "vegetation_loss", "built_up_change", "road_proximity", "seismic_activity",
            "human_disturbance_index", "historical_disaster_label", "risk_category", "data_source"]


@pytest.fixture(scope="module")
def outdir(tmp_path_factory):
    out = tmp_path_factory.mktemp("sample")
    subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_data.py"),
                    "--config", str(ROOT / "configs/region.yaml"), "--out", str(out)], check=True)
    return out


def test_schema_and_labels(outdir):
    df = pd.read_csv(outdir / "synthetic_panel.csv")
    assert set(REQUIRED) <= set(df.columns)
    assert df["data_source"].eq("synthetic").all()
    assert set(df.historical_disaster_label.unique()) == {0, 1}
    assert set(df.risk_category.unique()) <= {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert df[REQUIRED].isna().sum().sum() == 0


def test_filenames_prefixed(outdir):
    assert all(p.name.startswith("synthetic_") for p in outdir.glob("*.csv"))


def test_deterministic(tmp_path):
    for i in (1, 2):
        subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_data.py"),
                        "--config", str(ROOT / "configs/region.yaml"), "--out", str(tmp_path / str(i))], check=True)
    a = (tmp_path / "1/synthetic_panel.csv").read_bytes()
    b = (tmp_path / "2/synthetic_panel.csv").read_bytes()
    assert a == b


def test_bad_config_exits(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_sample_data.py"),
                        "--config", str(tmp_path / "nope.yaml"), "--out", str(tmp_path)])
    assert r.returncode != 0
