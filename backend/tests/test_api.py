import os, sys, tempfile
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "outputs/models/synthetic_sample/manifest.json").exists() or not (ROOT / "data/sample/synthetic_cells.csv").exists(),
                                reason="needs sample data and trained artifacts")


@pytest.fixture(scope="module")
def client():
    os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "fs.db")
    from fastapi.testclient import TestClient
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_health_and_labels(client):
    h = client.get("/health").json()
    assert h["data_mode"] == "synthetic" and "SYNTHETIC" in h["banner"].upper() and h["n_cells"] > 1000


def test_summary_and_map(client):
    s = client.get("/summary").json()
    assert sum(s["distribution"].values()) == s["monitored_cells"] and s["data_mode"] == "synthetic"
    m = client.get("/risk-map").json()
    assert len(m["cells"]) == s["monitored_cells"] and {c["category"] for c in m["cells"]} <= {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def test_predict_ok_and_out_of_domain(client):
    c = client.get("/risk-map").json()["cells"][0]
    r = client.post("/predict", json={"latitude": c["latitude"], "longitude": c["longitude"]})
    assert r.status_code == 200 and 0 <= r.json()["score_0_100"] <= 100 and r.json()["data_mode"] == "synthetic"
    assert r.json()["score_0_100"] == pytest.approx(c["score"], abs=0.3)
    assert client.post("/predict", json={"latitude": 12.0, "longitude": 77.0}).status_code == 422
    assert client.post("/predict", json={"latitude": 200, "longitude": 77.0}).status_code == 422
    assert client.post("/predict", json={"latitude": c["latitude"], "longitude": c["longitude"], "date": "1999-01-01"}).status_code == 422


def test_alert_thresholds_change_alerts_without_retraining(client):
    client.put("/alerts/config", json={"advisory": 90, "warning": 95, "emergency": 99})
    lo = client.post("/alerts/evaluate").json()["n_cells_over_advisory"]
    client.put("/alerts/config", json={"advisory": 10, "warning": 50, "emergency": 75})
    ev = client.post("/alerts/evaluate").json()
    assert ev["n_cells_over_advisory"] > lo and ev["n_alerts"] > 0
    a = client.get("/alerts").json()["alerts"]
    assert a and all(x["status"] == "SIMULATED" for x in a)
    assert client.put("/alerts/config", json={"advisory": 80, "warning": 50, "emergency": 75}).status_code == 422


def test_metrics_and_history(client):
    assert "manifest_metrics" in client.get("/metrics").json()
    assert len(client.get("/history/rainfall").json()["monthly_rain_mm"]) >= 12
    assert client.get("/history/indicators").json()["time_series_available"] is False
