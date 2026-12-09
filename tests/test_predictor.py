import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
ART = ROOT / "outputs/models/synthetic_sample"; DATA = ROOT / "data/sample"
pytestmark = pytest.mark.skipif(not (ART / "manifest.json").exists() or not (DATA / "synthetic_panel.csv").exists(),
                                reason="run make_sample_data.py and train_hybrid.py first")


def test_roundtrip_and_contract():
    from models.predictor import HybridPredictor
    from models.deep import make_sequences
    pr = HybridPredictor(ART)
    df = pd.read_csv(DATA / "synthetic_panel.csv").sample(20, random_state=1).reset_index(drop=True)
    rain = pd.read_csv(DATA / "synthetic_daily_rain.csv"); pz = np.load(DATA / "synthetic_patches.npz")
    cid = {c: i for i, c in enumerate(pz["cell_id"])}
    seq = make_sequences(df, rain); pat = pz["patches"][[cid[c] for c in df.cell_id]]
    a, b = pr.predict(df, seq, pat), pr.predict(df, seq, pat)
    # repeated calls agree to float tolerance (oneDNN can introduce tiny numeric differences)
    assert [r['score_0_100'] for r in a] == pytest.approx([r['score_0_100'] for r in b], abs=0.2)
    P = pr.member_probs(df, seq, pat)
    for i, r in enumerate(a):
        assert 0 <= r["score_0_100"] <= 100 and r["category"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert r["score_0_100"] == pytest.approx(100 * float(P[i] @ pr.weights), abs=0.06)
        assert r["data_mode"] == "synthetic"
        assert all("cause" not in d["text"].lower() for d in r["drivers"])
