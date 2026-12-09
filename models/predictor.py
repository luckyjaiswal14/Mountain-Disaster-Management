"""Serving-side predictor: loads saved artifacts only. Never trains."""
import json
from pathlib import Path
import joblib
import numpy as np
from models.hybrid import Platt, categorize, top_drivers, xgb_contributions


class HybridPredictor:
    def __init__(self, d):
        d = Path(d)
        self.manifest = json.loads((d / "manifest.json").read_text())
        self.cols = self.manifest["feature_columns"]
        self.rf = joblib.load(d / "rf.joblib"); self.xgb = joblib.load(d / "xgb.joblib")
        fz = json.loads((d / "fusion.json").read_text())
        self.cal = {k: Platt.from_state(v) for k, v in fz["calibrators"].items()}
        self.weights = np.array(fz["weights"]); self.members = fz["members"]; self.thr = fz["category_thresholds"]
        sc = np.load(d / "lstm_scaler.npz"); self.seq_mean, self.seq_std = sc["mean"], sc["std"]
        import tensorflow as tf
        self.lstm = tf.keras.models.load_model(d / "lstm.keras"); self.cnn = tf.keras.models.load_model(d / "cnn.keras")

    def member_probs(self, X, seq, patches):
        raw = {"rf": self.rf.predict_proba(X[self.cols])[:, 1], "xgb": self.xgb.predict_proba(X[self.cols])[:, 1],
               "lstm": self.lstm.predict((seq - self.seq_mean) / self.seq_std, verbose=0).ravel(),
               "cnn": self.cnn.predict(patches.astype("float32") / 255.0, verbose=0).ravel()}
        return np.column_stack([self.cal[k](raw[k]) for k in self.members])

    def predict(self, X, seq, patches, explain=True):
        """X: DataFrame with feature columns; returns list of dicts."""
        P = self.member_probs(X, seq, patches)
        s = P @ self.weights
        cats = categorize(s, self.thr)
        contrib = xgb_contributions(self.xgb, X[self.cols]) if explain else None
        out = []
        for i in range(len(X)):
            out.append({"score_0_100": round(float(s[i]) * 100, 1), "category": str(cats[i]),
                        "member_probabilities": dict(zip(self.members, map(float, P[i]))),
                        "drivers": top_drivers(contrib[i], self.cols, X[self.cols].iloc[i].to_numpy()) if explain else [],
                        "data_mode": self.manifest["data_mode"], "score_semantics": self.manifest["score_semantics"]})
        return out
