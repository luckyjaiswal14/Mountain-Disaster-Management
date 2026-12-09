"""M9: calibrated fusion, risk categories, explainability, persistence."""
import itertools, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

BANDS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
_lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


class Platt:
    """Sigmoid calibrator on the logit of a raw score; fit on VALIDATION data only."""
    def fit(self, s, y): self.m = LogisticRegression().fit(_lg(np.asarray(s)).reshape(-1, 1), y); return self
    def __call__(self, s): return self.m.predict_proba(_lg(np.asarray(s)).reshape(-1, 1))[:, 1]
    def state(self): return {"coef": float(self.m.coef_[0, 0]), "intercept": float(self.m.intercept_[0])}
    @classmethod
    def from_state(cls, st):
        o = cls(); o.m = LogisticRegression(); o.m.classes_ = np.array([0, 1])
        o.m.coef_ = np.array([[st["coef"]]]); o.m.intercept_ = np.array([st["intercept"]]); return o


def tune_weights(P, y, step=0.1):
    """Grid-search simplex weights maximising PR-AUC on validation. P: (n, k) calibrated probabilities.
    Caveat: tuned on a small validation set, so prefer equal weights unless the gain is clear."""
    k, best, bw = P.shape[1], -1, None
    grid = np.arange(0, 1 + 1e-9, step)
    for w in itertools.product(grid, repeat=k - 1):
        if sum(w) > 1 + 1e-9: continue
        w = np.array(list(w) + [1 - sum(w)])
        s = average_precision_score(y, P @ w)
        if s > best: best, bw = s, w
    return bw, best


def category_thresholds(score_val, budget=(0.70, 0.90, 0.98)):
    """Quantile cut-points on VALIDATION scores: top 2% CRITICAL, next 8% HIGH, next 20% MEDIUM, rest LOW.
    The budget is an alert-capacity choice, not an estimated risk level."""
    return [float(np.quantile(score_val, q)) for q in budget]


def categorize(score, thr):
    return np.array(BANDS)[np.searchsorted(thr, score, side="right")]


def xgb_contributions(pipe, X):
    """Per-row TreeSHAP values from XGBoost's built-in pred_contribs (same quantity as shap.TreeExplainer).
    Returned in log-odds of the UNCALIBRATED model; features are the post-scaling inputs, same order as X columns."""
    Z = pipe[:-1].transform(X)
    import xgboost as xgb
    b = pipe[-1].get_booster()
    c = b.predict(xgb.DMatrix(Z, feature_names=None), pred_contribs=True)
    return c[:, :-1]


PHRASES = {
    "rainfall": "high recent daily rainfall", "rain_3d": "high 3-day cumulative rainfall",
    "rain_7d": "high 7-day cumulative rainfall", "rain_15d": "high 15-day cumulative rainfall",
    "rain_30d": "high 30-day cumulative rainfall", "soil_moisture": "high soil moisture",
    "slope": "steep slope", "elevation": "elevation", "ndvi": "low vegetation index",
    "vegetation_loss": "vegetation loss", "built_up_change": "increasing built-up area",
    "road_proximity": "closeness to roads", "seismic_activity": "recent seismic activity",
    "human_disturbance_index": "high human disturbance",
}


def top_drivers(contrib_row, cols, raw_row, k=4):
    """Associative wording only: factors that pushed THIS model's score up. Not causal claims."""
    idx = np.argsort(-contrib_row)[:k]
    return [{"feature": cols[i], "contribution": float(contrib_row[i]), "value": float(raw_row[i]),
             "text": f"{PHRASES.get(cols[i], cols[i])} (associated with higher modelled risk)"}
            for i in idx if contrib_row[i] > 0]
