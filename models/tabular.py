"""M5 tabular models: RF and XGBoost behind one interface, with train-only preprocessing and calibration."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build(name, seed=0, pos_weight=1.0):
    if name == "rf":
        est = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
    elif name == "xgb":
        est = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=2, random_state=seed)
    else:
        raise ValueError(f"unknown model {name}")
    # imputer + scaler are fitted inside fit() => TRAIN ONLY (no leakage)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", est)])


class Calibrated:
    """Wrap a fitted pipeline; calibrator is fitted on a separate (validation) set."""

    def __init__(self, pipe, method="sigmoid"):
        self.pipe, self.method = pipe, method

    def fit_calibrator(self, X_val, y_val):
        s = self.pipe.predict_proba(X_val)[:, 1]
        if self.method == "isotonic":
            self.cal = IsotonicRegression(out_of_bounds="clip").fit(s, y_val)
        else:
            self.cal = LogisticRegression().fit(np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6))).reshape(-1, 1), y_val)
        return self

    def predict_proba(self, X):
        s = self.pipe.predict_proba(X)[:, 1]
        if self.method == "isotonic":
            return self.cal.predict(s)
        z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return self.cal.predict_proba(z)[:, 1]
