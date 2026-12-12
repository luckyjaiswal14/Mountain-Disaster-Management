"""Data access for the dashboard. Reads files produced by phases 1-6 and reports clearly when they are absent.
Never creates, simulates or fills in results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# (label, files whose presence means the step has run, command)
STEPS = [
    ("Phase 1: inventory + audit + gate", ["data/inventory/inventory_deduplicated.csv", "reports/results/data_audit.md"], "python main.py phase1"),
    ("Phase 2: event points", ["data/processed/events_garhwal.csv"], "python main.py phase2"),
    ("Phase 3: panel (negatives, leakage report)", ["data/processed/panel_points.csv", "reports/results/phase3_leakage_report.md"], "python main.py phase3"),
    ("Phase 3b: merged real features", ["data/processed/panel_features.csv"], "run the exports in docs/RUN_CHECKLIST.md, then python main.py phase3"),
    ("Phase 4: baselines", ["reports/results/phase4_baselines.md"], "python main.py phase4"),
    ("Phase 5: ML / MLP / ensembles", ["reports/results/phase5_models.md"], "python main.py phase5 --quick"),
    ("Phase 5c: 70/30 grouped hold-out", ["reports/results/holdout_70_30.md", "reports/tables/holdout_70_30_metrics.csv"], "python main.py holdout --leaky-compare"),
    ("Phase 5b: saved models (for the demo page)", ["models/manifest.json"], "python main.py phase5 --save"),
    ("Phase 6: figures, interpretability, bias", ["reports/results/phase6_report.md"], "python main.py phase6"),
]


def status(root: Path) -> pd.DataFrame:
    rows = []
    for label, files, cmd in STEPS:
        present = all((root / f).exists() for f in files)
        rows.append({"step": label, "status": "done" if present else "not run yet", "how": "" if present else cmd})
    return pd.DataFrame(rows)


def read_csv(root: Path, rel: str, **kw) -> pd.DataFrame | None:
    p = root / rel
    return pd.read_csv(p, **kw) if p.exists() else None


def read_text(root: Path, rel: str) -> str | None:
    p = root / rel
    return p.read_text(encoding="utf-8") if p.exists() else None


def tables(root: Path, pattern: str) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted((root / "reports/tables").glob(pattern))}


def figures(root: Path, pattern: str = "*.png") -> list[Path]:
    return sorted((root / "reports/figures").glob(pattern))


def load_manifest(root: Path) -> dict | None:
    p = root / "models/manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_models(root: Path):
    """Return ({name: model}, error). Models were saved by `python main.py phase5 --save` (full-panel fits for demos, not evaluation)."""
    man = load_manifest(root)
    if man is None:
        return {}, "No saved models: run `python main.py phase5 --save` after the real panel exists."
    code_root = str(Path(__file__).resolve().parents[1])     # unpickling needs src.models importable
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    import joblib
    out = {}
    try:
        for name in ("RF", "GB", "Environmental_LR"):
            f = root / "models" / f"{name}.joblib"
            if f.exists():
                out[name] = joblib.load(f)
    except Exception as e:  # noqa: BLE001  (e.g. scikit-learn version mismatch)
        return {}, f"Saved models could not be loaded ({type(e).__name__}: {e}). Re-run `python main.py phase5 --save` in this environment."
    return out, None if out else "manifest exists but no model files were found"


# widgets shown on the demo page: (label, substring that identifies the feature column, help text)
DEMO_INPUTS = [
    ("3-day rainfall (mm)", "rain_3d", "cumulative, ending on the event day"),
    ("Antecedent rainfall (mm)", "antecedent_3_29d", "days t-3 to t-29"),
    ("Slope (degrees)", "slope", ""),
    ("Elevation (m)", "elevation", ""),
    ("Road distance (km)", "road_dist_km", "only used by the *_plus_anthro models"),
    ("NDVI (window mean)", "modis_ndvi", "composite ending 30 days earlier"),
]


def match_feature(features: list[str], key: str) -> str | None:
    exact = [f for f in features if f == key or f.endswith("_" + key)]
    if exact:
        return exact[0]
    part = [f for f in features if key in f and "anomaly" not in f]
    return part[0] if part else None


def occlusion_effects(model, row: pd.DataFrame, reference: pd.Series, features: list[str]) -> pd.Series:
    """Change in model output when each feature is replaced by its panel median ('what is this value adding?').
    One-at-a-time sensitivity, NOT SHAP and NOT causal."""
    base = float(model.predict_proba(row)[0])
    out = {}
    for f in features:
        if f in reference.index and np.isfinite(reference[f]):
            r = row.copy(); r[f] = reference[f]
            out[f] = base - float(model.predict_proba(r)[0])
    return pd.Series(out).sort_values(key=np.abs, ascending=False)
