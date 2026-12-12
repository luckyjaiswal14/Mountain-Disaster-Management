# Early Disaster Prediction System for Mountain Regions Using Anthropogenic and Environmental Indicators

Landslide occurrence modelling for Garhwal / Rudraprayag (Uttarakhand) from rainfall, terrain, land cover and road indicators.
Two parts live in this folder; see [docs/INDEX.md](docs/INDEX.md) for the map.

1. **Real-data pipeline (main track)**: `main.py phase1` ... `phase6`, `holdout`, `fivemodel` (code in `src/`, Earth Engine exports in `gee/`), dashboard in `app/` (Phase 7).
2. **Legacy synthetic demo**: FastAPI + React dashboard on generated data (`backend/ frontend/ models/ training/ ...`). Kept for the viva walk-through only.

> **Data honesty.** Nothing in the legacy demo is a finding: its labels come from a formula, and the UI shows a SAMPLE MODE banner. Real results exist only
> for what you have run yourself; check `reports/results/` for what has actually been produced. The model score is a **relative risk index**, not a
> probability, because negatives are sampled. Do not put any number in a paper that is not from your own real run (docs/PAPER_CLAIMS_TO_REVISE.md).

## Quickstart (macOS / Linux, Python 3.12 recommended)
```
cd mountain-disaster-prediction
python3.12 -m venv .venv
source .venv/bin/activate                 # repeat in EVERY new terminal (prompt shows "(.venv)")
python -m pip install -r requirements.txt
python -m pytest -q tests                 # all should pass or skip (some skip without optional packages)
```
- Always use `python -m pip` and `python -m pytest` so the venv's Python is used.
- **SSL error `CERTIFICATE_VERIFY_FAILED` on macOS** with a python.org Python: run `/Applications/Python 3.12/Install Certificates.command` once (standard fix; the exact folder name depends on your version).
- Optional extras (Keras MLP, TensorFlow demo, pyosmium for the offline OSM route): `python -m pip install -r requirements-optional.txt`. On macOS install `tensorflow`, not `tensorflow-cpu`.

## Current results (EXPLORATORY; details and sources in [docs/RESULTS_TEMPLATE.md](docs/RESULTS_TEMPLATE.md))
Grouped 70/30 hold-out (789 test rows, 138 events, test blocks disjoint from training). Majority-class baseline accuracy **0.825**. Best hold-out accuracy **0.876 (LightGBM)** at a threshold chosen on training data only,
with recall 0.40; PR-AUC of the five headline models 0.57 to 0.65 (chance 0.17) with overlapping intervals, so no winner is claimed. Probabilities describe a sampled panel (about 1:5), not real-world risk.
No accuracy near 90 %, lead time or operational skill is claimed anywhere in this project.

## Verify the installation (what to expect)
```
python -m pytest -q tests                 # expect: 88 passed, 6 skipped (legacy API tests skip without the synthetic demo artifacts) in the cloud run; about 2-4 minutes
python main.py holdout                    # needs data/processed/panel_features.csv; writes reports/results/holdout_70_30.md
python main.py fivemodel                  # about 5-15 minutes; prints 'Five-model comparison ... Majority-class baseline accuracy: 0.825'
streamlit run app/streamlit_app.py        # opens http://localhost:8501 with 7 tabs; the Overview tab shows the five-model cards
```
Numbers from your own run may differ from the reference results in the third decimal (library versions); the structure (0.825 baseline, ~0.87 best accuracy, PR-AUC 0.57 to 0.65) should hold.

## Run the real pipeline
The ordered steps with expected outputs are in **[docs/RUN_CHECKLIST.md](docs/RUN_CHECKLIST.md)**. In short:
```
python scripts/fetch_boundaries.py        # district polygons (geoBoundaries, ODbL)
python scripts/fetch_coolr.py             # NASA COOLR/GLC catalogue via its ArcGIS service -> data/raw/nasa_glc.csv
python main.py phase1                     # inventory, audit, decision gate -> reports/results/
python main.py phase2 && python main.py phase3
python scripts/osm_pbf_to_json.py data/external/osm/central-zone-261210.osm.pbf --points data/processed/gee_points_panel.csv   # OSM roads, offline route (docs/OSM_OFFLINE.md; Central-zone extract). Alternative: scripts/fetch_osm.py
earthengine authenticate                  # once, in your browser; then gee/10, 11, 12 scripts (see checklist).
                                          # If the panel is re-built, cancel old tasks and re-submit; phase3 warns about stale exports
python main.py phase3 && python main.py phase4 && python main.py phase5 --quick && python main.py phase6
python main.py holdout --leaky-compare    # 70/30 GROUPED hold-out (test blocks disjoint from training) -> reports/results/holdout_70_30.md; docs/HOLDOUT_70_30.md
python main.py fivemodel                  # RF / XGBoost / MLP / LightGBM / ExtraTrees on that split -> reports/five_model/, reports/results/five_model_holdout.md; docs/FIVE_MODEL.md
streamlit run app/streamlit_app.py        # Phase 7 dashboard (reads reports/results/)
```
70/30 hold-out: [docs/HOLDOUT_70_30.md], five-model comparison: [docs/FIVE_MODEL.md]; hold-out(docs/HOLDOUT_70_30.md) (grouped on 10 km blocks, not random rows, to avoid spatial leakage); results with sources: [docs/RESULTS_TEMPLATE.md](docs/RESULTS_TEMPLATE.md).
Phase docs: [PHASE1](docs/PHASE1.md) [PHASE2](docs/PHASE2.md) [PHASE3](docs/PHASE3.md) [PHASE4](docs/PHASE4.md) [PHASE5](docs/PHASE5.md) [PHASE6](docs/PHASE6.md);
data sources and licences: [docs/REAL_DATA.md](docs/REAL_DATA.md); paper skeleton: [docs/METHODOLOGY.md](docs/METHODOLOGY.md);
what the paper/report/PPT must change: [docs/PAPER_CLAIMS_TO_REVISE.md](docs/PAPER_CLAIMS_TO_REVISE.md).

Older real-data track (Rudraprayag-only 1 km grid, `data_real/`, `scripts/build_real_panel.py`, `training/run_real.py`, `gee/01_*.py`, `gee/02_*.py`, `configs/real_data.yaml`)
is kept but superseded by the Phase 1-7 pipeline above; do not mix the two.

---
# Legacy synthetic demo
Python 3.10+ and Node 18+ (frontend). Synthetic files under `data/sample/` are test fixtures only.
```
cd frontend && npm install && cd ..
```

## Demo workflow (all on synthetic data)
```
python scripts/make_sample_data.py --out data/sample      # 1. synthetic cells, panel, daily rain, patches
python training/run_ablation.py                            # 2. RF/XGB ablation B0-B4 -> outputs/sample_runs/ablation_report.md
python training/train_hybrid.py                            # 3. LSTM, CNN, fusion, categories; saves outputs/models/synthetic_sample/
python -m pytest -q tests backend/tests                    # 4. tests (17 + 5)
uvicorn backend.app.main:app --port 8000                   # 5. API (loads saved models; never trains)
cd frontend && npm run dev                                 # 6. dashboard at http://localhost:5173
```
Walk-through for a viva: Home (distribution, alerts) -> Risk map (click a marker for drivers) -> Predict (click the map or enter coordinates; outside the region is rejected) -> Model performance (PR-AUC with intervals, confusion matrix, paired comparisons) -> Alerts (change thresholds, re-evaluate, no retraining) -> History.

Frontend tests (`cd frontend && npm test`) need the API running; they check the banner and the non-map pages. Map pages were not visually verified in a browser by the assistant.

If `npm install` fails with a symlink error (some synced or network folders), copy `frontend/` to a normal local folder first.

## API
`/health /dates /summary /risk-map /cells/{id} /predict /metrics /alerts /alerts/config /alerts/evaluate /history/rainfall /history/indicators`. Every response includes `data_mode` and `score_semantics`. Interactive docs at http://localhost:8000/docs.

## Layout
Main track: `src/ gee/ app/ configs/ scripts/ reports/ (five_model/, results/, tables/, figures/) data/ docs/ tests/ main.py`. Final paper and report files: `deliverables/`. Legacy demo: `backend/ frontend/ models/ training/ evaluation/ feature_engineering/ data_real/ outputs/`. Empty placeholders: `preprocessing/ dashboard/ notebooks/`. Full map: docs/INDEX.md.

## Known limitations
- Saved synthetic models in `outputs/models/synthetic_sample/` were pickled with scikit-learn 1.9.1 and fail to load under 1.10 (`tests/test_predictor.py`); retrain with `training/train_hybrid.py` (synthetic) or pin scikit-learn 1.9.x.
- Sample slow indicators (vegetation loss, HDI) have no time trend, so history shows a static snapshot and the LSTM cannot learn real trends yet.
- Serving uses a precomputed feature store, not live Earth Engine calls; soil moisture and seismic features are sample-mode approximations (see `backend/app/store.py`).
- SMS alerts are not implemented (optional); alerts are simulated.
- The map risk colours (blue, amber, red, purple) pass the palette separation checks; the first two are light on a white background, so level is also shown by marker size and labels.
