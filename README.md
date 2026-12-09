# Early Disaster Prediction System for Mountain Regions Using Anthropogenic and Environmental Indicators

Landslide risk prediction from environmental and anthropogenic indicators, with a FastAPI backend and a React + Leaflet dashboard.

> **Data honesty.** Everything runnable today uses **synthetic sample data** (`data/sample/synthetic_*`). Its labels are generated from a formula, so models trivially rediscover that formula. Results are pipeline tests, **not findings**, and the UI shows a permanent SAMPLE MODE banner. Real-data ingestion (M2) needs a landslide inventory, Earth Engine access and a rainfall source. The score is a **relative risk index**, not a real-world probability, because negatives are sampled.

Design and rationale: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Status
M1, M3 to M9 and the backend/dashboard (M10 to M12) are done on synthetic data. Pending: M0 label audit and M2 real-data ingestion (waiting on your data), the optional PostGIS upgrade, and docs polish (M13: model/data cards).

## Install
Python 3.10+ and Node 18+.
```
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy pyyaml pytest scikit-learn xgboost joblib matplotlib tensorflow-cpu fastapi uvicorn httpx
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
`configs/ data/ preprocessing/ feature_engineering/ models/ training/ evaluation/ backend/ frontend/ dashboard/ outputs/ notebooks/ docs/ tests/ scripts/`

## Known limitations
- Sample slow indicators (vegetation loss, HDI) have no time trend, so history shows a static snapshot and the LSTM cannot learn real trends yet.
- Serving uses a precomputed feature store, not live Earth Engine calls; soil moisture and seismic features are sample-mode approximations (see `backend/app/store.py`).
- SMS alerts are not implemented (optional); alerts are simulated.
- The map risk colours (blue, amber, red, purple) pass the palette separation checks; the first two are light on a white background, so level is also shown by marker size and labels.
