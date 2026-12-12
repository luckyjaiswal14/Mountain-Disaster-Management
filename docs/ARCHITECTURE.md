> **NOTE (current status).** This is the original design document for the synthetic demo and the first real-data plan. The Phase 1-7 pipeline (`main.py`, `src/`, `app/`) came later and is described in docs/INDEX.md and the PHASE*.md files; where they disagree, those win.

# Early Disaster Prediction for Mountain Regions: Architecture and Phase-1 Plan

Scope: one-region Uttarakhand prototype, landslide first, flash flood as a stretch goal.
Status: design only. No module is implemented yet.

**Verification note.** I have not checked live dataset catalogues while writing this. Source names below are real and widely used, but coverage years, resolutions, licences and access routes must be confirmed by you before you depend on them (checklist in section 4.6). Nothing here is a result; no metric has been computed.

---

## 1. Problem framing (decide this before any code)

The brief says "predict disaster risk". That is not yet a machine-learning problem. Four choices define it, and each changes what your results mean.

| Choice | Recommended default | Why it matters |
|---|---|---|
| Hazard | Landslide only in the prototype; flash flood in phase 2 | Flash-flood events are rarer, catchment-scale, and poorly recorded. Pixel/cell models suit landslides far better. |
| Unit of analysis | 1 km grid cell x day (cell-day) | Static terrain tells you *where*; rainfall tells you *when*. A cell-day panel lets one model use both. |
| Target | Binary: at least one reported landslide in the cell within the next 24 h | Four-class labels do not exist in any public inventory. |
| Output | Calibrated probability, then a 4-band category derived from it | LOW/MEDIUM/HIGH/CRITICAL is a *presentation* of the score, not a ground-truth label. |

Consequence: the `risk_category` column in your brief's unified dataset must be a derived field, never a training target and never a feature.

---

## 2. Architecture

### 2.1 Diagram

```mermaid
flowchart LR
  subgraph SRC[Data sources]
    GEE[Google Earth Engine\nSentinel-2, Landsat, SRTM,\nSMAP/ERA5-Land, VIIRS, Hansen, GHSL]
    RAIN[Rainfall: IMD / CHIRPS / IMERG]
    OSM[Roads: OSM / GRIP]
    EQ[USGS earthquake catalogue]
    LAB[Event labels: NASA GLC/COOLR,\nGSI, SDMA, curated news]
    SYN[Synthetic sample generator\nLABELLED synthetic]
  end
  subgraph OFF[Offline pipeline - run on demand]
    ING[preprocessing/\ningest + align to grid]
    FE[feature_engineering/\ntabular features, sequences, image patches]
    SPL[Split builder\nspatial blocks + time]
    TR[training/\nRF, XGB, LSTM, CNN]
    CAL[Calibration on held-out fold]
    FUS[Fusion weights/stacker\nfit on validation only]
    EV[evaluation/\nmetrics, ablations, reports]
  end
  subgraph ART[Artifacts]
    REG[outputs/models/ + manifest.json\nversion, data_mode, metrics, hash]
    FS[(Feature store\nSQLite: grid cells + features)]
  end
  subgraph ON[Online - serving only]
    API[backend/ FastAPI\nloads artifacts, never trains]
    UI[frontend/ React + Leaflet]
  end
  GEE --> ING
  RAIN --> ING
  OSM --> ING
  EQ --> ING
  LAB --> ING
  SYN -. sample mode .-> ING
  ING --> FE --> SPL --> TR --> CAL --> FUS --> EV
  FE --> FS
  FUS --> REG
  EV --> REG
  REG --> API
  FS --> API
  API <--> UI
```

### 2.2 Key architectural decisions and trade-offs

1. **Training and serving are separate processes.** The backend only loads saved artifacts (`joblib` for RF/XGBoost/calibrators, `.keras` for CNN/LSTM) described by a `manifest.json`. Trade-off: slightly more plumbing, but the demo never retrains and results are reproducible.
2. **Features come from a precomputed feature store, not live GEE calls.** GEE calls take seconds to minutes and need authentication, so they would make the demo fragile. A clicked coordinate snaps to the nearest grid cell; coordinates outside the study region are rejected as out-of-domain. Trade-off: "fetch features for any coordinate" is limited to the study region. State this openly.
3. **`data_mode` is a first-class field** (`real` or `synthetic`) in the data, the manifest, every API response and a permanent UI banner. A prediction made by a model trained on synthetic data must be visibly marked as a sample prediction.
4. **SQLite first.** Tables: `cells` (geometry, static features), `cell_features` (time-varying), `predictions`, `alerts`, `model_registry`. The schema should avoid anything that blocks a later PostGIS move.
5. **Two-level feature layout.** Tabular features feed RF/XGBoost; sequences (monthly or daily windows) feed the LSTM; 32x32 to 64x64 image patches feed the CNN. All three are keyed by the same `(cell_id, date)` so fusion is a join, not a guess.
6. **Folder note.** Your brief lists both `frontend/` and `dashboard/`. I treat `frontend/` as the React app and `dashboard/` as exported static evaluation reports (HTML/PNG) that you can show in a viva without running a server. Change this if your supervisor means something else.

---

## 3. Directory structure

```
mountain-disaster-prediction/
  README.md
  .gitignore
  configs/              region, feature list, training, alert thresholds (YAML)
  data/
    raw/                downloaded files, never edited, gitignored
    external/           boundaries, licences, label-source notes
    interim/            aligned rasters / cleaned tables
    processed/          model-ready parquet, splits
    sample/             SYNTHETIC data only, every file name prefixed synthetic_
  preprocessing/        GEE export, rainfall/road/quake ingestion, grid alignment
  feature_engineering/  NDVI, vegetation loss, built-up change, rain windows, HDI, sequences, patches
  models/               model code: rf, xgb, lstm, cnn, calibration, fusion
  training/             training entry points and split logic (CLI scripts)
  evaluation/           metrics, ablations, calibration plots, failure analysis
  backend/
    app/                FastAPI routers, schemas, model loader, alert logic
    tests/
  frontend/             React + Leaflet
  dashboard/            exported static reports
  outputs/
    models/             saved artifacts + manifest.json (gitignored except manifest)
    metrics/            JSON/CSV metrics per run
    figures/            plots
    reports/            real-data reports
    sample_runs/        anything produced from synthetic data, bannered
  notebooks/            exploration only; no logic lives only here
  docs/                 this file, data card, model card
  tests/                unit tests for features, leakage checks, splits
  scripts/              one-command helpers (make_sample_data, run_pipeline)
```

The empty tree and a README stub are already created in the project files.

---

## 4. Dataset strategy

### 4.1 Candidate real sources (verify each; see 4.6)

| Need | Candidate | Caveats you must understand |
|---|---|---|
| Landslide events | NASA Global Landslide Catalog / COOLR; GSI landslide inventory (Bhukosh); ISRO-NRSC landslide inventory; Uttarakhand SDMA reports; curated news | See 4.2. This is the hardest part of the whole project. |
| Flood events | Dartmouth Flood Observatory archive; GDACS; SDMA reports | Mostly large events and coarse extents. Flash floods in small Himalayan catchments are rarely recorded. |
| Rainfall | IMD gridded daily (0.25 degrees, access by request); CHIRPS; GPM IMERG; ERA5-Land | All are coarse relative to mountain terrain. A district spans only a handful of rainfall cells. |
| Soil moisture | SMAP; ERA5-Land soil water | Roughly 9 to 10 km or coarser. Nearly constant across a district. |
| Elevation, slope | SRTM 30 m (or Copernicus DEM) | Derive slope, aspect, curvature, distance to streams. |
| Vegetation, land cover | Sentinel-2 surface reflectance; Landsat archive for pre-Sentinel years | Monsoon cloud cover leaves few clean scenes in exactly the months that matter. |
| Forest loss | Hansen Global Forest Change (annual loss year) | Measures tree-cover loss, which includes landslide scars (see leakage, 4.3). |
| Built-up | GHSL built-up epochs; Dynamic World built class | Resolution and class definitions differ between products; do not mix. |
| Roads | OpenStreetMap; GRIP | OSM completeness improves over time, so "road growth" can be a mapping artefact. |
| Night lights | VIIRS day/night band | Very low signal in sparse Himalayan villages. Keep optional. |
| Seismic | USGS earthquake catalogue; BIS seismic zone (static) | Weak, sparse signal at cell-day scale. Treat as an ablation feature. |

### 4.2 How historical labels will be obtained (candid assessment)

- Public landslide catalogues are largely **media- and report-derived**. They record events that someone noticed and wrote down, which means events near **roads and settlements are over-represented**. Anthropogenic features (road proximity, built-up) will therefore partly predict *where people report landslides*, not *where landslides occur*. This is the biggest threat to your headline claim that anthropogenic indicators improve prediction. Mitigations: (a) prefer satellite-mapped or survey-based inventories (GSI, NRSC) if you can access them; (b) draw negative samples with the same reporting bias (for example, from the same road/settlement-proximity strata); (c) say clearly in the report that this bias exists and could not be fully removed.
- **Positional and temporal uncertainty.** Catalogue points can be kilometres off and dates can be the reporting date. Your 1 km cell and 24 h horizon must be consistent with the stated accuracy fields. Filter or flag low-accuracy records.
- **There are no true negatives.** "No record" is not "no landslide". Negatives are sampled (pseudo-absences), which has two consequences: the apparent base rate is whatever you chose, so raw model probabilities are **not** real-world probabilities (see 4.4 and 6.3), and the sampling scheme can create trivial shortcuts (see 5.1).
- **Count first.** Before choosing the region, count usable events (accurate location, dated, in the study period) per candidate district. If a district has only a few dozen events, test-fold metrics will have huge uncertainty and any model comparison is statistically fragile. This is a go/no-go gate (roadmap M0).

### 4.3 Leakage risks specific to this project

| Risk | How it leaks | Control |
|---|---|---|
| Post-event vegetation loss | A landslide itself removes vegetation, so NDVI drop and "forest loss" after the event correlate with the label | Compute every satellite feature only from imagery dated before `t - gap`. Unit test this. |
| Spatial autocorrelation | Neighbouring cells share terrain and rainfall, so random splits put near-duplicates in train and test | Spatial block cross-validation with buffer. |
| Temporal leakage | Rolling windows or scalers fitted using future data | Fit scalers and imputers on train only; embargo equal to the longest feature window between train and test. |
| Derived label as feature | `risk_category` or a score built from the label | Exclude by schema check. |
| Overlapping CNN patches | Patches from adjacent cells see the same pixels | Assign patches to splits by block, not by patch. |
| Hyperparameter and fusion-weight tuning on test | Optimistic final scores | Test set touched once, at the end. |
| Static-feature shortcut | See 5.1 | Report results per negative-sampling scheme. |

### 4.4 Class imbalance

Real events are far rarer than non-events. Therefore: do not report accuracy as a headline number (a model that always predicts "no landslide" scores very high accuracy); use PR-AUC as the primary metric, plus recall at a fixed alert budget; use class weights or controlled negative subsampling rather than synthetic oversampling (SMOTE on spatial data creates unrealistic cells); and rescale probabilities to the true base rate (6.3) or label the output a relative risk index.

### 4.5 Synthetic fallback (clearly labelled)

- Generated by `scripts/make_sample_data.py` into `data/sample/`, every file prefixed `synthetic_`, every row carrying `data_source = "synthetic"`.
- Purpose: test the pipeline, API and UI when GEE or labels are unavailable. **Nothing else.**
- Warning: if synthetic labels are produced from a formula of the features, any model will "rediscover" that formula and show that anthropogenic features help. That is circular. So metrics from synthetic data are written only to `outputs/sample_runs/`, stamped SAMPLE, and are never quoted as findings.
- The pipeline should refuse to write into `outputs/reports/` unless all inputs are `real`.

### 4.6 Access verification checklist (do this in week 1)

1. Do you have a Google Earth Engine account with a registered Cloud project for non-commercial research? Check current terms.
2. Can you obtain at least one landslide inventory for your region, and how many dated, accurately located events does it contain?
3. Which rainfall product can you actually download (IMD needs a request; CHIRPS/IMERG are easier)?
4. What are the real start and end years of each source over your region?
5. What licences apply and can the derived data be shared in your report?

### 4.7 Split plan (geographic and chronological)

1. Divide the region into spatial blocks (for example 5 to 10 km squares, sized from the autocorrelation range of the features).
2. **Chronological holdout:** train on early years, validate on the middle, test on the latest years, with an embargo equal to the longest rolling window.
3. **Spatial holdout:** blocks assigned to train/validation/test, with a buffer ring dropped between them.
4. **Report three numbers:** time-only split, space-only split, and the strict combined split (unseen blocks *and* later period). The combined one is your headline; the others show which kind of generalisation fails.
5. Use blocked cross-validation inside the training set to produce out-of-fold predictions for calibration and fusion fitting.
6. Stretch: train on one district, test on a neighbouring district as a transfer test.

---

## 5. Rainfall-only baseline vs full-feature design

### 5.1 The trap: the comparison depends on how negatives are sampled

Rainfall products are coarse, so on a given day almost every cell in a district has the same rainfall. Consider three sampling schemes:

- **Scheme A, same cell, other days:** tests *when*. Rainfall can win; static features are constant within the cell and useless.
- **Scheme B, same day, other cells:** tests *where*. Rainfall is nearly identical for positives and negatives and is useless; terrain and anthropogenic features win.
- **Scheme C, mixed.** The realistic deployment setting, but the result mixes both effects.

A rainfall-only model will look terrible under B and anthropogenic features will look wonderful, which proves little. State which scheme you use and report A, B and C separately.

### 5.2 Ablation ladder (same rows, same splits, same tuning budget)

| Model | Features |
|---|---|
| B0 | Rainfall windows only (1, 3, 7, 15, 30-day cumulative, intensity) |
| B1 | B0 + terrain (slope, elevation, aspect, curvature, distance to streams) |
| B2 | B1 + soil moisture + seismic |
| B3 (proposed) | B2 + anthropogenic (vegetation loss, built-up change, road proximity, HDI) |
| B4 | Anthropogenic + terrain only (no rainfall), as a diagnostic |

The honest question is **B3 vs B1**, not B3 vs B0. Anthropogenic features may simply proxy terrain (roads follow valleys) or reporting bias (4.2). Report paired bootstrap confidence intervals over spatial blocks. If B3 is not better than B1 beyond the interval, report that. It is a legitimate finding.

### 5.3 Human Disturbance Index

A hand-built weighted sum is arbitrary and is collinear with its own components. Plan: min-max scale road density, built-up fraction, vegetation loss and a stream-proximity interaction (disturbance within a buffer of drainage), start with equal weights, run a weight-sensitivity analysis, and also run the ablation with raw components instead of the index. Keep whichever is simpler if performance is equal.

---

## 6. Models and fusion (with critical commentary)

### 6.1 Random Forest and XGBoost (build first)

These are the workhorses and your strongest baselines. Tune lightly with spatial CV. Note that RF and XGBoost are highly correlated, so an "equal-weight ensemble" of the two adds little diversity.

### 6.2 CNN: does it add value?

Candidly, probably not much, and you should expect to show that with evidence. Reasons: one region gives few positive samples for a network to learn from; Sentinel-2 patches mostly re-encode NDVI/land cover that the tabular features already contain; patches overfit to site appearance; and it is easy to leak through overlapping patches.
Design so the question is answerable: (a) train the small CNN on patches (3 conv blocks, global pooling, dropout, small input such as 5 bands at 32x32) with block-based splits; (b) test two uses, as its own classifier head and as a 16 to 32-dimensional embedding appended to the tabular model; (c) compare tabular-only vs tabular + CNN with the same splits. Report the result either way; "CNN did not help" is a valid, defensible conclusion.

### 6.3 LSTM: does it beat lag features?

Landslide triggering is driven by rainfall over days, while your brief asks for 3 to 12-month windows. Two resolutions are therefore sensible: daily or weekly sequences for rainfall and soil moisture over 30 to 90 days, and monthly sequences for slow anthropogenic trends (12 months). The mandatory comparison is LSTM vs XGBoost given the same history as engineered lag and trend features. If the LSTM does not beat that, say so. Sequences are short and positives scarce, so keep it to one small LSTM layer.

### 6.4 Calibration and fusion

- Calibrate each model on out-of-fold predictions (isotonic if enough positives, otherwise Platt/sigmoid; with few positives prefer sigmoid).
- **Prior shift:** if negatives are sampled at, say, 5:1, calibrated probabilities reflect that ratio, not reality. Correct with a logit offset toward the true base rate, or call the 0 to 100 output a **relative risk index**. Pick one and state it. This is the most common conceptual error in student projects of this kind.
- Fusion: start with the equal-weight average of calibrated probabilities (your brief), then compare with a logistic-regression stacker on out-of-fold predictions. Fit weights on validation only; keep the test set untouched. Report the Brier score and reliability curve before and after fusion, since averaging probabilities can hurt calibration.
- Categories: choose thresholds on validation, for example by alert budget or cost ratio (recall required at a tolerable false-alarm rate), not arbitrary 25/50/75 cut-offs. Then check that the observed event rate rises monotonically across LOW to CRITICAL on the test set. That check is the honest "4-class evaluation".

---

## 7. Evaluation plan

| Item | Plan |
|---|---|
| Primary metrics | PR-AUC, recall at a fixed false-alarm or flagged-area budget |
| Secondary | ROC-AUC, precision, recall, F1 at a validation-chosen threshold, confusion matrix at that threshold, accuracy (reported but explained as uninformative under imbalance) |
| Calibration | Brier score, expected calibration error, reliability curve |
| Category check | Observed event rate per LOW/MEDIUM/HIGH/CRITICAL band |
| Uncertainty | Block bootstrap confidence intervals on every headline number; no single-split claims |
| Comparisons | Ablation ladder (5.2), CNN and LSTM value tests (6.2, 6.3), fusion vs best single model |
| Failure analysis | Inspect false negatives and false positives by terrain, season, label-accuracy class; note events not rainfall-triggered (earthquake, glacial lake, human-caused) |
| Reproducibility | Fixed seeds, config files, data hashes, `manifest.json` per run, unit tests for leakage |
| Explainability | XGBoost SHAP (TreeExplainer); RF permutation importance in addition to impurity importance, since impurity importance favours continuous high-cardinality features |

Explanation wording must be associative: "high cumulative rainfall and steep slope are among the features that raised this score", never "caused". SHAP explains the model, not the world; correlated features split credit. State that explanations cover the tabular branch only, not the CNN or LSTM.

---

## 8. Module-by-module roadmap

Each step has an exit test; do not start the next until it passes.

| # | Module | Output | Exit test |
|---|---|---|---|
| M0 | Region and label audit | Event counts per candidate district, access checklist (4.6) | Region chosen with enough dated, accurately located events, or scope widened |
| M1 | Config + synthetic sample generator | `data/sample/synthetic_*.parquet` | Schema matches the real one; every row marked synthetic |
| M2 | Grid + ingestion (GEE export, rainfall, roads, quakes) | Aligned rasters / tables per cell | Row counts, CRS and missing-value checks; run on sample first, then real |
| M3 | Feature engineering (NDVI, veg loss, built-up change, rain windows, HDI, scaling) | `processed/` features | Unit tests, including "no feature uses data after t - gap" |
| M4 | Label building + sampling + splits | Cell-day panel with spatial-block and time splits | Leakage tests; no block in two splits; embargo respected |
| M5 | RF and XGBoost + ablation ladder B0 to B4 | Metrics with intervals | Beats trivial baselines; ladder reproduces from one command |
| M6 | Calibration + evaluation framework | Reliability curves, reports | Brier/ECE computed on held-out data |
| M7 | LSTM | Model + comparison with lag-feature XGBoost | Value test reported honestly |
| M8 | CNN (patches, embedding) | Model + tabular vs tabular+CNN comparison | Block-based patch split verified |
| M9 | Hybrid fusion + category thresholds + explainability | `hybrid` artifact + manifest | Monotone event rate across categories on test |
| M10 | FastAPI backend | `/predict`, `/regions`, `/risk-map`, `/metrics`, `/alerts`, `/history` | API tests; works with only artifacts present; `data_mode` in every response |
| M11 | React + Leaflet frontend | Home, map, prediction, performance pages | Runs against the API; sample banner visible |
| M12 | Alerts + historical analysis | Configurable thresholds, trend charts | Threshold edit changes alerts without retraining |
| M13 | Docs, demo script, model and data cards | README, demo workflow | Fresh-clone run succeeds |

Flash-flood extension (only after M9): catchment-level units, a separate label source, same pipeline.

---

## 9. Weak points to be ready to defend

1. Labels are biased toward reported, accessible places, and negatives are sampled, so the probability is a modelled quantity, not a measured one.
2. Anthropogenic "improvement" may reflect terrain or reporting bias; the B3 vs B1 comparison is the guard.
3. Coarse rainfall and soil-moisture grids give little within-district variation.
4. Seismic and night-lights features are probably weak here; include them as ablations, not as assumed contributors.
5. Few positives imply wide confidence intervals; high scores from a small test set are not evidence.
6. Hybrid fusion may not outperform the best single tree model. That outcome is acceptable if reported honestly.
7. A static grid with annual anthropogenic layers means "early warning" is mainly driven by rainfall timing, with anthropogenic features as slow modifiers of susceptibility. Do not overclaim real-time capability.

---

## 10. Decisions you need to make (with recommended defaults)

| # | Decision | Recommended default | Why |
|---|---|---|---|
| 1 | Study region | Rudraprayag district, pending the M0 label count; fallback Chamoli, or a multi-district Garhwal region if counts are low | Small enough for GEE, historically landslide-prone. Defend the choice with the event count, not with familiarity. |
| 2 | Hazard focus | Landslide first, flood later | Better label availability and a matching cell-based formulation |
| 3 | Label source | NASA GLC/COOLR plus any GSI/NRSC inventory you can access | Check access in week 1 |
| 4 | Unit and horizon | 1 km cell x day, 24 h horizon | Simple and matches the label's date precision |
| 5 | Negative sampling | Report schemes A, B and C | See 5.1 |
| 6 | Rainfall source | CHIRPS or GPM IMERG via GEE; IMD if you can obtain it | Accessible without a request |
| 7 | Window lengths | Rainfall 1/3/7/15/30 days; LSTM 12 weekly steps plus 12 monthly steps for slow features | Matches triggering physics |
| 8 | Probability vs index | Label it a relative risk index unless you correct for base rate | Avoids a false claim |
| 9 | Compute | CPU plus a free Colab GPU if needed | Small CNN and LSTM do not need more |
| 10 | Scope guard | Finish M0 to M9 offline before building the dashboard | An accurate pipeline with a plain UI beats a polished UI on a weak model |
| 11 | `dashboard/` meaning | Exported static reports | Avoids duplicating `frontend/` |

---

## 11. Viva questions to rehearse

- Who uses this, and what action does a HIGH alert trigger? Why is it better than existing rainfall thresholds or GSI susceptibility maps?
- How were your negatives chosen, and how does that change what the probability means?
- How do you know the anthropogenic gain is not terrain or reporting bias?
- Why spatial and temporal splits? What would random splitting have done to your scores?
- Does the CNN beat tabular-only? Does the LSTM beat lag features? What did you conclude if not?
- What does your SHAP plot establish, and what does it not?
