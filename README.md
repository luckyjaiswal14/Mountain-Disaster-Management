# Early Disaster Prediction for Mountain Regions

### Landslide event-day modelling with environmental and anthropogenic indicators

[GitHub repository](https://github.com/luckyjaiswal14/Mountain-Disaster-Management)

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Research status](https://img.shields.io/badge/Status-Exploratory%20Research-8A5A00)](#research-scope-and-limitations)
[![Validation](https://img.shields.io/badge/Validation-Spatial%20Hold--out-216E63)](#evaluation-and-results)

This project studies whether rainfall, terrain, vegetation and land-cover indicators can distinguish **documented landslide event-days** from sampled non-event days in Garhwal, Uttarakhand. It compares five machine-learning classifiers with rainfall-threshold baselines and explicitly examines spatial leakage, reporting bias and uncertainty in event labels.

> **Research prototype — not an operational warning system.** The task is event-day classification, not forecasting. No warning lead time, real-world probability or operational skill is claimed. Results are exploratory and apply to a sampled dataset.

---

## Project information

| | |
|---|---|
| **Project team ID** | MP2026CSE68 |
| **Students** | Lucky Jaiswal (2023885), Ojas Tyagi (2023898), Divyanshu Tomer (2023863) |
| **Programme** | B.Tech, Computer Science and Engineering (Artificial Intelligence and Data Science) |
| **Institution** | Graphic Era (Deemed to be University), Dehradun, Uttarakhand, India |
| **Supervisor** | Dr. Anita Saroj, Assistant Professor |
| **Study area** | Garhwal division, Uttarakhand; Rudraprayag is reserved for a transfer evaluation |

## Research overview

Rainfall thresholds and susceptibility maps are useful references, but they do not capture every aspect of changing slope conditions. At the same time, media- and report-based landslide inventories can reflect where events are noticed and recorded, and satellite observations collected too close to an event can inadvertently capture the landslide scar.

This project builds an auditable event-day panel and evaluates model performance with safeguards designed to reduce these sources of optimism:

- Audit and deduplicate the event inventory before modelling.
- Use temporal gaps for optical features and exclude post-event imagery.
- Sample season-matched non-event observations and exclude observations near known events.
- Keep entire spatial groups together during the grouped hold-out.
- Fit preprocessing, tuning and decision thresholds using training data only.
- Compare against rainfall-threshold and reporting-bias baselines.
- Report class-sensitive metrics and uncertainty alongside accuracy.

### Study data at a glance

| Item | Study value |
|---|---:|
| Raw inventory records | 1,258 |
| Records after deduplication | 719 |
| Garhwal events in the study panel | 461 |
| Independent event clusters | 331 |
| Sampled non-events retained | 2,171 |
| Final panel | 2,632 rows; 17.5% events |
| Primary predictors | 21 |

The primary predictor set excludes road and settlement indicators to limit the risk of learning reporting intensity. These variables are assessed separately in bias analyses. The shared inventory source is still subject to licence verification; consult the [data sources and licensing notes](docs/REAL_DATA.md) before reusing or redistributing it.

## Method and evaluation

The workflow covers inventory auditing, feature construction, panel generation, baseline evaluation, model training and spatial validation.

```text
Event inventory
      │
      ▼
Audit and deduplication ──► Rainfall, terrain, vegetation and land-cover features
      │                                      │
      └──────────────────┬───────────────────┘
                         ▼
             Event / sampled non-event panel
                         │
                         ▼
          Threshold baselines and five classifiers
                         │
                         ▼
       Spatial validation, bias analysis and reports
                         │
                         ▼
              Research dashboard prototype
```

The five evaluated classifiers are Random Forest, XGBoost, multilayer perceptron (MLP), LightGBM and Extra Trees. Evaluation includes a grouped 70/30 hold-out, spatial-block cross-validation, bootstrap intervals, confusion matrices and reporting-bias analysis. In the hold-out, whole 10 km spatial groups are assigned to either training or test data; the decision threshold is selected from out-of-fold training predictions.

## Evaluation and results

**Grouped 70/30 hold-out · 789 test rows · 138 events · exploratory**

| Measure | Result |
|---|---:|
| Majority-class accuracy reference | 0.825 |
| Highest model accuracy | 0.876 — LightGBM (95% CI 0.840–0.918) |
| Classifier PR-AUC range | 0.574–0.654 (chance: 0.175) |
| Classifier ROC-AUC range | 0.819–0.850 |
| Kanungo–Sharma rainfall-threshold scores | PR-AUC 0.495; ROC-AUC 0.798 |
| Classifier balanced-accuracy range | 0.623–0.688 |

The tree-based models rank events above sampled non-events more effectively than the rainfall-threshold baseline on this test panel. However, the accuracy improvement over the majority-class rule is modest, and the model intervals overlap. Rainfall carries most of the measured signal; road and settlement features do not demonstrate a clear improvement.

These values should be interpreted with the study limitations in mind: negatives are sampled rather than confirmed absences, event locations are uncertain, events are clustered, and 63% of test events share a date with a training event from the major 2013 storm. The hold-out is spatially separated, but not temporally independent. Full results and interpretation are in [the hold-out report](reports/results/holdout_70_30.md) and [five-model report](reports/results/five_model_holdout.md).

## Technology

- **Language and data analysis:** Python, pandas, NumPy, SciPy
- **Modelling:** scikit-learn, XGBoost, LightGBM
- **Geospatial processing:** Shapely, Folium, Google Earth Engine exports
- **Research dashboard:** Streamlit
- **Testing:** pytest

## Quickstart

Python 3.12 is recommended (Python 3.10–3.12 supported by the project setup).

```bash
git clone https://github.com/luckyjaiswal14/Mountain-Disaster-Management.git
cd Mountain-Disaster-Management

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt   # tensorflow/keras: needed by the MLP and legacy-demo tests

# Run the automated tests (95 tests; all pass with the optional packages installed)
python -m pytest -q
```

Some pipeline stages require external datasets, local inputs under `data/external/`, and Earth Engine access. Those inputs are intentionally not included in the repository. Follow the [run checklist](docs/RUN_CHECKLIST.md) for the full setup and ordered workflow.

## Run the research pipeline

```bash
# Start with the inventory audit and decision gate
python main.py phase1

# Continue through feature, panel, baseline, modelling and analysis stages
python main.py phase2
python main.py phase3
python main.py phase4
python main.py phase5 --quick
python main.py phase6

# Run grouped hold-out and five-model comparison
python main.py holdout
python main.py fivemodel
```

The pipeline uses locally available inputs and may require Earth Engine exports or other data-collection steps before later phases can run. See [docs/RUN_CHECKLIST.md](docs/RUN_CHECKLIST.md) for prerequisites, expected files and phase-specific commands.

## Research dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard visualises saved research outputs for demonstration. It is not a live monitoring service and does not issue operational alerts.

## Project structure

```text
.
├── app/                 # Streamlit research dashboard
├── configs/             # Main pipeline and study configuration
├── data/                # Inventory, synthetic fixtures and data directories
├── deliverables/        # Research paper and project progress report
├── docs/                # Methods, phase guides, results and run checklist
├── gee/                 # Google Earth Engine export scripts
├── reports/             # Evaluation reports, tables and figures
├── src/
│   ├── data/             # Inventory, audit and panel preparation
│   ├── features/         # Feature engineering
│   ├── models/           # Model implementations
│   └── evaluation/       # Validation, metrics and reporting
├── tests/                # Automated tests
├── main.py               # Research pipeline entry point
├── requirements.txt      # Core Python dependencies
└── requirements-optional.txt  # TensorFlow/Keras (MLP, legacy demo) and pyosmium
```

Legacy synthetic-demo and earlier real-data tracks (`backend/`, `frontend/`, `models/`, `training/`, `feature_engineering/`, `evaluation/`, `data_real/`) sit at the top level because they are imported by package name; see [docs/INDEX.md](docs/INDEX.md) before renaming or moving them.

### Documentation

- [Documentation index](docs/INDEX.md)
- [Run checklist](docs/RUN_CHECKLIST.md)
- [Data sources and licensing](docs/REAL_DATA.md)
- [Grouped 70/30 hold-out](docs/HOLDOUT_70_30.md)
- [Five-model evaluation](docs/FIVE_MODEL.md)
- [Results and interpretation](docs/RESULTS_TEMPLATE.md)
- [Paper claims to revise or verify](docs/PAPER_CLAIMS_TO_REVISE.md)

### Project deliverables

- [Research paper (PDF)](deliverables/Research_Paper.pdf)
- [Research paper source (LaTeX)](deliverables/Research_Paper_Overleaf_single_file.tex)
- [Project progress report (PDF)](deliverables/Project_Progress_Report.pdf)

## Research scope and limitations

- This is a retrospective **event-day classification** study; it does not forecast landslides or provide a warning lead time.
- Non-events are sampled observations, not verified landslide absences. Reported prevalence and probability scores do not represent real-world risk.
- Inventory records are report-based, clustered and spatially uncertain; the shared source's licence must be confirmed before redistribution.
- Spatial separation does not remove temporal dependence from the 2013 storm.
- Reported performance is exploratory and does not establish operational early-warning capability.

## Legacy synthetic demo

The repository also retains an earlier FastAPI and React demonstration that uses formula-generated synthetic labels. It is kept for demonstration and pipeline testing only; its results are **not research findings** and are not used in the real-data study. The Phase 1–7 research pipeline is the primary project track. See [docs/INDEX.md](docs/INDEX.md) for the distinction between current and legacy components.
