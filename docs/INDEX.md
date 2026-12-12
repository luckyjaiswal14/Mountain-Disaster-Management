# Documentation index

## Start here
- [README](../README.md): quickstart (venv, install, SSL note) and the short run order.
- [RUN_CHECKLIST](RUN_CHECKLIST.md): the numbered steps with expected outputs. This is the source of truth for run order.

## Main track: Phases 1-7 (`python main.py phase1 ... phase6`, `holdout`, `fivemodel`; code in `src/`, `gee/10-12`, `app/`)
| Doc | Topic |
|---|---|
| [PHASE1](PHASE1.md) | inventory, de-duplication, audit, decision gate |
| [PHASE2](PHASE2.md) | event points, Earth Engine and OSM features |
| [PHASE3](PHASE3.md) | negatives, panel, leakage controls |
| [PHASE4](PHASE4.md) | baselines (rainfall thresholds, etc.) |
| [PHASE5](PHASE5.md) | RF, gradient boosting, MLP, ensembles |
| [HOLDOUT_70_30](HOLDOUT_70_30.md) | grouped 70/30 hold-out (`python main.py holdout`) |
| [FIVE_MODEL](FIVE_MODEL.md) | five-model comparison, thresholds, CIs, confusion matrices (`python main.py fivemodel`) |
| [RESULTS_TEMPLATE](RESULTS_TEMPLATE.md) | results copied from real output files (no hand-edited numbers) |
| [PHASE6](PHASE6.md) | evaluation, interpretability, bias, label displacement |
| [OSM_OFFLINE](OSM_OFFLINE.md) | roads/settlements from a Geofabrik extract when Overpass fails |
| [METHODOLOGY](METHODOLOGY.md) | paper skeleton (results are placeholders) |
| [REAL_DATA](REAL_DATA.md) | data sources, licences, feasibility notes |
| [PAPER_CLAIMS_TO_REVISE](PAPER_CLAIMS_TO_REVISE.md) | what the paper / report / PPT must change |

Configuration: `configs/config.yaml` (main track, Garhwal domain, Rudraprayag subset).

## Older / legacy parts (kept, not deleted)
| Part | Files | Status |
|---|---|---|
| Synthetic demo | `backend/`, `frontend/`, `models/`, `training/train_hybrid.py`, `training/run_ablation.py`, `training/splits.py`, `feature_engineering/features.py`, `evaluation/`, `scripts/make_sample_data.py`, `scripts/build_feature_store.py`, `data/sample/`, `outputs/models/synthetic_sample/`, `outputs/sample_runs/`, `configs/region.yaml` | Labels are generated from a formula: pipeline test only, not findings. Imports are by package name (`models`, `evaluation`, `feature_engineering`), so do not rename. |
| Rudraprayag 1-km-grid real-data track | `data_real/`, `feature_engineering/real_features.py`, `scripts/build_real_panel.py`, `scripts/fetch_osm_roads.py`, `scripts/m0_label_audit.py`, `training/run_real.py`, `gee/01_export_static_cells.py`, `gee/02_export_event_features.py`, `configs/real_data.yaml`, `docs/ARCHITECTURE.md` | Superseded by the Phase 1-7 pipeline. Do not mix its outputs with the main track. |
| Empty placeholders | `preprocessing/`, `dashboard/`, `notebooks/` | Only `.gitkeep`. |

Name clashes to be aware of: `evaluation/` and `src/evaluation/`, `models/` and `src/models/` are different packages (legacy vs main).

## Large local inputs (git-ignored)
`data/external/` (boundaries, OSM incl. the Central-zone `.pbf`, Earth Engine exports, `susceptibility/` raster not yet used by any code), `*.pbf`, `*.tif`, `*.geojson`. Keep them out of version control; record their source and licence in the data section of the paper.
