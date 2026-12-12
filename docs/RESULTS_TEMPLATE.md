# Results (EXPLORATORY): numbers copied from actual output files only

Every number below is generated from a file in `reports/` (named in each section header). Do not edit them by hand: re-run the command and regenerate.
Data: 461 events, 2,171 sampled non-events in the panel (2,632 rows, about 1:5; chance-level PR-AUC about 0.17). Scores are relative risk on a sampled panel, not real-world probabilities.
Nothing here is operational skill, a warning lead time, or a high-accuracy claim.

## A. Spatial-block CV (Phase 5; `reports/tables/models_spatial_block_cv.csv`; your local run)
| Model | PR-AUC | ROC-AUC |
|---|---|---|
| GB_plus_anthro | 0.711 | 0.883 |
| SoftVoting | 0.699 | 0.879 |
| Stacking | 0.698 | 0.880 |
| GB | 0.695 | 0.877 |
| RF | 0.691 | 0.876 |
| RF_plus_anthro | 0.686 | 0.879 |
| MLP | 0.633 | 0.846 |
| RF_plus_anthro_roadweighted | 0.627 | 0.853 |
| Environmental_LR | 0.624 | 0.849 |
| ID_KanungoSharma2014 | 0.568 | 0.836 |
| ID_SahaBera2024 | 0.565 | 0.837 |
| Road_only_LR | 0.288 | 0.710 |

SoftVoting and Stacking vs the best single model (GB): paired block-bootstrap intervals contain 0 (`models_bootstrap_ci.csv`): no demonstrated ensemble gain in spatial-block CV.

## B. Grouped 70/30 hold-out, 12-model set (`reports/tables/holdout_70_30_metrics.csv`; produced by `python main.py holdout --leaky-compare` on your machine)
Split: 1,843 train rows (323 events) / 789 test rows (138 events), 0 shared 10 km blocks. 95 % block-bootstrap intervals in brackets. Alert rule: probability >= 0.5 (I-D threshold for the two rainfall baselines).

| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| ID_KanungoSharma2014 | 0.495 [0.412, 0.591] | 0.798 | 0.115 | 0.340 | 0.754 | 0.468 |
| ID_SahaBera2024 | 0.491 [0.410, 0.586] | 0.800 | 0.115 | 0.384 | 0.710 | 0.499 |
| Road_only_LR | 0.287 [0.239, 0.309] | 0.706 | 0.230 | 0.245 | 0.884 | 0.384 |
| Environmental_LR | 0.562 [0.487, 0.644] | 0.809 | 0.161 | 0.393 | 0.623 | 0.482 |
| RF | 0.640 [0.550, 0.708] | 0.850 | 0.098 | 0.761 | 0.370 | 0.498 |
| GB | 0.646 [0.555, 0.717] | 0.853 | 0.115 | 0.521 | 0.630 | 0.570 |
| MLP | 0.574 [0.487, 0.656] | 0.819 | 0.152 | 0.418 | 0.667 | 0.514 |
| SoftVoting | 0.662 [0.574, 0.725] | 0.853 | 0.103 | 0.619 | 0.529 | 0.570 |
| Stacking | 0.646 [0.557, 0.716] | 0.850 | 0.148 | 0.436 | 0.739 | 0.548 |
| RF_plus_anthro | 0.630 [0.542, 0.706] | 0.854 | 0.105 | 0.618 | 0.551 | 0.582 |
| GB_plus_anthro | 0.656 [0.572, 0.725] | 0.862 | 0.116 | 0.523 | 0.652 | 0.581 |
| RF_plus_anthro_roadweighted | 0.633 [0.539, 0.711] | 0.844 | 0.098 | 0.735 | 0.362 | 0.485 |

Paired PR-AUC differences on the grouped split (ensemble minus best single model):
- SoftVoting: +0.016 [+0.002, +0.028] (interval excludes 0: small but non-zero gain on this split)
- Stacking: +0.001 [-0.017, +0.017] (interval contains 0)

Leaky random-row 70/30 (do NOT report as performance): RF PR-AUC 0.720, GB PR-AUC 0.720, SoftVoting PR-AUC 0.727, with 239 of 331 blocks on both sides; the grouped numbers are lower, as expected.
Caveat: 63 % of test events have a same/adjacent-day training event in a different block (regional storm of 2013-06-16), so this split is spatially disjoint, not temporally independent.

## C. Five-model comparison on the same split (`reports/five_model/metrics.json`, `five_model_metrics.csv`; `python main.py fivemodel`)
Source: run in a cloud copy (scikit-learn 1.10, XGBoost, LightGBM, Keras; seed 42) on your `panel_features.csv` and your `holdout_split_assignment.csv`; re-run by the assistant with the committed code, identical to 1e-9. **PENDING your own run:** `python main.py fivemodel` on your machine will overwrite these files; small differences are expected across library versions (e.g. GB/XGBoost PR-AUC is 0.629 here and 0.646 in section B, which used your laptop's libraries).
Test set 789 rows, 138 events. **Majority-class baseline accuracy 0.825.** Thresholds are chosen on TRAIN out-of-fold predictions only.

| Model | PR-AUC [95 % CI] | ROC-AUC | Accuracy @0.5 | Accuracy @ train-OOF best-accuracy threshold [95 % CI] | Recall there | Balanced acc. there |
|---|---|---|---|---|---|---|
| RF | 0.638 [0.544, 0.708] | 0.850 | 0.868 | 0.858 [0.818, 0.906] (thr 0.60) | 0.261 | 0.623 |
| XGBoost | 0.629 [0.542, 0.703] | 0.847 | 0.837 | 0.866 [0.829, 0.910] (thr 0.85) | 0.348 | 0.662 |
| MLP | 0.574 [0.487, 0.656] | 0.819 | 0.779 | 0.859 [0.818, 0.905] (thr 0.84) | 0.355 | 0.661 |
| LightGBM | 0.643 [0.561, 0.713] | 0.847 | 0.820 | 0.876 [0.840, 0.918] (thr 0.84) | 0.399 | 0.688 |
| ExtraTrees | 0.654 [0.551, 0.720] | 0.849 | 0.875 | 0.867 [0.830, 0.910] (thr 0.63) | 0.261 | 0.628 |

Reading it: the best accuracy is 0.876 (LightGBM) against a 0.825 majority baseline, a gain of about 5 percentage points with a wide interval, bought with low recall (0.40 at that threshold). The five models are within each other's intervals on PR-AUC (0.57 to 0.65), so no winner is claimed. Confusion matrices for every model and operating point: `reports/five_model/five_model_confusion.csv`, figure `reports/figures/five_model_confusion.png`; curves: `reports/figures/five_model_curves.png`. Full report: `reports/results/five_model_holdout.md`, method: `docs/FIVE_MODEL.md`.

## D. Not produced / not claimed
Leave-one-year-out (not run with `--quick`), early-warning lead time, real-time prediction, operational skill, any accuracy near 90 %. SVM and logistic regression are fitted as reference models in `reports/five_model/metrics.json` but are not part of the headline five.
