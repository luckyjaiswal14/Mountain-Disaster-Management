# Five-model comparison on the grouped 70/30 hold-out (EXPLORATORY)

Run: `python main.py fivemodel`   (needs `data/processed/panel_features.csv`; run `python main.py holdout` first so the split file exists. About 5 minutes on 4 CPU cores in the cloud copy.)
Code: `src/evaluation/five_model.py`; config block `five_model:` in `configs/config.yaml`; tests: `tests/test_five_model.py`. `--quick` uses 40 bootstrap draws (smoke test only; do not report it).

## Requirements
`lightgbm` (in requirements.txt) and, for the MLP, Keras + TensorFlow (requirements-optional.txt), the same as `python main.py holdout`.

## Models
Random Forest, XGBoost, MLP (Keras), LightGBM, Extra Trees (the headline five). RBF-SVM and logistic regression are fitted too, as reference models in `metrics.json`; they are not in the report tables.
Same 21 primary features for all (`ml.features_primary`; no road/settlement features, which are reporting-bias proxies).

## Protocol (one for every model)
1. Split: the grouped 70/30 split of `docs/HOLDOUT_70_30.md`, read from `reports/tables/holdout_split_assignment.csv` (recomputed with the same seed if missing). Test blocks are disjoint from training blocks (asserted).
2. Tuning: small grid, grouped inner folds on TRAIN only (score = PR-AUC); then refit on all TRAIN.
3. Operating thresholds: chosen on grouped 5-fold OUT-OF-FOLD predictions of TRAIN: maximum accuracy, maximum F1, maximum balanced accuracy. The fixed 0.5 rule is reported too. The test set never influences a threshold.
4. Test metrics with 95 % block-bootstrap intervals (whole 10 km blocks, 500 resamples).

## Outputs
| File | Content |
|---|---|
| `reports/five_model/test_preds.csv`, `train_oof.csv` | per-row test predictions and train out-of-fold predictions (input of everything below) |
| `reports/five_model/metrics.json` | all metrics, thresholds, CIs, confusion counts, best parameters (`_meta`); read by the dashboard |
| `reports/five_model/curves.json` | PR and ROC curves (thinned) for the dashboard |
| `reports/five_model/five_model_metrics.csv`, `five_model_confusion.csv` | flat tables: metrics with `_lo/_hi` CIs; TN/FP/FN/TP per model and operating point |
| `reports/results/five_model_holdout.md` | readable report with the majority-baseline comparison |
| `reports/figures/five_model_curves.png`, `five_model_confusion.png` | figures |

## How to read it
- The test set has 138 events in 789 rows. The majority-class rule ("never a landslide") scores **0.825 accuracy**. The best accuracy in the reference run is **0.876 (LightGBM)** at a train-OOF accuracy-maximising threshold: about 5 points above the trivial rule, with recall 0.40. Accuracy is not the headline metric; use PR-AUC (about 0.57 to 0.65 across the five), recall and balanced accuracy.
- Intervals of the top models overlap: no model is declared best. One split of one region; EXPLORATORY.
- Numbers depend slightly on library versions: the reference numbers in `reports/five_model/` came from a cloud run (scikit-learn 1.10, seed 42); your machine may differ in the third decimal. After you run `python main.py fivemodel`, the files are yours.
