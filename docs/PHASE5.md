# Phase 5: Random Forest, gradient boosting, MLP, ensembles (code only; no results exist)

`python main.py phase5 [--quick] [--save]` needs the real merged panel (`data/processed/panel_features.csv`) and refuses to run without it. Fixture tests check code paths and leakage guards, not model quality.

## Components (src/models/, src/evaluation/run_models.py)
| Piece | Design | Leakage / validity controls |
|---|---|---|
| Random Forest | 300 trees, `balanced_subsample`, grid over depth / leaf size / max_features, impurity importances | tuning by PR-AUC on inner GROUP folds (10 km blocks); median imputation inside the pipeline |
| Gradient boosting | XGBoost (L2 = 5, subsample 0.8, `scale_pos_weight`), else sklearn HistGradientBoosting; grid over depth / min_child_weight | same inner group folds; NaN handled natively |
| MLP (Keras) | 64-ReLU-BatchNorm-Dropout 0.2, 32-ReLU-Dropout 0.2, sigmoid; Adam 1e-3, BCE, class weights, early stopping, max 100 epochs, batch 32 | validation = whole blocks of the training fold; imputer/scaler fitted on inner-training rows only; flagged EXPLORATORY and dropped from ensembles below 150 training positives |
| Soft voting | mean of member probabilities; equal weights first, then weights from a 0.1 simplex grid maximising OOF PR-AUC on the training fold | OOF from group folds; defaults to equal weights if OOF data are unusable |
| Stacking | logistic meta learner on logit(OOF probabilities); members refit on all training rows afterwards | meta data are out-of-fold only (tested with a memorising spy model); falls back to equal averaging if too little OOF data |
Ensemble members are un-tuned (`ensemble_tune_members: false`) to avoid nested tuning; say so in the paper. If the MLP is unsupported, a logistic regression takes its place in both ensembles.

## Feature sets
Primary (rainfall, terrain, hydrology, NDVI/soil moisture, land cover) excludes road/settlement features, which double as reporting-bias proxies. `RF_plus_anthro`, `GB_plus_anthro` add road distance/density, settlement distance and built-up; `RF_plus_anthro_roadweighted` adds the road-bias weights. Together with the road-only baseline these are the three reporting-bias experiments. Features absent from the panel are skipped with a warning (listed in the report).

## Run
```
python main.py phase5 --quick      # spatial-block CV + leave-Rudraprayag-out (faster)
python main.py phase5 --save       # all three schemes, then fits full-panel RF/GB/LR/MLP into models/ (with manifest; for demos, NOT evaluation)
python -m pytest -q tests/test_phase5_models.py
```
Outputs: `reports/tables/models_<scheme>.csv`, `models_bootstrap_ci.csv`, `reports/results/phase5_models.md`. Leave-one-year-out trains many models per ensemble (inner folds x MLP); expect it to take long on a laptop, hence `--quick`.

## How to read it
* Ensembles are compared with the BEST single learner by paired block-bootstrap; an interval containing 0 means no demonstrated improvement, and that is a valid finding.
* PR-AUC chance level is ~0.17 on the 1:5 panel. Under 30 test positives = exploratory; leave-Rudraprayag-out will likely be.
* Interpretability (permutation importance, SHAP, partial dependence) and the road-bias/label-accuracy sensitivity (1/5/10 km) belong to Phase 6; importances here are impurity-based and not causal.

## 70/30 hold-out
`python main.py holdout --leaky-compare` adds a grouped 70/30 evaluation of this same model set; see docs/HOLDOUT_70_30.md. Results with sources: docs/RESULTS_TEMPLATE.md.

## Five-model comparison
`python main.py fivemodel` compares RF, XGBoost, MLP, LightGBM and Extra Trees on the same grouped split, with operating thresholds chosen on training data only; see docs/FIVE_MODEL.md.
