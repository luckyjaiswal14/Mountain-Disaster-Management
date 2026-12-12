# Phase 6: evaluation figures, interpretability and bias analyses (EXPLORATORY)

All figures use out-of-fold predictions on the sampled panel. Interpretability describes association, not causation. Whether the model learns environment or reporting cannot be settled by one analysis: read the road-only vs environmental vs reweighted comparisons (Phase 5), the road diagnostics and the displacement runs together.

- confusion counts at each model's native alert rule: reports/tables/confusion_leave_rudraprayag_out.csv
- confusion counts at each model's native alert rule: reports/tables/confusion_spatial_block_cv.csv
- Importances and partial dependence come from models fit for description; they show association with the sampled labels, not causes.
- road-distance contrasts: reports/tables/bias_road_diagnostics.csv (positives closer to roads than Type A negatives is impossible by construction: same place)
- accuracy subsets: only positives with a documented location accuracy can be filtered; undocumented ones (e.g. all shared-repo GSI rows) cannot, so these rows may be empty.
- label-displacement runs still needed for 1 km, 5 km, 10 km: run `python gee/10_static_point_features.py --project P --points data/processed/gee_points_jitter_<km>km.csv --prefix static_j<km>km` and download the exports.

## Label-location sensitivity (spatial-block CV, GB primary features, block-bootstrap CI)

|    n |   n_pos |   pr_auc |   ci_low |   ci_high | setting                            |
|-----:|--------:|---------:|---------:|----------:|:-----------------------------------|
| 1336 |      27 |    0.199 |    0.119 |     0.36  | documented accuracy <= 1 km        |
| 1477 |      74 |    0.387 |    0.305 |     0.482 | documented accuracy <= 5 km        |
| 1532 |      93 |    0.346 |    0.281 |     0.417 | documented accuracy <= 10 km       |
| 2632 |     461 |    0.698 |    0.648 |     0.741 | all (accuracy mostly undocumented) |
| 2632 |     461 |    0.698 |    0.648 |     0.741 | original labels (0 km)             |

## Files

- pr_curves_leave_rudraprayag_out.png
- roc_curves_leave_rudraprayag_out.png
- calibration_leave_rudraprayag_out.png
- pr_curves_spatial_block_cv.png
- roc_curves_spatial_block_cv.png
- calibration_spatial_block_cv.png
- perm_importance_RF.png
- perm_importance_groups_RF.png
- perm_importance_GB.png
- perm_importance_groups_GB.png
- partial_dependence.png
- bias_sensitivity.png
