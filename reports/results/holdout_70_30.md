# Phase 5b: 70/30 hold-out evaluation (REAL panel; EXPLORATORY)

Split: **70 % train / 30 % test, GROUPED**. Groups = connected sets of rows sharing a 10 km block, plus positives within 1 day(s) of each other when that date-cluster spans <= 3 blocks. 292 groups; largest holds 570 rows (22%). Seed 42.

- train: 1843 rows, 323 events; test: 789 rows (30.0%), 138 events (29.9% of all events).
- Verified in code: **no 10 km block appears in both sets** (the run aborts otherwise), and compact date-clusters are not split.
- Known limit: a regional storm (2013-06-16 holds about a quarter of all events, across ~44 blocks) cannot be kept whole without leaving no usable test set, so it is split by block. 63% of test events have a training event on the same or adjacent day (different block): the test set is spatially disjoint but NOT temporally independent of training.
- Imputation, scaling, hyper-parameter tuning, ensemble weights and stacking meta-data were fitted on the training 70 % only. The test 30 % was scored once.
- Alerts: probability >= 0.5 (Phase 5 rule; I-D threshold for rainfall baselines). No threshold was tuned on the test set. Brier needs probabilities (n/a for the I-D scores).
- Intervals: 95 % percentile **block bootstrap** over test blocks (500 resamples). With a single split the interval reflects test-sample noise only, NOT the variance from choosing a different split; spatial-block CV (Phase 5) remains the more stable estimate.

Negatives are sampled non-events; chance-level PR-AUC is about the test positive share (138/789 = 0.17). Probabilities describe the sampled panel, not real-world risk.

## Grouped 70/30 test results (point [95 % CI])

| model                       | pr_auc               | roc_auc              | brier                | precision            | recall               | f1                   |
|:----------------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| ID_KanungoSharma2014        | 0.495 [0.412, 0.591] | 0.798 [0.762, 0.838] | 0.115 [0.090, 0.138] | 0.340 [0.276, 0.389] | 0.754 [0.692, 0.822] | 0.468 [0.400, 0.516] |
| ID_SahaBera2024             | 0.491 [0.410, 0.586] | 0.800 [0.765, 0.840] | 0.115 [0.090, 0.137] | 0.384 [0.313, 0.439] | 0.710 [0.631, 0.792] | 0.499 [0.428, 0.551] |
| Road_only_LR                | 0.287 [0.239, 0.309] | 0.706 [0.671, 0.745] | 0.230 [0.210, 0.245] | 0.245 [0.194, 0.273] | 0.884 [0.774, 0.943] | 0.384 [0.310, 0.421] |
| Environmental_LR            | 0.562 [0.487, 0.644] | 0.809 [0.771, 0.848] | 0.161 [0.131, 0.188] | 0.393 [0.327, 0.479] | 0.623 [0.549, 0.712] | 0.482 [0.416, 0.555] |
| RF                          | 0.640 [0.550, 0.708] | 0.850 [0.809, 0.878] | 0.098 [0.072, 0.118] | 0.761 [0.649, 0.914] | 0.370 [0.268, 0.473] | 0.498 [0.390, 0.607] |
| GB                          | 0.646 [0.555, 0.717] | 0.853 [0.817, 0.881] | 0.115 [0.092, 0.135] | 0.521 [0.429, 0.576] | 0.630 [0.508, 0.705] | 0.570 [0.476, 0.618] |
| MLP                         | 0.574 [0.487, 0.656] | 0.819 [0.787, 0.857] | 0.152 [0.121, 0.178] | 0.418 [0.353, 0.487] | 0.667 [0.596, 0.737] | 0.514 [0.454, 0.571] |
| SoftVoting                  | 0.662 [0.574, 0.725] | 0.853 [0.817, 0.886] | 0.103 [0.076, 0.122] | 0.619 [0.559, 0.708] | 0.529 [0.432, 0.604] | 0.570 [0.499, 0.627] |
| Stacking                    | 0.646 [0.557, 0.716] | 0.850 [0.816, 0.882] | 0.148 [0.120, 0.171] | 0.436 [0.358, 0.486] | 0.739 [0.629, 0.807] | 0.548 [0.464, 0.595] |
| RF_plus_anthro              | 0.630 [0.542, 0.706] | 0.854 [0.820, 0.884] | 0.105 [0.080, 0.125] | 0.618 [0.545, 0.731] | 0.551 [0.474, 0.627] | 0.582 [0.522, 0.649] |
| GB_plus_anthro              | 0.656 [0.572, 0.725] | 0.862 [0.830, 0.894] | 0.116 [0.089, 0.138] | 0.523 [0.464, 0.575] | 0.652 [0.565, 0.716] | 0.581 [0.521, 0.621] |
| RF_plus_anthro_roadweighted | 0.633 [0.539, 0.711] | 0.844 [0.810, 0.878] | 0.098 [0.073, 0.118] | 0.735 [0.627, 0.869] | 0.362 [0.261, 0.477] | 0.485 [0.375, 0.611] |

## Paired PR-AUC differences, ensembles vs best single learner

An interval containing 0 means no demonstrated improvement.

| split                                                   | model      | metric   |   point |   ci_low |   ci_high | vs                      |   no_demonstrated_improvement |
|:--------------------------------------------------------|:-----------|:---------|--------:|---------:|----------:|:------------------------|------------------------------:|
| grouped_70_30 (ensembles vs best single = GB)           | SoftVoting | pr_auc   |   0.662 |    0.574 |     0.725 |                         |                           nan |
| grouped_70_30 (ensembles vs best single = GB)           | SoftVoting | pr_auc   |   0.016 |    0.002 |     0.028 | paired difference vs GB |                             0 |
| grouped_70_30 (ensembles vs best single = GB)           | Stacking   | pr_auc   |   0.646 |    0.557 |     0.716 |                         |                           nan |
| grouped_70_30 (ensembles vs best single = GB)           | Stacking   | pr_auc   |   0.001 |   -0.017 |     0.017 | paired difference vs GB |                             1 |
| grouped_70_30 (ensembles vs best single = GB)           | GB         | pr_auc   |   0.646 |    0.555 |     0.717 |                         |                           nan |
| random_rows_70_30_LEAKY (ensembles vs best single = GB) | SoftVoting | pr_auc   |   0.727 |    0.653 |     0.791 |                         |                           nan |
| random_rows_70_30_LEAKY (ensembles vs best single = GB) | SoftVoting | pr_auc   |   0.007 |   -0.01  |     0.029 | paired difference vs GB |                             1 |
| random_rows_70_30_LEAKY (ensembles vs best single = GB) | Stacking   | pr_auc   |   0.72  |    0.645 |     0.785 |                         |                           nan |
| random_rows_70_30_LEAKY (ensembles vs best single = GB) | Stacking   | pr_auc   |  -0.001 |   -0.016 |     0.018 | paired difference vs GB |                             1 |
| random_rows_70_30_LEAKY (ensembles vs best single = GB) | GB         | pr_auc   |   0.72  |    0.635 |     0.787 |                         |                           nan |

## LEAKY comparison: random row split (do not report as performance)

A random 70/30 row split puts 239 of 331 blocks on both sides, and same-storm events on both sides. Differences from the grouped table above indicate how much a naive split would inflate scores.

| model                       | pr_auc               | roc_auc              | brier                | precision            | recall               | f1                   |
|:----------------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| ID_KanungoSharma2014        | 0.524 [0.437, 0.606] | 0.829 [0.793, 0.858] | 0.110 [0.095, 0.126] | 0.365 [0.312, 0.418] | 0.797 [0.718, 0.862] | 0.501 [0.439, 0.555] |
| ID_SahaBera2024             | 0.528 [0.443, 0.614] | 0.830 [0.795, 0.858] | 0.110 [0.095, 0.126] | 0.410 [0.353, 0.464] | 0.725 [0.633, 0.800] | 0.524 [0.465, 0.570] |
| Road_only_LR                | 0.310 [0.264, 0.361] | 0.701 [0.657, 0.746] | 0.223 [0.208, 0.236] | 0.248 [0.213, 0.278] | 0.855 [0.776, 0.920] | 0.384 [0.340, 0.423] |
| Environmental_LR            | 0.604 [0.518, 0.685] | 0.851 [0.817, 0.883] | 0.150 [0.133, 0.168] | 0.441 [0.383, 0.504] | 0.732 [0.644, 0.806] | 0.550 [0.490, 0.610] |
| RF                          | 0.720 [0.640, 0.783] | 0.890 [0.859, 0.917] | 0.092 [0.080, 0.105] | 0.685 [0.614, 0.771] | 0.630 [0.524, 0.712] | 0.657 [0.580, 0.718] |
| GB                          | 0.720 [0.635, 0.787] | 0.888 [0.856, 0.916] | 0.096 [0.079, 0.112] | 0.605 [0.540, 0.681] | 0.667 [0.559, 0.753] | 0.634 [0.559, 0.699] |
| MLP                         | 0.606 [0.505, 0.700] | 0.842 [0.801, 0.877] | 0.144 [0.123, 0.164] | 0.434 [0.373, 0.496] | 0.688 [0.587, 0.771] | 0.532 [0.466, 0.590] |
| SoftVoting                  | 0.727 [0.653, 0.791] | 0.891 [0.859, 0.919] | 0.084 [0.071, 0.100] | 0.758 [0.663, 0.856] | 0.522 [0.396, 0.621] | 0.618 [0.511, 0.697] |
| Stacking                    | 0.720 [0.645, 0.785] | 0.890 [0.859, 0.920] | 0.144 [0.127, 0.160] | 0.447 [0.398, 0.495] | 0.819 [0.744, 0.878] | 0.578 [0.529, 0.620] |
| RF_plus_anthro              | 0.709 [0.638, 0.772] | 0.891 [0.859, 0.916] | 0.093 [0.080, 0.106] | 0.641 [0.571, 0.720] | 0.594 [0.476, 0.684] | 0.617 [0.537, 0.676] |
| GB_plus_anthro              | 0.705 [0.631, 0.771] | 0.888 [0.858, 0.913] | 0.108 [0.093, 0.125] | 0.542 [0.481, 0.603] | 0.696 [0.585, 0.776] | 0.610 [0.542, 0.663] |
| RF_plus_anthro_roadweighted | 0.713 [0.631, 0.777] | 0.882 [0.849, 0.912] | 0.088 [0.075, 0.102] | 0.831 [0.750, 0.924] | 0.428 [0.316, 0.528] | 0.565 [0.455, 0.647] |

## Reading this honestly

- This is one split of 2.6k rows with few independent event clusters; treat differences below ~0.05 PR-AUC as noise unless the paired interval excludes 0.
- Location accuracy: the Phase 6 label-displacement analysis shows PR-AUC falls on events with accuracy <= 5 km; the headline numbers mix coarse and precise labels.
- Reporting bias: road/settlement features are reporting proxies (see `GB_plus_anthro` vs `GB` and `Road_only_LR`).
