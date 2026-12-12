# Phase 5: ML, MLP and ensembles (REAL panel; EXPLORATORY unless a note says otherwise)

Same test rows for all models within a scheme; out-of-fold predictions; paired block-bootstrap intervals. Ensembles are not assumed to help: an interval containing 0 means no demonstrated improvement. Probabilities describe the sampled panel (1:5), not real-world risk.

- **spatial_block_cv**: 2632 test rows, 461 test positives -> ok; smallest training fold has 365 positives
- **leave_rudraprayag_out**: 285 test rows, 64 test positives -> ok; smallest training fold has 397 positives

Primary features (21): imerg_rain_1d, imerg_rain_3d, imerg_rain_7d, imerg_rain_15d, imerg_rain_30d, imerg_antecedent_3_29d, imerg_api_k09, elevation, slope, aspect_sin, aspect_cos, curvature_laplacian, twi_approx, stream_dist_m, relief_std_500m, modis_ndvi, modis_ndvi_anomaly, sm_era5_d7, wc_tree_frac, wc_crop_frac, wc_bare_frac

Anthropogenic add-ons: road_dist_km, road_density_km_per_km2, settlement_dist_km, wc_built_frac; skipped (absent): built_surface_frac_2020

## spatial_block_cv

| model                       |    n |   n_pos |   pr_auc |   roc_auc |   brier |   recall_at_20pct_alerts |   precision |   recall |    f1 |
|:----------------------------|-----:|--------:|---------:|----------:|--------:|-------------------------:|------------:|---------:|------:|
| ID_KanungoSharma2014        | 2632 |     461 |    0.568 |     0.836 |   0.107 |                    0.551 |       0.366 |    0.794 | 0.501 |
| ID_SahaBera2024             | 2632 |     461 |    0.565 |     0.837 |   0.107 |                    0.577 |       0.417 |    0.729 | 0.531 |
| Road_only_LR                | 2632 |     461 |    0.288 |     0.71  |   0.229 |                    0.354 |       0.248 |    0.887 | 0.387 |
| Environmental_LR            | 2632 |     461 |    0.624 |     0.849 |   0.151 |                    0.603 |       0.429 |    0.716 | 0.537 |
| RF                          | 2632 |     461 |    0.691 |     0.876 |   0.096 |                    0.659 |       0.66  |    0.542 | 0.595 |
| GB                          | 2632 |     461 |    0.695 |     0.877 |   0.1   |                    0.649 |       0.6   |    0.618 | 0.609 |
| MLP                         | 2632 |     461 |    0.633 |     0.846 |   0.134 |                    0.594 |       0.461 |    0.677 | 0.548 |
| SoftVoting                  | 2632 |     461 |    0.699 |     0.879 |   0.092 |                    0.653 |       0.665 |    0.538 | 0.595 |
| Stacking                    | 2632 |     461 |    0.698 |     0.88  |   0.144 |                    0.659 |       0.443 |    0.796 | 0.569 |
| RF_plus_anthro              | 2632 |     461 |    0.686 |     0.879 |   0.098 |                    0.657 |       0.631 |    0.612 | 0.621 |
| GB_plus_anthro              | 2632 |     461 |    0.711 |     0.883 |   0.098 |                    0.655 |       0.601 |    0.633 | 0.617 |
| RF_plus_anthro_roadweighted | 2632 |     461 |    0.627 |     0.853 |   0.102 |                    0.601 |       0.636 |    0.436 | 0.517 |

## leave_rudraprayag_out

| model                       |   n |   n_pos |   pr_auc |   roc_auc |   brier |   recall_at_20pct_alerts |   precision |   recall |    f1 |
|:----------------------------|----:|--------:|---------:|----------:|--------:|-------------------------:|------------:|---------:|------:|
| ID_KanungoSharma2014        | 285 |      64 |    0.647 |     0.827 |   0.126 |                    0.562 |       0.398 |    0.797 | 0.531 |
| ID_SahaBera2024             | 285 |      64 |    0.638 |     0.82  |   0.127 |                    0.562 |       0.475 |    0.734 | 0.577 |
| Road_only_LR                | 285 |      64 |    0.306 |     0.639 |   0.233 |                    0.297 |       0.294 |    0.828 | 0.434 |
| Environmental_LR            | 285 |      64 |    0.703 |     0.852 |   0.168 |                    0.578 |       0.481 |    0.812 | 0.605 |
| RF                          | 285 |      64 |    0.724 |     0.867 |   0.115 |                    0.578 |       0.673 |    0.578 | 0.622 |
| GB                          | 285 |      64 |    0.707 |     0.868 |   0.145 |                    0.562 |       0.52  |    0.812 | 0.634 |
| MLP                         | 285 |      64 |    0.644 |     0.833 |   0.182 |                    0.516 |       0.448 |    0.812 | 0.578 |
| SoftVoting                  | 285 |      64 |    0.72  |     0.872 |   0.109 |                    0.531 |       0.725 |    0.453 | 0.558 |
| Stacking                    | 285 |      64 |    0.724 |     0.874 |   0.186 |                    0.531 |       0.437 |    0.922 | 0.593 |
| RF_plus_anthro              | 285 |      64 |    0.726 |     0.864 |   0.114 |                    0.609 |       0.684 |    0.609 | 0.645 |
| GB_plus_anthro              | 285 |      64 |    0.702 |     0.861 |   0.13  |                    0.562 |       0.549 |    0.609 | 0.578 |
| RF_plus_anthro_roadweighted | 285 |      64 |    0.701 |     0.848 |   0.113 |                    0.578 |       0.8   |    0.375 | 0.511 |

## PR-AUC block-bootstrap intervals and paired differences

| scheme                                                | model                       | metric   |   point |   ci_low |   ci_high | vs                                        |   no_demonstrated_improvement |
|:------------------------------------------------------|:----------------------------|:---------|--------:|---------:|----------:|:------------------------------------------|------------------------------:|
| spatial_block_cv                                      | ID_KanungoSharma2014        | pr_auc   |   0.568 |    0.51  |     0.623 |                                           |                           nan |
| spatial_block_cv                                      | ID_SahaBera2024             | pr_auc   |   0.565 |    0.504 |     0.622 |                                           |                           nan |
| spatial_block_cv                                      | ID_SahaBera2024             | pr_auc   |  -0.003 |   -0.01  |     0.004 | paired difference vs ID_KanungoSharma2014 |                             1 |
| spatial_block_cv                                      | Road_only_LR                | pr_auc   |   0.288 |    0.271 |     0.302 |                                           |                           nan |
| spatial_block_cv                                      | Road_only_LR                | pr_auc   |  -0.279 |   -0.334 |    -0.227 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | Environmental_LR            | pr_auc   |   0.624 |    0.569 |     0.674 |                                           |                           nan |
| spatial_block_cv                                      | Environmental_LR            | pr_auc   |   0.056 |    0.031 |     0.08  | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | RF                          | pr_auc   |   0.691 |    0.64  |     0.74  |                                           |                           nan |
| spatial_block_cv                                      | RF                          | pr_auc   |   0.123 |    0.094 |     0.153 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | GB                          | pr_auc   |   0.695 |    0.649 |     0.74  |                                           |                           nan |
| spatial_block_cv                                      | GB                          | pr_auc   |   0.127 |    0.093 |     0.163 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | MLP                         | pr_auc   |   0.633 |    0.581 |     0.687 |                                           |                           nan |
| spatial_block_cv                                      | MLP                         | pr_auc   |   0.065 |    0.035 |     0.095 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | SoftVoting                  | pr_auc   |   0.699 |    0.649 |     0.745 |                                           |                           nan |
| spatial_block_cv                                      | SoftVoting                  | pr_auc   |   0.131 |    0.098 |     0.166 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | Stacking                    | pr_auc   |   0.698 |    0.649 |     0.743 |                                           |                           nan |
| spatial_block_cv                                      | Stacking                    | pr_auc   |   0.13  |    0.099 |     0.163 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | RF_plus_anthro              | pr_auc   |   0.686 |    0.635 |     0.735 |                                           |                           nan |
| spatial_block_cv                                      | RF_plus_anthro              | pr_auc   |   0.118 |    0.086 |     0.152 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | GB_plus_anthro              | pr_auc   |   0.711 |    0.66  |     0.755 |                                           |                           nan |
| spatial_block_cv                                      | GB_plus_anthro              | pr_auc   |   0.143 |    0.106 |     0.18  | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv                                      | RF_plus_anthro_roadweighted | pr_auc   |   0.627 |    0.566 |     0.682 |                                           |                           nan |
| spatial_block_cv                                      | RF_plus_anthro_roadweighted | pr_auc   |   0.059 |    0.027 |     0.09  | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv (ensembles vs best single = GB)      | SoftVoting                  | pr_auc   |   0.699 |    0.649 |     0.745 |                                           |                           nan |
| spatial_block_cv (ensembles vs best single = GB)      | SoftVoting                  | pr_auc   |   0.004 |   -0.007 |     0.014 | paired difference vs GB                   |                             1 |
| spatial_block_cv (ensembles vs best single = GB)      | Stacking                    | pr_auc   |   0.698 |    0.649 |     0.743 |                                           |                           nan |
| spatial_block_cv (ensembles vs best single = GB)      | Stacking                    | pr_auc   |   0.003 |   -0.01  |     0.015 | paired difference vs GB                   |                             1 |
| spatial_block_cv (ensembles vs best single = GB)      | GB                          | pr_auc   |   0.695 |    0.649 |     0.74  |                                           |                           nan |
| leave_rudraprayag_out                                 | ID_KanungoSharma2014        | pr_auc   |   0.647 |    0.493 |     0.805 |                                           |                           nan |
| leave_rudraprayag_out                                 | ID_SahaBera2024             | pr_auc   |   0.638 |    0.484 |     0.806 |                                           |                           nan |
| leave_rudraprayag_out                                 | ID_SahaBera2024             | pr_auc   |  -0.009 |   -0.034 |     0.02  | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out                                 | Road_only_LR                | pr_auc   |   0.306 |    0.252 |     0.321 |                                           |                           nan |
| leave_rudraprayag_out                                 | Road_only_LR                | pr_auc   |  -0.341 |   -0.504 |    -0.207 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | Environmental_LR            | pr_auc   |   0.703 |    0.544 |     0.829 |                                           |                           nan |
| leave_rudraprayag_out                                 | Environmental_LR            | pr_auc   |   0.056 |    0.003 |     0.09  | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | RF                          | pr_auc   |   0.724 |    0.588 |     0.84  |                                           |                           nan |
| leave_rudraprayag_out                                 | RF                          | pr_auc   |   0.077 |    0.009 |     0.125 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | GB                          | pr_auc   |   0.707 |    0.57  |     0.832 |                                           |                           nan |
| leave_rudraprayag_out                                 | GB                          | pr_auc   |   0.06  |   -0.017 |     0.136 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out                                 | MLP                         | pr_auc   |   0.644 |    0.484 |     0.809 |                                           |                           nan |
| leave_rudraprayag_out                                 | MLP                         | pr_auc   |  -0.003 |   -0.042 |     0.053 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out                                 | SoftVoting                  | pr_auc   |   0.72  |    0.593 |     0.837 |                                           |                           nan |
| leave_rudraprayag_out                                 | SoftVoting                  | pr_auc   |   0.073 |    0.003 |     0.142 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | Stacking                    | pr_auc   |   0.724 |    0.585 |     0.843 |                                           |                           nan |
| leave_rudraprayag_out                                 | Stacking                    | pr_auc   |   0.077 |    0.002 |     0.147 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | RF_plus_anthro              | pr_auc   |   0.726 |    0.577 |     0.843 |                                           |                           nan |
| leave_rudraprayag_out                                 | RF_plus_anthro              | pr_auc   |   0.079 |    0.011 |     0.129 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out                                 | GB_plus_anthro              | pr_auc   |   0.702 |    0.541 |     0.841 |                                           |                           nan |
| leave_rudraprayag_out                                 | GB_plus_anthro              | pr_auc   |   0.055 |   -0.029 |     0.137 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out                                 | RF_plus_anthro_roadweighted | pr_auc   |   0.701 |    0.537 |     0.833 |                                           |                           nan |
| leave_rudraprayag_out                                 | RF_plus_anthro_roadweighted | pr_auc   |   0.054 |   -0.021 |     0.121 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out (ensembles vs best single = RF) | SoftVoting                  | pr_auc   |   0.72  |    0.593 |     0.837 |                                           |                           nan |
| leave_rudraprayag_out (ensembles vs best single = RF) | SoftVoting                  | pr_auc   |  -0.004 |   -0.023 |     0.03  | paired difference vs RF                   |                             1 |
| leave_rudraprayag_out (ensembles vs best single = RF) | Stacking                    | pr_auc   |   0.724 |    0.585 |     0.843 |                                           |                           nan |
| leave_rudraprayag_out (ensembles vs best single = RF) | Stacking                    | pr_auc   |  -0.001 |   -0.021 |     0.026 | paired difference vs RF                   |                             1 |
| leave_rudraprayag_out (ensembles vs best single = RF) | RF                          | pr_auc   |   0.724 |    0.588 |     0.84  |                                           |                           nan |
