# SAMPLE RESULTS ON SYNTHETIC DATA - pipeline test only, NOT findings

## Split: time  (sizes {'train': 22812, 'val': 8380, 'test': 9458})

| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |
|---|---|---|---|---|---|---|
| B0_rain_only|rf | 0.448 [0.415, 0.484] | 0.868 | 0.072 | 0.044 | 0.434 | 0.456 |
| B0_rain_only|xgb | 0.454 [0.418, 0.491] | 0.870 | 0.068 | 0.025 | 0.416 | 0.462 |
| B1_rain_terrain|rf | 0.471 [0.430, 0.509] | 0.880 | 0.070 | 0.041 | 0.420 | 0.455 |
| B1_rain_terrain|xgb | 0.477 [0.439, 0.513] | 0.880 | 0.067 | 0.026 | 0.471 | 0.461 |
| B2_plus_soil_seismic|rf | 0.471 [0.431, 0.509] | 0.878 | 0.070 | 0.039 | 0.455 | 0.461 |
| B2_plus_soil_seismic|xgb | 0.476 [0.441, 0.513] | 0.880 | 0.067 | 0.024 | 0.465 | 0.461 |
| B3_full|rf | 0.468 [0.432, 0.512] | 0.883 | 0.071 | 0.047 | 0.438 | 0.462 |
| B3_full|xgb | 0.476 [0.437, 0.514] | 0.882 | 0.066 | 0.013 | 0.445 | 0.459 |
| B4_terrain_anthro_no_rain|rf | 0.117 [0.107, 0.133] | 0.555 | 0.091 | 0.065 | 0.110 | 0.134 |
| B4_terrain_anthro_no_rain|xgb | 0.143 [0.127, 0.162] | 0.602 | 0.091 | 0.065 | 0.166 | 0.171 |

Paired B3 - B1 PR-AUC difference, 95% block-bootstrap CI (interval containing 0 = no demonstrated gain): {"rf": [-0.016, 0.013], "xgb": [-0.013, 0.013]}

## Split: space  (sizes {'train': 15176, 'val': 8517, 'test': 11489})

| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |
|---|---|---|---|---|---|---|
| B0_rain_only|rf | 0.873 [0.862, 0.885] | 0.963 | 0.051 | 0.027 | 0.785 | 0.573 |
| B0_rain_only|xgb | 0.878 [0.868, 0.890] | 0.967 | 0.049 | 0.012 | 0.789 | 0.573 |
| B1_rain_terrain|rf | 0.882 [0.871, 0.894] | 0.968 | 0.048 | 0.009 | 0.795 | 0.572 |
| B1_rain_terrain|xgb | 0.884 [0.873, 0.896] | 0.969 | 0.048 | 0.007 | 0.793 | 0.573 |
| B2_plus_soil_seismic|rf | 0.882 [0.870, 0.894] | 0.967 | 0.048 | 0.009 | 0.797 | 0.572 |
| B2_plus_soil_seismic|xgb | 0.885 [0.875, 0.896] | 0.969 | 0.048 | 0.008 | 0.792 | 0.572 |
| B3_full|rf | 0.884 [0.872, 0.898] | 0.969 | 0.047 | 0.008 | 0.795 | 0.573 |
| B3_full|xgb | 0.887 [0.875, 0.900] | 0.970 | 0.047 | 0.007 | 0.798 | 0.572 |
| B4_terrain_anthro_no_rain|rf | 0.206 [0.190, 0.226] | 0.582 | 0.135 | 0.004 | 0.296 | 0.151 |
| B4_terrain_anthro_no_rain|xgb | 0.204 [0.190, 0.222] | 0.579 | 0.135 | 0.004 | 0.293 | 0.150 |

Paired B3 - B1 PR-AUC difference, 95% block-bootstrap CI (interval containing 0 = no demonstrated gain): {"rf": [-0.002, 0.006], "xgb": [0.0, 0.006]}

## Split: strict  (sizes {'train': 7376, 'val': 1492, 'test': 2321})

| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |
|---|---|---|---|---|---|---|
| B0_rain_only|rf | 0.416 [0.341, 0.480] | 0.866 | 0.072 | 0.047 | 0.411 | 0.436 |
| B0_rain_only|xgb | 0.420 [0.346, 0.487] | 0.860 | 0.070 | 0.044 | 0.370 | 0.455 |
| B1_rain_terrain|rf | 0.442 [0.366, 0.516] | 0.879 | 0.072 | 0.052 | 0.401 | 0.493 |
| B1_rain_terrain|xgb | 0.423 [0.358, 0.490] | 0.875 | 0.070 | 0.041 | 0.407 | 0.474 |
| B2_plus_soil_seismic|rf | 0.443 [0.367, 0.521] | 0.880 | 0.070 | 0.045 | 0.423 | 0.460 |
| B2_plus_soil_seismic|xgb | 0.426 [0.360, 0.491] | 0.875 | 0.070 | 0.044 | 0.414 | 0.469 |
| B3_full|rf | 0.438 [0.359, 0.518] | 0.887 | 0.071 | 0.057 | 0.383 | 0.498 |
| B3_full|xgb | 0.418 [0.350, 0.484] | 0.880 | 0.070 | 0.040 | 0.400 | 0.479 |
| B4_terrain_anthro_no_rain|rf | 0.128 [0.106, 0.167] | 0.586 | 0.086 | 0.062 | 0.174 | 0.185 |
| B4_terrain_anthro_no_rain|xgb | 0.114 [0.096, 0.142] | 0.574 | 0.086 | 0.062 | 0.153 | 0.142 |

Paired B3 - B1 PR-AUC difference, 95% block-bootstrap CI (interval containing 0 = no demonstrated gain): {"rf": [-0.031, 0.03], "xgb": [-0.042, 0.034]}
