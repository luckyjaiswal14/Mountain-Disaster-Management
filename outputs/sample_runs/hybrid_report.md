# SAMPLE RESULTS ON SYNTHETIC DATA - pipeline test only, NOT findings
Split: strict; sizes {'train': 7376, 'val': 1492, 'test': 2321}

| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |
|---|---|---|---|---|---|---|
| rf | 0.438 [0.359, 0.518] | 0.887 | 0.071 | 0.057 | 0.383 | 0.498 |
| xgb | 0.418 [0.350, 0.484] | 0.880 | 0.070 | 0.040 | 0.400 | 0.479 |
| lstm | 0.360 [0.299, 0.431] | 0.871 | 0.075 | 0.050 | 0.383 | 0.417 |
| cnn | 0.088 [0.078, 0.110] | 0.468 | 0.087 | 0.062 | 0.122 | 0.095 |
| tabular_only(rf+xgb) | 0.434 [0.362, 0.506] | 0.886 | 0.070 | 0.045 | 0.421 | 0.502 |
| tab+lstm | 0.443 [0.363, 0.515] | 0.887 | 0.069 | 0.046 | 0.407 | 0.488 |
| tab+cnn | 0.434 [0.362, 0.507] | 0.886 | 0.064 | 0.021 | 0.421 | 0.502 |
| fusion_gated_equal | 0.443 [0.363, 0.515] | 0.887 | 0.069 | 0.046 | 0.407 | 0.488 |
| fusion_all4_equal | 0.443 [0.363, 0.515] | 0.887 | 0.064 | 0.028 | 0.407 | 0.488 |
| fusion_tuned | 0.430 [0.361, 0.495] | 0.883 | 0.064 | 0.020 | 0.420 | 0.479 |

Paired PR-AUC differences (95% block-bootstrap CI; interval containing 0 = no demonstrated gain):
- lstm minus xgb: [-0.138, -0.003]
- cnn minus xgb: [-0.393, -0.260]
- tab+lstm minus tabular_only(rf+xgb): [-0.007, 0.026]
- tab+cnn minus tabular_only(rf+xgb): [-0.000, 0.000]
- fusion_gated_equal minus tabular_only(rf+xgb): [-0.007, 0.026]
- fusion_gated_equal minus xgb: [-0.001, 0.050]
- fusion_tuned minus fusion_gated_equal: [-0.028, 0.004]

Fusion weights used: {'rf': 0.33, 'xgb': 0.33, 'lstm': 0.33, 'cnn': 0.0}; excluded by validation gate (ROC-AUC < 0.6): ['cnn']; validation ROC-AUC: {'rf': 0.962, 'xgb': 0.968, 'lstm': 0.966, 'cnn': 0.548}. Tuned-weights candidate (NOT used): {'rf': 0.0, 'xgb': 0.5, 'lstm': 0.2, 'cnn': 0.3}

Observed test event rate per category (should rise LOW to CRITICAL): {"LOW": {"n": 697, "event_rate": 0.0}, "MEDIUM": {"n": 607, "event_rate": 0.009884678747940691}, "HIGH": {"n": 682, "event_rate": 0.12023460410557185}, "CRITICAL": {"n": 335, "event_rate": 0.36716417910447763}}
Monotone: True

XGBoost mean |SHAP| (association with model output, not causation): {"rain_30d": 2.024, "rain_3d": 0.868, "rain_7d": 0.674, "rain_15d": 0.668, "slope": 0.403, "elevation": 0.223}
RF permutation importance (val, PR-AUC drop): {"rain_30d": 0.2181, "slope": 0.0514, "rain_3d": 0.0464, "rain_7d": 0.0186, "rain_15d": 0.0165, "soil_moisture": 0.0153}