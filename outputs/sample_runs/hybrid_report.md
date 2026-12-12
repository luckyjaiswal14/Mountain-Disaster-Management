# SAMPLE RESULTS ON SYNTHETIC DATA - pipeline test only, NOT findings
Split: strict; sizes {'train': 7376, 'val': 1492, 'test': 2321}

| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |
|---|---|---|---|---|---|---|
| rf | 0.439 [0.368, 0.501] | 0.888 | 0.071 | 0.057 | 0.382 | 0.507 |
| xgb | 0.421 [0.367, 0.476] | 0.880 | 0.071 | 0.045 | 0.412 | 0.483 |
| lstm | 0.360 [0.307, 0.419] | 0.871 | 0.075 | 0.050 | 0.383 | 0.417 |
| cnn | 0.086 [0.080, 0.105] | 0.468 | 0.087 | 0.062 | 0.118 | 0.100 |
| tabular_only(rf+xgb) | 0.442 [0.370, 0.499] | 0.886 | 0.070 | 0.047 | 0.420 | 0.502 |
| tab+lstm | 0.448 [0.381, 0.511] | 0.887 | 0.069 | 0.047 | 0.408 | 0.493 |
| tab+cnn | 0.442 [0.370, 0.499] | 0.886 | 0.064 | 0.018 | 0.422 | 0.502 |
| fusion_gated_equal | 0.448 [0.381, 0.511] | 0.887 | 0.069 | 0.047 | 0.408 | 0.493 |
| fusion_all4_equal | 0.448 [0.381, 0.511] | 0.887 | 0.065 | 0.028 | 0.408 | 0.493 |
| fusion_tuned | 0.442 [0.370, 0.499] | 0.886 | 0.070 | 0.047 | 0.420 | 0.502 |

Paired PR-AUC differences (95% block-bootstrap CI; interval containing 0 = no demonstrated gain):
- lstm minus xgb: [-0.129, -0.018]
- cnn minus xgb: [-0.392, -0.284]
- tab+lstm minus tabular_only(rf+xgb): [-0.008, 0.019]
- tab+cnn minus tabular_only(rf+xgb): [-0.000, 0.000]
- fusion_gated_equal minus tabular_only(rf+xgb): [-0.008, 0.019]
- fusion_gated_equal minus xgb: [0.004, 0.045]
- fusion_tuned minus fusion_gated_equal: [-0.019, 0.008]

Fusion weights used: {'rf': 0.33, 'xgb': 0.33, 'lstm': 0.33, 'cnn': 0.0}; excluded by validation gate (ROC-AUC < 0.6): ['cnn']; validation ROC-AUC: {'rf': 0.963, 'xgb': 0.968, 'lstm': 0.966, 'cnn': 0.55}. Tuned-weights candidate (NOT used): {'rf': 0.5, 'xgb': 0.5, 'lstm': 0.0, 'cnn': 0.0}

Observed test event rate per category (should rise LOW to CRITICAL): {"LOW": {"n": 694, "event_rate": 0.0}, "MEDIUM": {"n": 607, "event_rate": 0.009884678747940691}, "HIGH": {"n": 688, "event_rate": 0.12063953488372094}, "CRITICAL": {"n": 332, "event_rate": 0.3674698795180723}}
Monotone: True

XGBoost mean |SHAP| (association with model output, not causation): {"rain_30d": 2.003, "rain_3d": 0.912, "rain_15d": 0.804, "rain_7d": 0.567, "slope": 0.36, "elevation": 0.273}
RF permutation importance (val, PR-AUC drop): {"rain_30d": 0.2199, "slope": 0.0518, "rain_3d": 0.045, "rain_15d": 0.0206, "rain_7d": 0.0195, "soil_moisture": 0.0161}