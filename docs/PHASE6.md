# Phase 6: evaluation figures, interpretability, bias and label-uncertainty analyses (code only; no results yet)

`python main.py phase6` needs the real merged panel and (for curves/calibration/confusion) the out-of-fold files written by `python main.py phase5`. Everything it produces is **exploratory** and describes association in a sampled panel.

## What it produces (reports/figures, reports/tables, reports/results/phase6_report.md)
| Output | How | Caution |
|---|---|---|
| PR curves, ROC curves, calibration plots, confusion counts | from `oof_<scheme>.csv` (pooled out-of-fold predictions, same rows for every model) | calibration refers to the 1:5 sampled panel, not real-world risk; confusion counts use each model's own alert rule |
| Bootstrap CI tables | `models_bootstrap_ci.csv` (Phase 5) | paired interval containing 0 = no demonstrated improvement |
| Permutation importance (per feature and per group: rainfall, terrain, vegetation, soil moisture, land cover, anthropogenic) | PR-AUC drop on the TEST fold of each spatial CV fold; group permutations shuffle a group jointly | correlated features split credit; read the group view |
| Tree contributions | XGBoost native `pred_contribs` (SHAP-style, no extra package) | descriptive, not causal |
| Partial dependence | manual PDP of the full-panel RF for its top features | marginal averages over unrealistic combinations when features are correlated |
| Road diagnostics | positives vs all / Type A / Type B negatives: medians, share within 0.5 and 1 km, Mann-Whitney | Type A shares the location with its positive, so only Type B is informative on this point |
| Accuracy-subset sensitivity | same model/CV on positives with documented accuracy <= 1/5/10 km (+ their Type A negatives, + all Type B) | most shared-repo rows have NO documented accuracy, so these subsets may be small or empty |
| Label-displacement sensitivity (1/5/10 km) | positives (and their Type A negatives) are moved by exactly r km in a random seeded direction; static terrain/land-cover/OSM features are re-extracted at the new spot; rainfall and optical features stay pixel-scale originals | needs one extra Earth Engine run per radius (below); a drop in PR-AUC as r grows shows dependence on precise locations |

## Extra Earth Engine runs for the displacement test
`python main.py phase6` writes `data/processed/gee_points_jitter_{1,5,10}km.csv`. For each radius r:
```
python gee/10_static_point_features.py --project YOUR_PROJECT --points data/processed/gee_points_jitter_<r>km.csv --prefix static_j<r>km
# download static_j<r>km_{terrain,hydro,landcover,ghsl}.csv into data/external/gee/, then rerun: python main.py phase6
```
OSM features for displaced points are recomputed offline from `data/external/osm/`.

## Answering the reporting-bias question (what to look at together)
1. Road-only logistic vs environmental models (Phase 4/5): if road-only is competitive, labels carry a lot of reporting signal.
2. `RF_plus_anthro` vs `RF_plus_anthro_roadweighted` vs primary RF: does reweighting or dropping road features change performance or importances?
3. Road diagnostics on Type B negatives, and the share of GLC/GSI text mentioning roads (data_real/labels.py has the report for the older pipeline).
4. Displacement sensitivity: a model relying on fine-scale terrain should degrade as labels are displaced; one riding on coarse reporting patterns should not.
No single analysis separates "where slides happen" from "where slides are reported"; the paper must say that, and must not read reporting frequency as occurrence frequency.
