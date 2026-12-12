# Phase 4: baselines (code only; no results exist yet)

Runs only on the real merged panel (`data/processed/panel_features.csv`, produced by `python main.py phase3` after your exports land). `python main.py phase4` refuses to run without it and never fabricates data.

## Verified facts about the published thresholds
| Paper | Equation | Units | Data | Verified |
|---|---|---|---|---|
| Kanungo & Sharma (2014), Landslides 11:629-638, doi:10.1007/s10346-013-0438-9 | I = 1.82 D^-0.23 | I mm/h, D hours | 81 events (I-D), 128 events (antecedent), Chamoli-Joshimath, 2009-2012, **daily** rainfall | from the abstract page; full text not read |
| same, antecedent minima | 10-day >= 55 mm; 20-day >= 185 mm | mm | all 128 events | abstract; exact window definition NOT verified |
| Saha & Bera (2024), Geosystems and Geoenvironment 3(3):100285 | I = 1.38 D^-0.126 (as you gave it) | **not verified** (mm/h and hours assumed) | Dehradun, Rudraprayag, Tehri, Uttarkashi; event count/source not seen | abstract only; please read the paper |

Consequences: the 1 day threshold is 0.876 mm/h (21 mm/day), matching the abstract's 0.87 mm/h. Our rainfall is a daily satellite pixel mean, so I = cumulative mm / (24 D) is a mean intensity, not an hourly peak; thresholds from gauges are not like-for-like with 5-10 km pixels. Only D = 1, 3, 7 days are scored by default (15/30 d are extrapolations). Saha & Bera rows are flagged provisional in every report.

## Models (src/models/)
* `rainfall_threshold.py`: exceedance ratio max_D I_obs/I_thr (score; >= 1 = alert); optional training-fold logistic calibration for Brier; `AntecedentRule` (10/20-day minima, AND/OR).
* `baselines.py`: road-only logistic (log1p road distance), environmental logistic (rain + terrain; median imputation and scaling inside the pipeline, per fold), `SusceptibilityPrior` (needs a `susceptibility` column sampled from a published map you choose; static ranking, not an early-warning model).
* `evaluation/`: PR-AUC (primary), ROC-AUC, precision/recall/F1, Brier, recall at a 20 % alert rate, calibration table; spatial-block CV (10 km blocks), leave-one-year-out, leave-Rudraprayag-out; spatial-block bootstrap CIs and paired differences vs the Kanungo & Sharma threshold (a CI containing 0 means "no demonstrated improvement"); < 30 test positives is labelled EXPLORATORY.

## Run (after exports)
```
python main.py phase3      # merge exports into panel_features.csv
python main.py phase4      # -> reports/tables/baseline_*.csv, baseline_bootstrap_ci.csv, reports/results/phase4_baselines.md
python -m pytest -q tests/test_phase4_baselines.py
```

## Read the output carefully
* PR-AUC chance level on the sampled panel is about 0.17 (1 positive : 5 negatives), not 0.
* Type A negatives share static features with their positive, so the road-only and static models cannot separate them; per-type results are a Phase 6 item.
* The road-only baseline is a reporting-bias detector: if it matches the environmental model, the labels mostly say where slides are reported.
* Leave-Rudraprayag-out can still have spatial neighbours across the district border; one storm (2013-06-16) dominates the positives.
