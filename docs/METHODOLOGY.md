# Methodology draft (paper-ready skeleton)

**Status: methods are written from the implemented code; every result is a placeholder marked `[[FILL ...]]`. No number below comes from a run.** Citations marked *[verify]* were written from memory or from an abstract page and must be checked against the source before submission.

## Title
Early Disaster Prediction System for Mountain Regions Using Anthropogenic and Environmental Indicators: an event-day landslide occurrence classification study in the Garhwal Himalaya

## Abstract
[[FILL after results: data size, validation scheme, headline PR-AUC with block-bootstrap interval next to the I-D threshold baseline, and an explicit statement if no improvement is demonstrated.]]

## 1. Introduction
Rainfall intensity-duration (I-D) thresholds are the standard empirical tool for landslide initiation in the Himalaya (Kanungo and Sharma, 2014). This study asks a narrower, testable question: on a dated Uttarakhand inventory, do machine-learning and ensemble classifiers that add terrain, vegetation, land-cover and human-activity indicators discriminate landslide event days from season-matched non-event observations better than published I-D thresholds and simple statistical baselines, and do they generalise to Rudraprayag district? The task is **event-day occurrence classification**, not forecasting. No lead time is claimed, because no leakage-free forecasting experiment is implemented.

## 2. Study area
Training region: Garhwal division (Chamoli, Dehradun, Haridwar, Pauri Garhwal, Rudraprayag, Tehri Garhwal, Uttarkashi). Transfer-test region: Rudraprayag district. District boundaries: geoBoundaries gbOpen India ADM2 (ODbL 1.0; attribute and keep the licence) *[verify citation: Runfola et al., 2020, PLOS ONE]*. [[FILL: area, elevation range, monsoon climate, road network context.]]

## 3. Data
### 3.1 Landslide inventory
Sources investigated: NASA Global Landslide Catalog / COOLR; the shared repository `Suraj-Raj-7/landslide-prediction-system` (GSI Bhusanket records plus a NASA GLC mirror; no licence file, permission and citation required); ISRO/NRSC Landslide Atlas and GSI Bhukosh (dated records not yet obtained). Each record keeps: event id, date, coordinates, district, source, location accuracy, description, trigger, provenance (file hash, upstream commit, ingestion date) and licence status. Missing values are never filled in; unknown accuracy and trigger stay unknown. Duplicates are flagged (not deleted) when two records from different sources share a date and lie within 2 km, or when one source repeats a record within 0.1 km on the same day; the sensitivity of the duplicate count to these choices is reported. Triggers are classified only from documented labels (rain / non-rain / unknown).
[[FILL: Table 1 from `reports/results/data_audit.md`: records per source, dated, geolocated, duplicates, Garhwal, Rudraprayag, accuracy distribution, missing values.]]

### 3.2 Decision gate
Working feasibility rules (project thresholds, not statistical standards): at least 150 pooled Garhwal positives to proceed with the planned experiments; at least 50 Rudraprayag positives for a substantial independent district evaluation, otherwise Rudraprayag is an interpreted-with-care transfer test; fewer than 30 independent test positives is exploratory. The gate was evaluated under three definitions of "verified" (permissive, documented accuracy, documented rain trigger). [[FILL: gate outcome per scenario and the scenario adopted, with justification.]] Records are clustered in time (one storm can contribute a large share), so the number of independent (date x 10 km) clusters is reported next to the raw count.

### 3.3 Predictors
| Group | Variables | Source / note |
|---|---|---|
| Rainfall | event-day, 3/7/15/30-day totals, mean intensity, antecedent (days t-3..t-29), API (k=0.9) | GPM IMERG V07 and CHIRPS daily (Funk et al., 2015); windows end on the event day; UTC days |
| Terrain | elevation, slope, aspect (sin/cos), curvature (Laplacian proxy), relief SD, TWI (approx.), stream distance | Copernicus GLO-30, MERIT Hydro |
| Vegetation / soil | NDVI, EVI, Landsat NDVI/NBR/NDMI/BSI, NDVI anomaly, ERA5-Land soil moisture | optical composites end 30 days before the date |
| Land cover | tree/shrub/grass/crop/built/bare/snow/water fractions (500 m), GHSL built surface | ESA WorldCover 2021, GHSL 2020: single-year snapshots, treated as static context |
| Anthropogenic | road distance, road density, settlement distance, settlements within 5 km | OpenStreetMap snapshot (ODbL); current snapshot applied to all dates |
Lithology and a static susceptibility prior were not obtained. [[FILL if obtained.]]

## 4. Panel construction and leakage prevention
Binary target: 1 = documented landslide occurrence (event location and date); 0 = sampled non-event observation (not a confirmed absence). Five negatives per positive: Type A (same place, different date) and Type B (another place in the study area, date from a random positive's season). Seven controls: (1) optical windows end at least 30 days before the date; (2) rainfall windows end on the event day; (3) negatives are season-matched (day of year within +/-15 days of a positive); (4) no negative within +/-3 days and 10 km of any known inventory event; (5) 10 km blocks define validation groups; (6) imputation, scaling, feature selection and resampling are fitted inside training folds only; (7) no post-event imagery. The sampling rules are re-verified by an independent routine and the counts of violations are reported. [[FILL: panel size, Type A/B counts, violations (expected 0), plausibility-filter drops.]]

## 5. Baselines
1. **I-D thresholds.** Kanungo and Sharma (2014): I = 1.82 D^-0.23, I in mm/h and D in hours (units verified from the abstract; 81 events, Chamoli-Joshimath, 2009-2012, daily rainfall; Landslides, doi:10.1007/s10346-013-0438-9; volume and pages *[verify]*). Saha and Bera (2024): I = 1.38 D^-0.126, Geosystems and Geoenvironment 3(3):100285; units **not verified** from the abstract, mm/h and hours assumed. Because only daily satellite totals are available, intensity is the mean over the window (cumulative / 24 D), which is not an hourly peak; thresholds fitted on gauge data are therefore not like-for-like. Durations of 1, 3 and 7 days are scored. The antecedent minima of Kanungo and Sharma (55 mm over 10 days, 185 mm over 20 days; window definition unverified) are evaluated as a separate rule.
2. **Road-distance-only logistic regression** (reporting-bias detector).
3. **Static susceptibility prior** [[FILL if a published map is adopted; licence]].
4. **Environmental logistic regression** (rainfall + terrain).

## 6. Models
Random Forest (Breiman, 2001): class-weighted, grid-tuned by PR-AUC on inner spatial-block folds. Gradient boosting: XGBoost (Chen and Guestrin, 2016) with L2 regularisation, class-imbalance weighting, same inner folds. MLP: 64-ReLU-batch-norm-dropout(0.2), 32-ReLU-dropout(0.2), sigmoid output; Adam (Kingma and Ba, 2015), learning rate 0.001, binary cross-entropy, class weights, early stopping on a validation split of whole blocks, at most 100 epochs, batch 32; statistics for standardisation come from the inner-training rows. The MLP is reported as exploratory and excluded from the ensembles when a training fold has fewer than 150 positives. Ensembles: soft voting (equal weights, then weights chosen on training-only out-of-fold PR-AUC) and stacking with a logistic-regression meta learner trained on out-of-fold predictions only (Wolpert, 1992). Ensemble members are untuned. Ensembles are compared with their best single member; no improvement is assumed.

## 7. Validation and metrics
Spatial-block cross-validation (10 km blocks), leave-one-year-out, and leave-Rudraprayag-out (train on the remaining Garhwal, test on Rudraprayag), following the case for blocked validation of structured data (Roberts et al., 2017). All models are scored on the same pooled out-of-fold rows. Metrics: PR-AUC (primary), ROC-AUC, precision, recall, F1, Brier score, calibration curves, recall at a 20% alert rate. 95% intervals come from a spatial-block bootstrap (500 resamples); paired differences against the Kanungo and Sharma threshold are reported, and an interval containing zero is reported as no demonstrated improvement. Results with fewer than 30 test positives are exploratory. Probabilities refer to the sampled panel (about 1:5), not to real-world risk; PR-AUC chance level equals the positive share.

## 8. Reporting-bias and label-uncertainty analyses
Three experiments: unweighted model, road-bias-reweighted model (negatives weighted to match the positives' road-distance distribution), and the road-only model; plus road-distance contrasts, subsets by documented location accuracy, and displacement of label locations by 1, 5 and 10 km with re-extraction of static features. These analyses cannot prove that the model learns hazard rather than reporting; reporting frequency is not occurrence frequency.

## 9. Interpretability
Permutation importance on held-out folds (per feature and per group), XGBoost tree contributions, partial dependence. Importance is association, not causation; correlated predictors share credit.

## 10. Results
All subsections are placeholders.
- 10.1 Inventory audit and gate outcome: [[FILL]]
- 10.2 Baselines (Table 2): [[FILL]]

| Model | PR-AUC [95% CI] | ROC-AUC | Precision | Recall | Brier |
|---|---|---|---|---|---|
| I-D threshold (K&S 2014) | [[FILL]] | [[FILL]] | [[FILL]] | [[FILL]] | [[FILL]] |
| I-D threshold (S&B 2024, units unverified) | [[FILL]] | | | | |
| Road-only | [[FILL]] | | | | |
| Logistic regression | [[FILL]] | | | | |
| Random Forest | [[FILL]] | | | | |
| Gradient boosting | [[FILL]] | | | | |
| MLP (exploratory?) | [[FILL]] | | | | |
| Soft voting | [[FILL]] | | | | |
| Stacking | [[FILL]] | | | | |
- 10.3 Spatial-block, leave-one-year-out and Rudraprayag transfer results, with the number of test positives and independent clusters: [[FILL]]
- 10.4 Paired differences and the statement of demonstrated (or not demonstrated) improvement: [[FILL]]
- 10.5 Reporting-bias and label-displacement results: [[FILL]]
- 10.6 Importance and failure analysis (where models fail: storms, regions, years): [[FILL]]

## 11. Limitations
Reported-event inventories reflect where people travel and report; accuracy and trigger are undocumented for much of the shared data; the 2013-06-16 storm and the 2025 survey dominate counts; negatives are sampled, not confirmed; satellite rainfall at 5-10 km and UTC days; single-year land cover; current OSM applied to past dates; district polygons and Rudraprayag membership approximate until polygons are used; the I-D thresholds are applied outside their original data conditions; the dashboard demonstration is not an operational system.

## 12. Reproducibility
Seeded sampling and models; configuration in `configs/config.yaml`; run order in `docs/RUN_CHECKLIST.md`; Earth Engine export scripts, versions of datasets and the date of each download to be recorded [[FILL]]; tests in `tests/`.

## 13. Data and code availability, ethics
Redistribution of inventory records is subject to the source licences (shared repository: unverified; GSI and NASA terms; OSM ODbL; geoBoundaries ODbL). [[FILL after permission is obtained.]] The dashboard is a research demonstration and must not be used for public warnings.

## References *(verify every entry before submission)*
- Breiman, L. (2001). Random forests. Machine Learning 45, 5-32.
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. KDD '16.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS). Scientific Data 2, 150066.
- Kanungo, D. P., Sharma, S. (2014). Rainfall thresholds for prediction of shallow landslides around Chamoli-Joshimath region, Garhwal Himalayas, India. Landslides, doi:10.1007/s10346-013-0438-9.
- Kingma, D. P., Ba, J. (2015). Adam: a method for stochastic optimization. ICLR (arXiv:1412.6980).
- Kirschbaum, D. B., et al. (2010; 2015). Global Landslide Catalog papers (Natural Hazards; Geomorphology) *[verify details]*; Juang, C. S., et al. (2019). Landslide Reporter, PLOS ONE *[verify details]*.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913-929.
- Saha, S., Bera, B. (2024). Geosystems and Geoenvironment 3(3), 100285 *[verify title and authors]*.
- Wolpert, D. H. (1992). Stacked generalization. Neural Networks 5, 241-259.
- Runfola, D., et al. (2020). geoBoundaries. PLOS ONE *[verify]*. Horn, B. K. P. (1981), Proc. IEEE 69, 14-47; Zevenbergen, L. W., Thorne, C. R. (1987), Earth Surface Processes and Landforms 12, 47-56 (terrain derivatives).
