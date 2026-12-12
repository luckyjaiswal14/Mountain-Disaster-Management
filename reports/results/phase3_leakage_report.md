# Phase 3: panel construction and leakage report

No model has been trained and no performance number exists. Negatives are SAMPLED non-events, not confirmed landslide-free observations.

| # | Rule (project brief) | Where enforced |
|---|---|---|
| 1 | Optical features end >= 30 days before the event | `gee/12_point_optical.py` window [t-365, t-30]; `panel.validate_optical_gap` aborts on violation |
| 2 | Rainfall windows end on the event day (event-day classification) | `rainfall_features.py` (end_offset_days=0); offset 1 reserved for a separate day-ahead experiment |
| 3 | Negatives are season-matched | `negatives.sample_negatives` (day-of-year +/- window); re-checked by `verify_negatives` |
| 4 | No negatives within +/-3 days of known events | `negatives.Exclusion` (whole inventory incl. duplicates, within the radius); re-checked |
| 5 | No spatial overlap between train and validation blocks | `block_id` (10 km) written to the panel; used as CV groups in Phase 6 |
| 6 | Imputation, scaling, selection, resampling only on training folds | NOT done in Phase 3: features keep NaN; weights are stored, not applied. Enforced in Phase 4-6 pipelines |
| 7 | No post-event imagery | same as 1; land cover/GHSL are single-year snapshots (2020/21) documented as static context |

## Panel

positives 461; negatives 2305 (A: same place, other date = 922; B: other place = 1383); requested 2305, failed {'A': 0, 'B': 0}; Type B region method: polygon

## Independent re-check of the sampling rules

- negatives violating the +/-3 day / 10.0 km exclusion: **0**
- negatives outside the season window: **0**; duplicate rows: 0; coincident with a positive: 0
- month share positives: {2: 0.004, 3: 0.002, 4: 0.017, 5: 0.015, 6: 0.382, 7: 0.184, 8: 0.273, 9: 0.115, 10: 0.007}
- month share negatives: {2: 0.003, 3: 0.007, 4: 0.013, 5: 0.024, 6: 0.34, 7: 0.233, 8: 0.254, 9: 0.118, 10: 0.009}

## Feature merge

- rainfall: merged 32 columns for 2766 points
- static: merged 18 columns for 2766 points
- optical: merged 13 columns for 2766 points
- anthropogenic: merged 4 columns for 2766 points

## Panel / export consistency guard

- no mismatch detected between the exports and the current panel

## Other merge checks

- optical gap check: {'checked': True, 'min_gap_days': 30, 'rows': 2766}
- plausibility filter (negatives dropped): {'snow_or_water': 134, 'above_highest_positive_plus_margin': 8}
- road weights: median road distance km - positives 0.03, negatives unweighted 0.25, negatives weighted 0.03

## Design cautions

- Type A rows share static features with their positive, so only date-varying features can separate them; Type B is the easier spatial task. Report them separately.
- Random Type B sites in a mountain district include rarely visited terrain where slides would not be reported: this is the reporting-bias problem, not a fix for it.
- Block ids and years are stored for spatial-block and leave-one-year-out CV (Phase 6). One storm (2013-06-16) holds a large share of positives; split by event cluster.
