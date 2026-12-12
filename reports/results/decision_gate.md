# Decision gate (Phase 1)

Rules (project working thresholds, not universal standards): pooled Garhwal >= 150; Rudraprayag >= 50 for a substantial independent evaluation; < 30 test positives = exploratory.

| scenario                  |   pooled_garhwal_positives |   rudraprayag_positives |   independent_clusters_garhwal |   independent_clusters_rudraprayag |   largest_single_day_share | largest_single_day   |   largest_year_share |
|:--------------------------|---------------------------:|------------------------:|-------------------------------:|-----------------------------------:|---------------------------:|:---------------------|---------------------:|
| permissive                |                        461 |                      64 |                            331 |                                 48 |                       0.23 | 2013-06-16           |                 0.33 |
| accuracy_documented_<=5km |                         74 |                       9 |                             74 |                                  9 |                       0.05 | 2013-07-24           |                 0.30 |
| rain_documented_<=5km     |                         69 |                       9 |                             69 |                                  9 |                       0.06 | 2013-07-24           |                 0.32 |

## Scenario: permissive
- PROCEED with planned ML experiments (461 >= 150 pooled Garhwal positives).
- Rudraprayag has 64 >= 50: a more substantial independent district evaluation can be considered.
- Rudraprayag positives by region method: {'polygon': 64}

## Scenario: accuracy_documented_<=5km
- FALL BACK to threshold-plus-susceptibility study (74 < 150); do not force deep learning.
- Rudraprayag has 9 < 50: keep it as an independent TRANSFER TEST and interpret with care.
- Rudraprayag positives by region method: {'polygon': 9}
- Rudraprayag has fewer than 30 positives: any result there is EXPLORATORY.

## Scenario: rain_documented_<=5km
- FALL BACK to threshold-plus-susceptibility study (69 < 150); do not force deep learning.
- Rudraprayag has 9 < 50: keep it as an independent TRANSFER TEST and interpret with care.
- Rudraprayag positives by region method: {'polygon': 9}
- Rudraprayag has fewer than 30 positives: any result there is EXPLORATORY.

`permissive` keeps records whose accuracy/trigger are undocumented (e.g. GSI Bhusanket rows in the shared repository); the stricter scenarios drop them. Which scenario is acceptable is a scientific judgement for you and your supervisor, not a code default.
