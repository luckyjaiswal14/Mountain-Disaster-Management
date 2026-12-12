# Landslide inventory audit (Phase 1)

Generated from 1258 raw records. Counts are of REPORTED events, not true landslide frequency.

Region method: district polygons (735 polygons). Garhwal districts matched: Chamoli, Dehradun, Garhwal, Hardwar, Rudraprayag, Tehri Garhwal, Uttarkashi. Rudraprayag matched: Rudraprayag.

## 1. Records per source

| source        | via         |   records_total |   dated |   geolocated |   dated_and_geolocated |   in_uttarakhand_domain |   duplicates_removed |   kept_unique |   kept_in_garhwal |   kept_in_rudraprayag |   with_documented_accuracy |   with_documented_trigger |
|:--------------|:------------|----------------:|--------:|-------------:|-----------------------:|------------------------:|---------------------:|--------------:|------------------:|----------------------:|---------------------------:|--------------------------:|
| GSI_Bhusanket | shared_repo |             728 |     728 |          728 |                    728 |                     466 |                   19 |           447 |               295 |                    46 |                          0 |                         0 |
| NASA_GLC      | direct      |             277 |     277 |          277 |                    277 |                     277 |                    5 |           272 |               169 |                    19 |                        254 |                       253 |
| NASA_GLC      | shared_repo |             253 |     253 |          253 |                    253 |                      82 |                   82 |             0 |                 0 |                     0 |                          0 |                         0 |
| ALL           |             |            1258 |    1258 |         1258 |                   1258 |                     825 |                  106 |           719 |               464 |                    65 |                        254 |                       253 |

## 2. Location-accuracy distribution (kept, in-domain events)

| source        | via         |   exact (0 km) |   <=1 km |   1-5 km |   5-10 km |   10-25 km |   >25 km |   not documented |
|:--------------|:------------|---------------:|---------:|---------:|----------:|-----------:|---------:|-----------------:|
| GSI_Bhusanket | shared_repo |              0 |        0 |        0 |         0 |          0 |        0 |              447 |
| NASA_GLC      | direct      |              4 |       33 |       79 |        40 |         56 |       42 |               18 |

## 3. Missing values per source (raw records)

| source        | via         |   n | event_date   | lat    | lon    | district   | state   | location_accuracy_km   | trigger_raw   | description   | district_code_raw   |
|:--------------|:------------|----:|:-------------|:-------|:-------|:-----------|:--------|:-----------------------|:--------------|:--------------|:--------------------|
| GSI_Bhusanket | shared_repo | 728 | 0 (0%)       | 0 (0%) | 0 (0%) | 262 (36%)  | 0 (0%)  | 728 (100%)             | 728 (100%)    | 0 (0%)        | 82 (11%)            |
| NASA_GLC      | direct      | 277 | 0 (0%)       | 0 (0%) | 0 (0%) | 35 (13%)   | 0 (0%)  | 19 (7%)                | 18 (6%)       | 0 (0%)        | 277 (100%)          |
| NASA_GLC      | shared_repo | 253 | 0 (0%)       | 0 (0%) | 0 (0%) | 171 (68%)  | 0 (0%)  | 253 (100%)             | 253 (100%)    | 0 (0%)        | 253 (100%)          |

## 4. Duplicate-rule sensitivity

Chosen rule: same date (±0 d) and ≤ 2.0 km.

|   date_tol_days |   distance_km |   duplicates |   kept |
|----------------:|--------------:|-------------:|-------:|
|               0 |             1 |          105 |    720 |
|               0 |             2 |          106 |    719 |
|               0 |             5 |          106 |    719 |
|               1 |             5 |          107 |    718 |
|               1 |            10 |          113 |    712 |

## 5. Trigger mechanism (kept events)

| trigger_class   |   n |
|:----------------|----:|
| unknown         | 466 |
| rain            | 248 |
| non_rain        |   5 |

## 6. Region method (kept events)

| region_method   |   n |
|:----------------|----:|
| polygon         | 684 |
| polygon_none    |  35 |

## 7. Garhwal / Rudraprayag events by year (kept, unique)

|   event_date |   garhwal_by_year |   rudraprayag_by_year |
|-------------:|------------------:|----------------------:|
|         1990 |                 1 |                     0 |
|         2005 |                 1 |                     1 |
|         2007 |                 4 |                     0 |
|         2009 |                 1 |                     0 |
|         2010 |                34 |                     3 |
|         2011 |                26 |                     4 |
|         2012 |                 6 |                     1 |
|         2013 |               153 |                    25 |
|         2014 |                20 |                     6 |
|         2015 |                20 |                     4 |
|         2016 |                35 |                     0 |
|         2017 |                10 |                     0 |
|         2018 |                11 |                     1 |
|         2019 |                 4 |                     1 |
|         2020 |                 1 |                     0 |
|         2021 |                 2 |                     0 |
|         2022 |                 1 |                     0 |
|         2023 |                16 |                     8 |
|         2024 |                 8 |                     0 |
|         2025 |               110 |                    11 |

## 8. Licence / provenance status

- **GSI_Bhusanket** via shared_repo: UNVERIFIED: repository has no LICENSE file (all rights reserved by default). Underlying GSI Bhusanket terms unchecked. Ask the authors and cite before publishing.
- **NASA_GLC** via direct: NASA open data; citation required (Kirschbaum et al. 2010, 2015). Verify terms on the download page.
- **NASA_GLC** via shared_repo: UNVERIFIED: repository has no LICENSE file (all rights reserved by default). Underlying GSI Bhusanket terms unchecked. Ask the authors and cite before publishing.
