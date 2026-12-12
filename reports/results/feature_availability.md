# Feature availability (Phase 2)

| feature block | status | how to get it |
|---|---|---|
| rainfall (CHIRPS + IMERG lags -> 1/3/7/15/30 d, intensity, antecedent, API) | missing | gee/11_point_rain_series.py |
| terrain (elevation, slope, aspect, curvature, relief, TWI, stream distance) | missing | gee/10_static_point_features.py |
| hydrology (upstream area, TWI, stream distance) | missing | gee/10_static_point_features.py |
| land cover fractions (WorldCover 2021) | missing | gee/10_static_point_features.py |
| built-up surface (GHSL 2020) | missing | gee/10_static_point_features.py |
| roads + settlements (OSM) | PRESENT |  |
| NDVI / optical (30-day gap) and soil moisture | missing | gee/12_point_optical.py |
| lithology / geology | missing | NOT AVAILABLE: no open GEE source; GSI/Bhukosh map needed |
| static susceptibility prior (baseline 3) | missing | NOT OBTAINED: choose a published map (verify licence) |

Merged event feature table: 461 rows x 14 columns.

Columns with missing values (share NaN):

|                      |   nan_share |
|:---------------------|------------:|
| location_accuracy_km |       0.668 |
