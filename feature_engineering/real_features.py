"""Feature sets for the REAL-data panel (names match data_real/merge.py and the GEE exports).

Choices are justified in docs/REAL_DATA.md section 'Band and feature selection'. Principles:
  * every optical feature comes from imagery that ENDS >= optical_gap_days before the sample date;
  * one representative per highly correlated group; correlated pairs are re-checked by the quality report;
  * 'exploratory' sets are never used for headline claims.
"""
RAIN = ["rainfall", "rain_3d", "rain_7d", "rain_15d", "rain_30d", "rain_60d", "api_k09"]
SOIL = ["sm_era5_d1", "sm_era5_d7", "sm_smap_d7"]
TERRAIN = ["elevation", "slope", "slope_max", "relief_std", "aspect_sin", "aspect_cos", "curvature", "twi"]
OPTICAL_L8 = ["l8_ndvi", "l8_nbr", "l8_ndmi", "l8_bsi", "l8_dndvi", "l8_dnbr"]
LANDCOVER = ["wc_tree", "wc_built", "wc_bare", "hansen_loss_frac_prior", "ghsl_built_frac"]
ROAD = ["road_dist_km"]
QUAKE = ["seismic_activity"]

REAL_FEATURE_SETS = {
    "R0_rain_only": RAIN,
    "R1_rain_terrain": RAIN + TERRAIN,
    "R2_plus_soil": RAIN + TERRAIN + SOIL,
    "R3_plus_optical_landcover": RAIN + TERRAIN + SOIL + OPTICAL_L8 + LANDCOVER,
    "R4_full_incl_road": RAIN + TERRAIN + SOIL + OPTICAL_L8 + LANDCOVER + ROAD,   # road may encode reporting bias
    "S0_static_no_rain": TERRAIN + OPTICAL_L8 + LANDCOVER,                         # susceptibility only
    "X_road_only": ROAD,                                                           # bias detector, not a model to ship
}
# Primary result excludes road_dist_km: it is also the strongest reporting-bias proxy. R4 shows what road adds.
PRIMARY = "R3_plus_optical_landcover"
FORBIDDEN = {"historical_disaster_label", "label", "risk_category", "data_source", "cell_id", "row_id", "date"}
for _k, _v in REAL_FEATURE_SETS.items():
    assert not (set(_v) & FORBIDDEN), _k
