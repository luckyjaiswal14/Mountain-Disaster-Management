#!/usr/bin/env python3
"""Generate a clearly labelled SYNTHETIC TEST FIXTURE (not for research results).

WARNING: labels are produced from a known formula of the features, so any model
will rediscover that formula. Results from this data are NOT findings and must
never be presented as real historical disaster observations.

Outputs (CSV, no extra dependencies):
  data/sample/synthetic_cells.csv   one row per 1 km cell (static features)
  data/sample/synthetic_panel.csv   sampled cell-day rows with features + label

Usage:
  python scripts/make_sample_data.py --config configs/region.yaml --out data/sample
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

KM_PER_DEG_LAT = 111.0
BANNER = "SYNTHETIC - not real observations"
RISK_BANDS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def load_config(path):
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f)
        _ = cfg["region"]["bbox"], cfg["sample_data"]["seed"]
        return cfg
    except FileNotFoundError:
        sys.exit(f"Config not found: {path}")
    except (KeyError, TypeError) as e:
        sys.exit(f"Config is missing a required field: {e}")


def make_cells(cfg, rng):
    b = cfg["region"]["bbox"]
    step_lat = cfg["region"]["cell_size_km"] / KM_PER_DEG_LAT
    lat0 = (b["lat_min"] + b["lat_max"]) / 2
    step_lon = cfg["region"]["cell_size_km"] / (KM_PER_DEG_LAT * np.cos(np.radians(lat0)))
    lats = np.arange(b["lat_min"], b["lat_max"], step_lat)
    lons = np.arange(b["lon_min"], b["lon_max"], step_lon)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    n = la.size
    # smooth-ish elevation surface plus noise (metres)
    elev = 1200 + 1500 * (np.sin(la.ravel() * 20) * np.cos(lo.ravel() * 18) + 1) / 2 + rng.normal(0, 150, n)
    slope = np.clip(8 + 0.012 * (elev - 1200) + rng.normal(0, 6, n), 0, 70)
    road_prox = np.clip(rng.exponential(2.0, n), 0.0, 30)  # km to nearest road
    cells = pd.DataFrame({
        "cell_id": np.arange(n),
        "latitude": la.ravel(),
        "longitude": lo.ravel(),
        "elevation": elev,
        "slope": slope,
        "road_proximity": road_prox,
        "built_up_change": np.clip(rng.gamma(1.2, 0.03, n) * np.exp(-road_prox / 5), 0, 1),
        "vegetation_loss": np.clip(rng.gamma(1.5, 0.04, n) + 0.02 * (road_prox < 1), 0, 1),
        "ndvi": np.clip(0.75 - 0.0001 * (elev - 1200) + rng.normal(0, 0.08, n), -0.1, 0.95),
    })
    # equal-weight, min-max scaled Human Disturbance Index (documented, simple)
    comp = pd.DataFrame({
        "road": 1 - cells["road_proximity"] / cells["road_proximity"].max(),
        "built": cells["built_up_change"] / cells["built_up_change"].max(),
        "veg": cells["vegetation_loss"] / cells["vegetation_loss"].max(),
    })
    cells["human_disturbance_index"] = comp.mean(axis=1)
    cells["data_source"] = "synthetic"
    return cells


def make_patches(cells, rng, size=16):
    """Synthetic 4-band image patches per cell (red, nir, built-up, veg-loss), uint8.

    Derived from the cell's own attributes plus noise: a pipeline test for the CNN, not imagery.
    """
    n = len(cells)
    noise = lambda: rng.normal(0, 0.08, (n, size, size))
    ndvi = cells["ndvi"].to_numpy()[:, None, None]
    red = np.clip(0.25 - 0.2 * ndvi + noise(), 0, 1)
    nir = np.clip(0.30 + 0.4 * ndvi + noise(), 0, 1)
    built = np.clip(cells["built_up_change"].to_numpy()[:, None, None] * 4 * rng.random((n, size, size)) + noise() * 0.3, 0, 1)
    loss = np.clip(cells["vegetation_loss"].to_numpy()[:, None, None] * 3 * rng.random((n, size, size)) + noise() * 0.3, 0, 1)
    return (np.stack([red, nir, built, loss], -1) * 255).astype(np.uint8)


def make_panel(cfg, cells, rng):
    sd = cfg["sample_data"]
    days = pd.date_range(sd["start_date"], periods=sd["n_days"])
    # synthetic monsoon-shaped daily rainfall (mm), shared across the region
    doy = days.dayofyear.to_numpy()
    season = np.exp(-((doy - 205) ** 2) / (2 * 40 ** 2))
    rain = rng.gamma(0.6, 6, len(days)) * (0.2 + 4 * season)
    rain_s = pd.Series(rain, index=days)
    roll = {f"rain_{w}d": rain_s.rolling(w, min_periods=1).sum() for w in (1, 3, 7, 15, 30)}
    roll = pd.DataFrame(roll)

    # draw candidate cell-days uniformly, assign latent risk, then sample labels
    n_cand = 600000
    ci = rng.integers(0, len(cells), n_cand)
    di = rng.integers(0, len(days), n_cand)
    c = cells.iloc[ci].reset_index(drop=True)
    r = roll.iloc[di].reset_index(drop=True)
    sm = np.clip(0.15 + 0.004 * r["rain_30d"] + rng.normal(0, 0.03, n_cand), 0.02, 0.6)
    quake = rng.poisson(0.05, n_cand).astype(float)
    z = (-14.5 + 0.02 * r["rain_3d"] + 0.01 * r["rain_30d"] + 0.06 * c["slope"]
         + 2.0 * c["human_disturbance_index"] + 6.0 * sm + 0.1 * quake
         + rng.normal(0, 0.5, n_cand))
    latent = 1 / (1 + np.exp(-z))
    label = (rng.random(n_cand) < latent).astype(int)

    df = pd.DataFrame({
        "cell_id": c["cell_id"], "date": days[di].date, "latitude": c["latitude"],
        "longitude": c["longitude"], "rainfall": r["rain_1d"], **{k: r[k] for k in roll.columns if k != "rain_1d"},
        "soil_moisture": sm, "slope": c["slope"], "elevation": c["elevation"], "ndvi": c["ndvi"],
        "vegetation_loss": c["vegetation_loss"], "built_up_change": c["built_up_change"],
        "road_proximity": c["road_proximity"], "seismic_activity": quake,
        "human_disturbance_index": c["human_disturbance_index"],
        "historical_disaster_label": label,
    })
    # keep all positives, subsample negatives (mimics pseudo-absence sampling, scheme C)
    pos = df[df.historical_disaster_label == 1]
    neg = df[df.historical_disaster_label == 0].sample(
        n=min(len(pos) * sd["negatives_per_positive"], (df.historical_disaster_label == 0).sum()),
        random_state=sd["seed"])
    out = pd.concat([pos, neg]).sort_values(["date", "cell_id"]).reset_index(drop=True)
    return out, rain_s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/region.yaml")
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rng = np.random.default_rng(cfg["sample_data"]["seed"])
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    cells = make_cells(cfg, rng)
    panel, rain_s = make_panel(cfg, cells, rng)
    # risk_category is DERIVED (within-sample quantiles of a simple score); never a training target/feature
    score = panel["rain_3d"] / panel["rain_3d"].max() + panel["slope"] / 70 + panel["human_disturbance_index"]
    panel["risk_category"] = pd.qcut(score.rank(method="first"), [0, .5, .8, .95, 1], labels=RISK_BANDS).astype(str)
    panel["data_source"] = "synthetic"
    cells.to_csv(outdir / "synthetic_cells.csv", index=False)
    rain_s.rename("rain_mm").rename_axis("date").reset_index().to_csv(outdir / "synthetic_daily_rain.csv", index=False)
    np.savez_compressed(outdir / "synthetic_patches.npz", cell_id=cells["cell_id"].to_numpy(),
                        patches=make_patches(cells, rng), note="SYNTHETIC patches, not imagery")
    panel.to_csv(outdir / "synthetic_panel.csv", index=False)
    print(f"[{BANNER}] cells={len(cells)} panel_rows={len(panel)} "
          f"positives={int(panel.historical_disaster_label.sum())} -> {outdir}")


if __name__ == "__main__":
    main()
