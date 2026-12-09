"""SQLite feature store + feature assembly for serving. No training happens here.

Sample-mode approximation: the synthetic generator drew soil moisture with per-row noise and seismic counts at random;
at serving time we use the noise-free expectation (soil from 30-day rain) and 0 for seismic. Real mode will read
these from the ingested tables instead (roadmap M2).
"""
import json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from feature_engineering.features import rainfall_windows
from models.deep import make_sequences

SCHEMA = """
CREATE TABLE IF NOT EXISTS cells(cell_id INTEGER PRIMARY KEY, latitude REAL, longitude REAL, elevation REAL, slope REAL,
  road_proximity REAL, built_up_change REAL, vegetation_loss REAL, ndvi REAL, human_disturbance_index REAL, data_source TEXT);
CREATE TABLE IF NOT EXISTS daily_rain(date TEXT PRIMARY KEY, rain_mm REAL);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, date TEXT, cell_id INTEGER, sector TEXT,
  latitude REAL, longitude REAL, score REAL, category TEXT, level TEXT, factors TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS alert_config(key TEXT PRIMARY KEY, value REAL);
"""
DEFAULT_THRESHOLDS = {"advisory": 30.0, "warning": 50.0, "emergency": 75.0}


def build_store(data_dir, db_path):
    data_dir = Path(data_dir)
    try:
        cells = pd.read_csv(data_dir / "synthetic_cells.csv"); rain = pd.read_csv(data_dir / "synthetic_daily_rain.csv")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run scripts/make_sample_data.py first.")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path); con.executescript(SCHEMA)
    con.execute("DELETE FROM cells"); con.execute("DELETE FROM daily_rain")
    cols = ["cell_id", "latitude", "longitude", "elevation", "slope", "road_proximity", "built_up_change", "vegetation_loss",
            "ndvi", "human_disturbance_index", "data_source"]
    cells[cols].to_sql("cells", con, if_exists="append", index=False)
    rain.to_sql("daily_rain", con, if_exists="append", index=False)
    for k, v in DEFAULT_THRESHOLDS.items():
        con.execute("INSERT OR IGNORE INTO alert_config VALUES(?,?)", (k, v))
    con.commit(); con.close()


class Store:
    def __init__(self, db_path, data_dir):
        self.db_path = str(db_path)
        con = self.conn()
        self.cells = pd.read_sql("SELECT * FROM cells", con).set_index("cell_id", drop=False)
        self.rain = pd.read_sql("SELECT * FROM daily_rain ORDER BY date", con); con.close()
        self.rain["date"] = pd.to_datetime(self.rain["date"])
        w = rainfall_windows(self.rain.set_index("date")["rain_mm"])
        w = w.rename(columns={"rain_1d": "rainfall"}); self.rain_feats = w
        self.dates = [d.strftime("%Y-%m-%d") for d in w.index]
        pz = np.load(Path(data_dir) / "synthetic_patches.npz")
        self._pidx = {c: i for i, c in enumerate(pz["cell_id"])}; self._patches = pz["patches"]
        self.data_source = "synthetic" if (self.cells.data_source == "synthetic").all() else "real"

    def conn(self):
        return sqlite3.connect(self.db_path)

    def default_date(self):
        """Demo default: the date with the highest 30-day cumulative rain (monsoon peak in the synthetic series)."""
        return self.rain_feats["rain_30d"].idxmax().strftime("%Y-%m-%d")

    def features(self, cell_ids, date):
        if date not in set(self.dates):
            raise KeyError(f"date {date} outside available range {self.dates[0]}..{self.dates[-1]}")
        r = self.rain_feats.loc[pd.Timestamp(date)]
        X = self.cells.loc[cell_ids].copy().reset_index(drop=True)
        for c in ["rainfall", "rain_3d", "rain_7d", "rain_15d", "rain_30d"]:
            X[c] = float(r[c])
        X["soil_moisture"] = float(np.clip(0.15 + 0.004 * r["rain_30d"], 0.02, 0.6)); X["seismic_activity"] = 0.0
        X["date"] = date
        seq = make_sequences(X.assign(soil_moisture=X["soil_moisture"]), self.rain)
        pat = self._patches[[self._pidx[c] for c in cell_ids]]
        return X, seq, pat

    def nearest_cell(self, lat, lon, max_km=1.5):
        dy = (self.cells.latitude - lat) * 111.0
        dx = (self.cells.longitude - lon) * 111.0 * np.cos(np.radians(lat))
        d = np.sqrt(dx ** 2 + dy ** 2); i = int(d.idxmin())
        return (i, float(d.loc[i])) if d.loc[i] <= max_km else (None, float(d.loc[i]))
