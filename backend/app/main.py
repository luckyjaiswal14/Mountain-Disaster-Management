"""FastAPI serving layer. Loads saved artifacts; never trains. Every response carries data_mode."""
import json, os, sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
import sys; sys.path.insert(0, str(ROOT))
from backend.app.store import DEFAULT_THRESHOLDS, Store, build_store
from models.hybrid import BANDS
from models.predictor import HybridPredictor
from training.splits import assign_blocks

CFG = lambda: {"model_dir": Path(os.getenv("MODEL_DIR", ROOT / "outputs/models/synthetic_sample")),
               "data_dir": Path(os.getenv("DATA_DIR", ROOT / "data/sample")),
               "db": Path(os.getenv("DB_PATH", ROOT / "outputs/feature_store.db")),
               "report_dir": Path(os.getenv("REPORT_DIR", ROOT / "outputs/sample_runs"))}


@asynccontextmanager
async def lifespan(app):
    c = CFG(); app.state.cfg = c
    if not (c["model_dir"] / "manifest.json").exists():
        raise RuntimeError(f"No trained model at {c['model_dir']}. Run training/train_hybrid.py first.")
    if not c["db"].exists():
        build_store(c["data_dir"], c["db"])
    app.state.store = Store(c["db"], c["data_dir"]); app.state.model = HybridPredictor(c["model_dir"]); app.state.cache = {}
    yield


app = FastAPI(title="Mountain Disaster Early-Warning API", version="0.1", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"], allow_methods=["*"], allow_headers=["*"])


def meta():
    m = app.state.model.manifest
    return {"data_mode": m["data_mode"], "banner": m["banner"], "score_semantics": m["score_semantics"]}


def scored(date):
    """Score every cell for a date (cached). Returns DataFrame with score/category/drivers."""
    st, md = app.state.store, app.state.model
    date = date or st.default_date()
    if date in app.state.cache:
        return date, app.state.cache[date]
    try:
        X, seq, pat = st.features(list(st.cells.cell_id), date)
    except KeyError as e:
        raise HTTPException(422, str(e))
    res = md.predict(X, seq, pat, explain=True)
    out = X[["cell_id", "latitude", "longitude"]].copy()
    out["score"] = [r["score_0_100"] for r in res]; out["category"] = [r["category"] for r in res]
    out["drivers"] = [r["drivers"] for r in res]; out["members"] = [r["member_probabilities"] for r in res]
    out["features"] = X[md.cols].to_dict("records")
    app.state.cache[date] = out
    return date, out


def thresholds():
    con = app.state.store.conn(); d = dict(con.execute("SELECT key, value FROM alert_config").fetchall()); con.close()
    return {k: d.get(k, v) for k, v in DEFAULT_THRESHOLDS.items()}


@app.get("/health")
def health():
    return {"status": "ok", **meta(), "n_cells": len(app.state.store.cells), "date_range": [app.state.store.dates[0], app.state.store.dates[-1]]}


@app.get("/dates")
def dates():
    s = app.state.store
    return {"dates": s.dates, "default": s.default_date(), **meta()}


@app.get("/summary")
def summary(date: str | None = None):
    date, df = scored(date)
    dist = {b: int((df.category == b).sum()) for b in BANDS}
    return {"date": date, "monitored_cells": int(len(df)), "distribution": dist, "mean_score": round(float(df.score.mean()), 2),
            "max_score": float(df.score.max()), "top_cells": df.nlargest(5, "score")[["cell_id", "latitude", "longitude", "score", "category"]].to_dict("records"), **meta()}


@app.get("/risk-map")
def risk_map(date: str | None = None):
    date, df = scored(date)
    return {"date": date, "cells": df[["cell_id", "latitude", "longitude", "score", "category"]].round(4).to_dict("records"), **meta()}


@app.get("/cells/{cell_id}")
def cell_detail(cell_id: int, date: str | None = None):
    date, df = scored(date)
    row = df[df.cell_id == cell_id]
    if row.empty:
        raise HTTPException(404, "unknown cell")
    r = row.iloc[0]
    return {"date": date, "cell_id": cell_id, "latitude": r.latitude, "longitude": r.longitude, "score_0_100": r.score, "category": r.category,
            "member_probabilities": r.members, "drivers": r.drivers, "features": r.features, **meta()}


class PredictRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    date: str | None = None


@app.post("/predict")
def predict(req: PredictRequest):
    st = app.state.store
    cid, dist = st.nearest_cell(req.latitude, req.longitude)
    if cid is None:
        raise HTTPException(422, f"Coordinates are {dist:.1f} km from the nearest monitored cell: outside the study region (out-of-domain).")
    date, df = scored(req.date)
    r = df[df.cell_id == cid].iloc[0]
    return {"date": date, "cell_id": cid, "snapped_to": {"latitude": r.latitude, "longitude": r.longitude, "distance_km": round(dist, 2)},
            "score_0_100": r.score, "category": r.category, "member_probabilities": r.members, "drivers": r.drivers, "features": r.features,
            "note": "Drivers are features associated with higher modelled risk; they do not establish causation.", **meta()}


@app.get("/metrics")
def metrics():
    c = app.state.cfg; out = {"manifest_metrics": app.state.model.manifest["test_metrics"], **meta()}
    for name in ("hybrid_results", "ablation_results"):
        p = c["report_dir"] / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


class ThresholdUpdate(BaseModel):
    advisory: float = Field(ge=0, le=100); warning: float = Field(ge=0, le=100); emergency: float = Field(ge=0, le=100)


@app.get("/alerts/config")
def get_cfg():
    return {"thresholds": thresholds(), **meta()}


@app.put("/alerts/config")
def put_cfg(t: ThresholdUpdate):
    if not (t.advisory <= t.warning <= t.emergency):
        raise HTTPException(422, "thresholds must satisfy advisory <= warning <= emergency")
    con = app.state.store.conn()
    for k, v in t.model_dump().items():
        con.execute("INSERT OR REPLACE INTO alert_config VALUES(?,?)", (k, v))
    con.commit(); con.close()
    return {"thresholds": thresholds()}


def _level(score, t):
    return "EMERGENCY" if score >= t["emergency"] else "WARNING" if score >= t["warning"] else "ADVISORY" if score >= t["advisory"] else None


@app.post("/alerts/evaluate")
def evaluate(date: str | None = None, max_alerts: int = Query(25, ge=1, le=200)):
    """Simulated alerting: re-evaluates the date against CURRENT thresholds (idempotent per date). No SMS is sent."""
    date, df = scored(date); t = thresholds()
    by, bx = assign_blocks(app.state.store.cells.latitude, app.state.store.cells.longitude, 5.0)
    sector = dict(zip(app.state.store.cells.cell_id, [f"Sector R{y}-C{x}" for y, x in zip(by, bx)]))
    cand = df.assign(level=df.score.map(lambda s: _level(s, t))).dropna(subset=["level"]).nlargest(max_alerts, "score")
    con = app.state.store.conn(); con.execute("DELETE FROM alerts WHERE date=?", (date,))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for _, r in cand.iterrows():
        con.execute("INSERT INTO alerts(created_at,date,cell_id,sector,latitude,longitude,score,category,level,factors,status) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (now, date, int(r.cell_id), sector[r.cell_id], r.latitude, r.longitude, r.score, r.category, r.level,
                     json.dumps([d["text"] for d in r.drivers]), "SIMULATED"))
    con.commit(); con.close()
    return {"date": date, "thresholds": t, "n_alerts": int(len(cand)), "n_cells_over_advisory": int(df.score.ge(t["advisory"]).sum()), "sms": "not configured (optional)", **meta()}


@app.get("/alerts")
def alerts(date: str | None = None, limit: int = Query(50, ge=1, le=500)):
    con = app.state.store.conn(); con.row_factory = sqlite3.Row
    q, a = "SELECT * FROM alerts" + (" WHERE date=?" if date else "") + " ORDER BY score DESC LIMIT ?", ([date] if date else []) + [limit]
    rows = [dict(r) for r in con.execute(q, a)]; con.close()
    for r in rows:
        r["factors"] = json.loads(r["factors"])
    return {"alerts": rows, **meta()}


@app.get("/history/rainfall")
def hist_rain():
    r = app.state.store.rain.copy(); r["month"] = r["date"].dt.strftime("%Y-%m")
    m = r.groupby("month")["rain_mm"].sum().round(1)
    return {"monthly_rain_mm": [{"month": k, "rain_mm": float(v)} for k, v in m.items()], **meta()}


@app.get("/history/indicators")
def hist_ind():
    """The sample data has NO time series for vegetation loss / HDI, so we return a static snapshot by elevation band and say so."""
    c = app.state.store.cells.copy(); c["band"] = pd.cut(c.elevation, [-1e9, 1500, 2000, 2500, 1e9], labels=["<1500 m", "1500-2000 m", "2000-2500 m", ">2500 m"])
    g = c.groupby("band", observed=True)[["vegetation_loss", "human_disturbance_index", "built_up_change"]].mean().round(4)
    return {"time_series_available": False, "note": "Static snapshot by elevation band. Real trends need multi-year imagery (roadmap M2).",
            "by_elevation_band": [{"band": str(k), **v} for k, v in g.to_dict("index").items()], **meta()}
