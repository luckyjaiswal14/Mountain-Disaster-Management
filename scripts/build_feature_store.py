#!/usr/bin/env python3
"""Build the SQLite feature store from data/sample (the API also does this automatically if the DB is missing)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.store import build_store
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="data/sample"); ap.add_argument("--db", default="outputs/feature_store.db")
a = ap.parse_args()
try:
    build_store(a.data_dir, a.db); print("built", a.db)
except FileNotFoundError as e:
    sys.exit(str(e))
