#!/usr/bin/env python3
"""M5/M6: RF + XGBoost over the ablation ladder B0..B4 under time / space / strict splits.

Usage: python training/run_ablation.py --data data/sample/synthetic_panel.csv --out outputs/sample_runs
Synthetic input => results go to outputs/sample_runs and carry a SAMPLE banner. They are NOT findings.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_engineering.features import FEATURE_SETS  # noqa: E402
from models.tabular import Calibrated, build  # noqa: E402
from training.splits import block_ids, check_no_leakage, make_split  # noqa: E402
from evaluation.metrics import block_bootstrap_pr_auc, ci, pick_threshold, summarize  # noqa: E402

BANNER = "SAMPLE RESULTS ON SYNTHETIC DATA - pipeline test only, NOT findings"


def run(df, mode, seed=0, block_km=5.0, n_boot=200):
    sp = make_split(df, mode, block_km=block_km, seed=seed)
    check_no_leakage(df, sp, mode, block_km=block_km)
    tr, va, te = (df.iloc[sp[k]] for k in ("train", "val", "test"))
    for name, part in (("train", tr), ("val", va), ("test", te)):
        if part.historical_disaster_label.sum() < 5 or part.historical_disaster_label.nunique() < 2:
            raise RuntimeError(f"[{mode}] {name} split has too few positives ({int(part.historical_disaster_label.sum())}); widen data or change block size")
    y_tr, y_va, y_te = (p.historical_disaster_label.values for p in (tr, va, te))
    out, probs = {}, {}
    for fs, cols in FEATURE_SETS.items():
        for m in ("rf", "xgb"):
            pw = (y_tr == 0).sum() / max(1, y_tr.sum())
            pipe = build(m, seed, pw).fit(tr[cols], y_tr)
            cal = Calibrated(pipe, "sigmoid").fit_calibrator(va[cols], y_va)
            thr = pick_threshold(y_va, cal.predict_proba(va[cols]))  # threshold from VALIDATION
            p_te = cal.predict_proba(te[cols])
            probs[(fs, m)] = p_te
            out[f"{fs}|{m}"] = summarize(y_te, p_te, thr)
    boots = block_bootstrap_pr_auc(y_te, {f"{k[0]}|{k[1]}": v for k, v in probs.items()}, block_ids(te, block_km), n_boot, seed)
    for k in out:
        out[k]["pr_auc_ci95"] = ci(boots[k])
    # paired differences on the same resamples: does adding anthropogenic features (B3) beat rain+terrain (B1)?
    n = min(len(v) for v in boots.values())
    paired = {m: ci(boots[f"B3_full|{m}"][:n] - boots[f"B1_rain_terrain|{m}"][:n]) for m in ("rf", "xgb")}
    return {"mode": mode, "sizes": {k: int(len(v)) for k, v in sp.items()}, "results": out, "paired_B3_minus_B1_pr_auc_ci95": paired}


def to_markdown(res, banner):
    L = [f"# {banner}", ""]
    for r in res:
        L += [f"## Split: {r['mode']}  (sizes {r['sizes']})", "",
              "| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |", "|---|---|---|---|---|---|---|"]
        for k, v in r["results"].items():
            lo, hi = v["pr_auc_ci95"]
            L.append(f"| {k} | {v['pr_auc']:.3f} [{lo:.3f}, {hi:.3f}] | {v['roc_auc']:.3f} | {v['brier']:.3f} | {v['ece']:.3f} | {v['f1']:.3f} | {v['recall_top10pct']:.3f} |")
        L += ["", "Paired B3 - B1 PR-AUC difference, 95% block-bootstrap CI (interval containing 0 = no demonstrated gain): "
              + json.dumps({k: [round(x, 3) for x in v] for k, v in r["paired_B3_minus_B1_pr_auc_ci95"].items()}), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/sample/synthetic_panel.csv")
    ap.add_argument("--out", default="outputs/sample_runs")
    ap.add_argument("--modes", default="time,space,strict")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    try:
        df = pd.read_csv(a.data)
    except FileNotFoundError:
        sys.exit(f"Data not found: {a.data}. Run scripts/make_sample_data.py first.")
    real = df["data_source"].eq("real").all()
    out = Path(a.out if not real else "outputs/reports"); out.mkdir(parents=True, exist_ok=True)
    if not real and "reports" in str(out):
        sys.exit("Refusing to write synthetic-data results to a reports folder")
    banner = "REAL-DATA RESULTS" if real else BANNER
    res = []
    for mode in a.modes.split(","):
        try:
            res.append(run(df, mode, n_boot=a.n_boot))
        except RuntimeError as e:
            print("SKIPPED:", e)
    (out / "ablation_results.json").write_text(json.dumps({"banner": banner, "runs": res}, indent=1))
    (out / "ablation_report.md").write_text(to_markdown(res, banner))
    print(banner, "->", out)


if __name__ == "__main__":
    main()
