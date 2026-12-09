#!/usr/bin/env python3
"""M7-M9: train RF, XGB, LSTM, CNN; calibrate; fuse; categorise; explain; save artifacts.

Usage: python training/train_hybrid.py --data-dir data/sample --out outputs/models/synthetic_sample
On synthetic data everything is stamped SAMPLE and reports go to outputs/sample_runs/. Not findings.
"""
import argparse, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from feature_engineering.features import FEATURE_SETS
from models.tabular import build
from models.deep import SEQ_LEN, build_cnn, build_lstm, fit, fit_seq_scaler, make_sequences
from models.hybrid import Platt, categorize, category_thresholds, tune_weights, xgb_contributions
from training.splits import block_ids, check_no_leakage, make_split
from evaluation.metrics import block_bootstrap_pr_auc, ci, pick_threshold, summarize
from sklearn.inspection import permutation_importance

SEED = 0
GATE_AUC = 0.60


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/sample")
    ap.add_argument("--out", default="outputs/models/synthetic_sample")
    ap.add_argument("--report-dir", default="outputs/sample_runs")
    ap.add_argument("--mode", default="strict", choices=["time", "space", "strict"])
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    D = Path(a.data_dir)
    try:
        df = pd.read_csv(D / "synthetic_panel.csv"); rain = pd.read_csv(D / "synthetic_daily_rain.csv")
        pz = np.load(D / "synthetic_patches.npz")
    except FileNotFoundError as e:
        sys.exit(f"{e}. Run scripts/make_sample_data.py first.")
    data_mode = "real" if df["data_source"].eq("real").all() else "synthetic"
    banner = "REAL-DATA RESULTS" if data_mode == "real" else "SAMPLE RESULTS ON SYNTHETIC DATA - pipeline test only, NOT findings"
    cols = FEATURE_SETS["B3_full"]

    sp = make_split(df, a.mode); check_no_leakage(df, sp, a.mode)
    tr, va, te = (df.iloc[sp[k]].reset_index(drop=True) for k in ("train", "val", "test"))
    y = {k: v.historical_disaster_label.values for k, v in zip(("tr", "va", "te"), (tr, va, te))}

    cal, P_va, P_te, raw_te = {}, {}, {}, {}
    # --- tabular
    pipes = {}
    for m in ("rf", "xgb"):
        pw = (y["tr"] == 0).sum() / y["tr"].sum()
        pipes[m] = build(m, SEED, pw).fit(tr[cols], y["tr"])
        cal[m] = Platt().fit(pipes[m].predict_proba(va[cols])[:, 1], y["va"])
        P_va[m] = cal[m](pipes[m].predict_proba(va[cols])[:, 1]); P_te[m] = cal[m](pipes[m].predict_proba(te[cols])[:, 1])
    # --- LSTM
    S = {k: make_sequences(v, rain) for k, v in (("tr", tr), ("va", va), ("te", te))}
    mean, std = fit_seq_scaler(S["tr"])  # TRAIN only
    Sn = {k: (v - mean) / std for k, v in S.items()}
    lstm = build_lstm(SEQ_LEN, S["tr"].shape[-1], SEED); ep = fit(lstm, Sn["tr"], y["tr"], Sn["va"], y["va"])
    cal["lstm"] = Platt().fit(lstm.predict(Sn["va"], verbose=0).ravel(), y["va"])
    P_va["lstm"] = cal["lstm"](lstm.predict(Sn["va"], verbose=0).ravel()); P_te["lstm"] = cal["lstm"](lstm.predict(Sn["te"], verbose=0).ravel())
    # --- CNN (patch per cell; patches assigned to splits via the row's block, so no patch/block overlap across splits)
    cid = {c: i for i, c in enumerate(pz["cell_id"])}
    Pt = {k: pz["patches"][[cid[c] for c in v.cell_id]].astype("float32") / 255.0 for k, v in (("tr", tr), ("va", va), ("te", te))}
    cnn = build_cnn(Pt["tr"].shape[1:], SEED); ep2 = fit(cnn, Pt["tr"], y["tr"], Pt["va"], y["va"])
    cal["cnn"] = Platt().fit(cnn.predict(Pt["va"], verbose=0).ravel(), y["va"])
    P_va["cnn"] = cal["cnn"](cnn.predict(Pt["va"], verbose=0).ravel()); P_te["cnn"] = cal["cnn"](cnn.predict(Pt["te"], verbose=0).ravel())

    members = ["rf", "xgb", "lstm", "cnn"]
    Mva, Mte = (np.column_stack([P[m] for m in members]) for P in (P_va, P_te))
    # Gate: a member must show real signal on VALIDATION (ROC-AUC >= 0.60) to enter the fusion; survivors get equal weights.
    # Weight tuning on a small validation set is reported but NOT used (it tends to overfit; see report).
    from sklearn.metrics import roc_auc_score
    val_auc = {m: float(roc_auc_score(y["va"], Mva[:, i])) for i, m in enumerate(members)}
    gate = np.array([val_auc[m] >= GATE_AUC for m in members], float)
    if gate.sum() == 0:
        sys.exit("No member passed the validation gate; nothing to fuse")
    eq = gate / gate.sum(); excluded = [m for m, g in zip(members, gate) if not g]
    w_t, val_ap_t = tune_weights(Mva, y["va"])
    use_tuned = False
    w = eq
    variants = {"tabular_only(rf+xgb)": Mte[:, :2].mean(1), "tab+lstm": Mte[:, [0, 1, 2]].mean(1), "tab+cnn": Mte[:, [0, 1, 3]].mean(1),
                "fusion_gated_equal": Mte @ eq, "fusion_all4_equal": Mte.mean(1), "fusion_tuned": Mte @ w_t}
    allp = {**{m: P_te[m] for m in members}, **variants}
    out = {}
    for k, p in allp.items():
        pv = {"fusion_gated_equal": Mva @ eq, "fusion_all4_equal": Mva.mean(1), "fusion_tuned": Mva @ w_t, "tabular_only(rf+xgb)": Mva[:, :2].mean(1),
              "tab+lstm": Mva[:, [0, 1, 2]].mean(1), "tab+cnn": Mva[:, [0, 1, 3]].mean(1)}.get(k, P_va.get(k))
        out[k] = summarize(y["te"], p, pick_threshold(y["va"], pv))
    boots = block_bootstrap_pr_auc(y["te"], allp, block_ids(te), a.n_boot, SEED)
    nb = min(len(v) for v in boots.values())
    for k in out: out[k]["pr_auc_ci95"] = ci(boots[k])
    paired = {f"{x} minus {z}": ci(boots[x][:nb] - boots[z][:nb]) for x, z in [
        ("lstm", "xgb"), ("cnn", "xgb"), ("tab+lstm", "tabular_only(rf+xgb)"), ("tab+cnn", "tabular_only(rf+xgb)"),
        ("fusion_gated_equal", "tabular_only(rf+xgb)"), ("fusion_gated_equal", "xgb"), ("fusion_tuned", "fusion_gated_equal")]}

    # --- categories from validation scores of the chosen fusion
    thr = category_thresholds(Mva @ w); cats = categorize(Mte @ w, thr)
    rates = {b: {"n": int((cats == b).sum()), "event_rate": float(y["te"][cats == b].mean()) if (cats == b).any() else None}
             for b in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]}
    rv = [r["event_rate"] for r in rates.values() if r["event_rate"] is not None]
    monotone = all(x <= y_ for x, y_ in zip(rv, rv[1:]))

    # --- explainability
    contrib = xgb_contributions(pipes["xgb"], te[cols])
    gimp = pd.Series(np.abs(contrib).mean(0), index=cols).sort_values(ascending=False)
    pi = permutation_importance(pipes["rf"], va[cols], y["va"], scoring="average_precision", n_repeats=5, random_state=SEED)
    rfimp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)

    # --- save artifacts
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipes["rf"], O / "rf.joblib"); joblib.dump(pipes["xgb"], O / "xgb.joblib")
    lstm.save(O / "lstm.keras"); cnn.save(O / "cnn.keras"); np.savez(O / "lstm_scaler.npz", mean=mean, std=std)
    (O / "fusion.json").write_text(json.dumps({"members": members, "weights": list(map(float, w)), "weights_tuned_candidate": list(map(float, w_t)),
                                               "used_tuned": bool(use_tuned), "category_thresholds": thr,
                                               "calibrators": {k: v.state() for k, v in cal.items()}}, indent=1))
    manifest = {"data_mode": data_mode, "banner": banner, "split_mode": a.mode, "feature_columns": cols, "seq_len": SEQ_LEN,
                "validation_auc": val_auc, "excluded_members": excluded, "score_semantics": "relative_risk_index (NOT a real-world probability: negatives are sampled; no prior correction applied)",
                "members": members, "test_metrics": out, "epochs": {"lstm": ep, "cnn": ep2}}
    (O / "manifest.json").write_text(json.dumps(manifest, indent=1))
    R = Path(a.report_dir); R.mkdir(parents=True, exist_ok=True)
    (R / "hybrid_results.json").write_text(json.dumps({"banner": banner, "split": a.mode, "sizes": {k: len(v) for k, v in sp.items()},
                                                       "metrics": out, "paired_pr_auc_diff_ci95": paired, "category_event_rates_test": rates,
                                                       "categories_monotone": monotone, "weights": dict(zip(members, map(float, w))), "excluded_members": excluded, "validation_roc_auc": val_auc,
                                                       "xgb_mean_abs_shap": gimp.to_dict(), "rf_permutation_importance": rfimp.to_dict()}, indent=1))
    lines = [f"# {banner}", f"Split: {a.mode}; sizes {{k: len(v) for k, v in sp.items()}}".replace("{k: len(v) for k, v in sp.items()}", str({k: len(v) for k, v in sp.items()})), "",
             "| model | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | F1 | recall@top10% |", "|---|---|---|---|---|---|---|"]
    for k, v in out.items():
        lines.append(f"| {k} | {v['pr_auc']:.3f} [{v['pr_auc_ci95'][0]:.3f}, {v['pr_auc_ci95'][1]:.3f}] | {v['roc_auc']:.3f} | {v['brier']:.3f} | {v['ece']:.3f} | {v['f1']:.3f} | {v['recall_top10pct']:.3f} |")
    lines += ["", "Paired PR-AUC differences (95% block-bootstrap CI; interval containing 0 = no demonstrated gain):"]
    lines += [f"- {k}: [{v[0]:.3f}, {v[1]:.3f}]" for k, v in paired.items()]
    lines += ["", f"Fusion weights used: { {m: round(float(x), 2) for m, x in zip(members, w)} }; excluded by validation gate (ROC-AUC < {GATE_AUC}): {excluded}; validation ROC-AUC: { {m: round(v, 3) for m, v in val_auc.items()} }. Tuned-weights candidate (NOT used): { {m: round(float(x), 2) for m, x in zip(members, w_t)} }", "",
              "Observed test event rate per category (should rise LOW to CRITICAL): " + json.dumps(rates), f"Monotone: {monotone}", "",
              "XGBoost mean |SHAP| (association with model output, not causation): " + json.dumps({k: round(v, 3) for k, v in gimp.head(6).items()}),
              "RF permutation importance (val, PR-AUC drop): " + json.dumps({k: round(v, 4) for k, v in rfimp.head(6).items()})]
    (R / "hybrid_report.md").write_text("\n".join(lines))
    print(banner, "->", O, R)


if __name__ == "__main__":
    main()
