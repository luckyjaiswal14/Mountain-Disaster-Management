"""Phase 4 runner: baselines only (I-D thresholds, antecedent rule, road-only, environmental logistic, optional susceptibility prior).

Three validation schemes (spatial-block CV, leave-one-year-out, leave-Rudraprayag-out), pooled out-of-fold predictions on the SAME rows
for every model, block-bootstrap CIs, paired differences vs the Kanungo & Sharma threshold. Results with < min_test_positives
positives are labelled EXPLORATORY. Probabilities describe the SAMPLED panel (1:5 sampled negatives), not real-world landslide risk.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import spatial_validation as V
from src.models.baselines import LogisticBaseline, SusceptibilityPrior
from src.models.rainfall_threshold import AntecedentRule, IDThreshold

log = logging.getLogger("baselines")


def build_models(cfg, df):
    b = cfg["baselines"]
    prod = b["rain_product"]
    models = {}
    for key, tag in (("kanungo_sharma_2014", "ID_KanungoSharma2014"), ("saha_bera_2024", "ID_SahaBera2024")):
        t = b["id_thresholds"][key]
        models[tag] = IDThreshold(tag, t["a"], t["b"], prod, b["id_durations_days"])
    models["Road_only_LR"] = LogisticBaseline("Road_only_LR", b["road_features"], log_features=b["road_features"])
    env = [c if c in df else f"{prod}_{c}" for c in b["environmental_features"]]
    models["Environmental_LR"] = LogisticBaseline("Environmental_LR", [c for c in env if c in df])
    if "susceptibility" in df:
        models["Susceptibility_prior"] = SusceptibilityPrior()
    if "road_bias_weight" in df:
        models["Environmental_LR_roadweighted"] = LogisticBaseline("Environmental_LR_roadweighted", [c for c in env if c in df])
    return models


def _oof(models, df, splits, rate):
    n = len(df)
    S = {m: np.full(n, np.nan) for m in models}
    P = {m: np.full(n, np.nan) for m in models}
    A = {m: np.full(n, np.nan) for m in models}
    tested = np.zeros(n, bool)
    y = df.label.to_numpy()
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        for name, m in models.items():
            w = df["road_bias_weight"].to_numpy()[tr] if name.endswith("roadweighted") else None
            m.fit(df.iloc[tr], y[tr], w)
            d = df.iloc[te]
            S[name][te] = m.score(d) if hasattr(m, "score") else m.predict_proba(d)
            if hasattr(m, "predict_proba"):
                P[name][te] = m.predict_proba(d)
                A[name][te] = (P[name][te] >= 0.5) if not isinstance(m, IDThreshold) else m.alert(d)
        tested[te] = True
    return S, P, A, tested


def run(df: pd.DataFrame, cfg: dict, outdir: Path) -> dict:
    b = cfg["baselines"]
    need = [f"{b['rain_product']}_rain_{d}d" for d in b["id_durations_days"]] + ["road_dist_km", "block_id", "year", "label", "in_rudraprayag"]
    miss = [c for c in need if c not in df]
    if miss:
        raise SystemExit(f"panel_features.csv lacks {miss}. Finish the Phase 2/3 exports (see docs/PHASE3.md) and run `python main.py phase3`.")
    outdir.mkdir(parents=True, exist_ok=True)
    schemes = {"spatial_block_cv": V.spatial_block_cv(df, b["cv"]["n_splits"], cfg["seed"]),
               "leave_one_year_out": V.leave_one_year_out(df), "leave_rudraprayag_out": V.leave_rudraprayag_out(df)}
    min_pos = cfg["gate"]["min_independent_test_positives"]
    results, boots, notes = {}, [], []
    for sname, splits in schemes.items():
        if not splits:
            notes.append(f"- {sname}: no usable folds"); continue
        models = build_models(cfg, df)
        S, P, A, tested = _oof(models, df, splits, b["alert_rate"])
        # same test rows for every model: rows tested by all and with finite scores everywhere
        ok = tested.copy()
        for m in models:
            ok &= np.isfinite(S[m])
        d = df[ok]
        y = d.label.to_numpy()
        n_pos = int(y.sum())
        clusters = d[d.label == 1].assign(day=lambda x: x.date.astype(str)).drop_duplicates(["day", "block_id"]).shape[0]
        flag = "EXPLORATORY (< %d test positives)" % min_pos if n_pos < min_pos else "ok (>= %d test positives; check independence)" % min_pos
        rows = []
        for m in models:
            alert = A[m][ok] if np.isfinite(A[m][ok]).all() else None
            r = M.summarize(y, S[m][ok], P[m][ok] if np.isfinite(P[m][ok]).any() else None, alert, b["alert_rate"])
            r["model"] = m
            rows.append(r)
        tab = pd.DataFrame(rows).set_index("model")
        tab.to_csv(outdir / f"baseline_{sname}.csv")
        results[sname] = tab
        if n_pos >= 2 and len(np.unique(y)) == 2:
            ref = "ID_KanungoSharma2014"
            bt = M.block_bootstrap(y, {m: S[m][ok] for m in models}, d.block_id.to_numpy(), "pr_auc", ref, b["cv"]["n_boot"], cfg["seed"], b["alert_rate"])
            bt.insert(0, "scheme", sname); boots.append(bt)
        notes.append(f"- **{sname}**: {len(d)} test rows, {n_pos} test positives in {clusters} distinct (date x block) clusters -> {flag}")
    if boots:
        pd.concat(boots).to_csv(outdir / "baseline_bootstrap_ci.csv", index=False)
    return {"tables": results, "notes": notes, "bootstrap": pd.concat(boots) if boots else None}


def render(res, cfg) -> str:
    md = ["# Phase 4: baselines (REAL panel; every row EXPLORATORY unless its note says otherwise)", "",
          "Models: published I-D thresholds, road-only logistic, environmental logistic"
          + (", susceptibility prior" if any("Susceptibility_prior" in t.index for t in res["tables"].values()) else "")
          + ". Same test rows for all models within a scheme; out-of-fold predictions; block-bootstrap CIs on PR-AUC. "
            "Probabilities describe the sampled panel, not real-world risk. PR-AUC on a 1:5 sampled panel has a chance level near 0.17, not 0.", "",
          "\n".join(res["notes"]), ""]
    for s, t in res["tables"].items():
        md += [f"## {s}", "", t.round(3).to_markdown(), ""]
    if res["bootstrap"] is not None:
        md += ["## PR-AUC block-bootstrap intervals and paired differences vs the Kanungo & Sharma threshold", "",
               res["bootstrap"].round(3).to_markdown(index=False), "",
               "A paired interval that contains 0 means: no demonstrated improvement over the threshold."]
    u = [k for k, v in cfg["baselines"]["id_thresholds"].items() if not v["units_verified"]]
    if u:
        md += ["", f"**Units not verified from the paper text for: {', '.join(u)}.** Treat those rows as provisional."]
    return "\n".join(md) + "\n"
