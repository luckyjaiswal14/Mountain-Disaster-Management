"""Decision gate from the project brief: 150 pooled Garhwal positives, 50 Rudraprayag positives.

Counts are shown under three explicit scenarios so the verdict is not hidden inside one definition of "verified":
  permissive        : dated + geolocated + unique + not a documented non-rain trigger (accuracy/trigger may be unknown)
  accuracy_<=X km   : permissive AND documented location accuracy <= X km
  rain_documented   : trigger documented as rain AND documented accuracy <= X km
The gate also reports how many of those positives are really independent (distinct date x 10 km block clusters),
because one storm can generate hundreds of records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.audit import usable_mask


def clusters(x, block_km):
    if not len(x):
        return 0
    la = np.floor(x.lat / (block_km / 111.0))
    lo = np.floor(x.lon / (block_km / (111.0 * np.cos(np.radians(30.5)))))
    return int(pd.DataFrame({"d": x.event_date.values, "a": la.values, "b": lo.values}).drop_duplicates().shape[0])


def scenario_masks(k, g):
    acc = g["max_accuracy_km"]
    permissive = k.trigger_class != "non_rain"
    documented = permissive & k.location_accuracy_km.le(acc)
    rain = (k.trigger_class == "rain") & k.location_accuracy_km.le(acc)
    return {"permissive": permissive, f"accuracy_documented_<={acc:g}km": documented, f"rain_documented_<={acc:g}km": rain}


def verdict(n_pool, n_rud, g):
    notes = []
    if n_pool >= g["pooled_positives_min"]:
        pool = f"PROCEED with planned ML experiments ({n_pool} >= {g['pooled_positives_min']} pooled Garhwal positives)."
    else:
        pool = (f"FALL BACK to threshold-plus-susceptibility study ({n_pool} < {g['pooled_positives_min']}); do not force deep learning.")
    if n_rud >= g["rudraprayag_positives_substantial"]:
        rud = f"Rudraprayag has {n_rud} >= {g['rudraprayag_positives_substantial']}: a more substantial independent district evaluation can be considered."
    else:
        rud = f"Rudraprayag has {n_rud} < {g['rudraprayag_positives_substantial']}: keep it as an independent TRANSFER TEST and interpret with care."
    if n_rud < g["min_independent_test_positives"]:
        notes.append(f"Rudraprayag has fewer than {g['min_independent_test_positives']} positives: any result there is EXPLORATORY.")
    return pool, rud, notes


def run(df, cfg):
    g = cfg["gate"]
    p = cfg["study"]["period"]
    k = df[usable_mask(df) & df.in_domain & ~df.is_duplicate & df.event_date.between(p["start"], p["end"])]
    kg = k[k.in_garhwal]
    out = {"region_methods": k.region_method.value_counts().to_dict(), "scenarios": []}
    for name, m in scenario_masks(kg, g).items():
        sel = kg[m]
        rud = sel[sel.in_rudraprayag]
        pool_v, rud_v, notes = verdict(len(sel), len(rud), g)
        top_day = sel.event_date.value_counts()
        out["scenarios"].append({
            "scenario": name, "pooled_garhwal_positives": len(sel), "rudraprayag_positives": len(rud),
            "independent_clusters_garhwal": clusters(sel, g["cluster_block_km"]),
            "independent_clusters_rudraprayag": clusters(rud, g["cluster_block_km"]),
            "rudraprayag_by_method": rud.region_method.value_counts().to_dict(),
            "largest_single_day_share": float(top_day.iloc[0] / len(sel)) if len(sel) else np.nan,
            "largest_single_day": str(top_day.index[0].date()) if len(sel) else "",
            "largest_year_share": float(sel.event_date.dt.year.value_counts(normalize=True).iloc[0]) if len(sel) else np.nan,
            "pooled_verdict": pool_v, "rudraprayag_verdict": rud_v, "notes": notes})
    return out


def render_markdown(res, cfg, provisional):
    g = cfg["gate"]
    md = ["# Decision gate (Phase 1)", "",
          f"Rules (project working thresholds, not universal standards): pooled Garhwal >= {g['pooled_positives_min']}; "
          f"Rudraprayag >= {g['rudraprayag_positives_substantial']} for a substantial independent evaluation; < {g['min_independent_test_positives']} test positives = exploratory.", ""]
    if provisional:
        md += ["> **PROVISIONAL**: region membership is approximate (no district polygons). Re-run after `scripts/fetch_boundaries.py`.", ""]
    t = pd.DataFrame([{k: v for k, v in s.items() if k not in ("pooled_verdict", "rudraprayag_verdict", "notes", "rudraprayag_by_method")} for s in res["scenarios"]])
    md += [t.to_markdown(index=False, floatfmt=".2f"), ""]
    for s in res["scenarios"]:
        md += [f"## Scenario: {s['scenario']}", f"- {s['pooled_verdict']}", f"- {s['rudraprayag_verdict']}",
               f"- Rudraprayag positives by region method: {s['rudraprayag_by_method']}"] + [f"- {n}" for n in s["notes"]]
        if s["largest_single_day_share"] == s["largest_single_day_share"] and s["largest_single_day_share"] > 0.3:
            md.append(f"- Caution: {100 * s['largest_single_day_share']:.0f}% of these positives fall on one day ({s['largest_single_day']}). "
                      f"Only {s['independent_clusters_garhwal']} distinct date x {g['cluster_block_km']:g} km clusters exist, so effective sample size is far smaller than the raw count.")
        md.append("")
    md += ["`permissive` keeps records whose accuracy/trigger are undocumented (e.g. GSI Bhusanket rows in the shared repository); "
           "the stricter scenarios drop them. Which scenario is acceptable is a scientific judgement for you and your supervisor, not a code default."]
    return "\n".join(md) + "\n"
