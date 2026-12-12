"""Phase 1 tests. Frames below are TEST FIXTURES built in memory to check logic (dedup, accuracy parsing, gate rules);
they are never written to the inventory and never reported as data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import audit, collect_data, decision_gate, deduplicate, inventory, regions  # noqa: E402

CFG = inventory.load_config()


def rec(i, date, lat, lon, source="GSI_Bhusanket", via="direct", acc=np.nan, trig="unknown", code=""):
    return dict(event_id=f"E{i}", event_date=pd.Timestamp(date), lat=lat, lon=lon, source=source, via=via,
                location_accuracy_km=acc, trigger_class=trig, district_code_raw=code, state="")


def frame(rows):
    return inventory.finalize(pd.DataFrame(rows))


def test_accuracy_and_trigger_parsing():
    assert inventory.parse_accuracy_km("exact") == 0 and inventory.parse_accuracy_km("5km") == 5
    assert np.isnan(inventory.parse_accuracy_km("unknown")) and np.isnan(inventory.parse_accuracy_km(None))
    assert inventory.classify_trigger("Downpour", CFG) == "rain"
    assert inventory.classify_trigger("earthquake", CFG) == "non_rain"
    assert inventory.classify_trigger("other", CFG) == "unknown" and inventory.classify_trigger(np.nan, CFG) == "unknown"


def test_cross_source_duplicates_removed_and_priority_respected():
    df = frame([rec(0, "2013-06-16", 30.50, 79.00, "NASA_GLC", "direct", acc=5),
                rec(1, "2013-06-16", 30.51, 79.01, "GSI_Bhusanket", "direct"),     # ~1.4 km, other source, same day -> dup
                rec(2, "2013-06-17", 30.50, 79.00, "GSI_Bhusanket", "direct"),     # other day -> kept
                rec(3, "2013-06-16", 30.80, 79.00, "GSI_Bhusanket", "direct")])    # same day, 33 km -> kept
    r = deduplicate.deduplicate(df, 0, 2.0, CFG["dedup"]["source_priority"], 0.1)
    assert r.is_duplicate.tolist() == [True, False, False, False]   # Bhusanket outranks GLC, so the GLC row is dropped
    assert r.duplicate_of[0] == "E1"


def test_same_source_nearby_slides_are_not_merged_but_reentries_are():
    df = frame([rec(0, "2025-08-17", 32.4421, 75.5315), rec(1, "2025-08-17", 32.4421, 75.53151),   # ~1 m: re-entry
                rec(2, "2025-08-17", 32.4470, 75.5315)])                                          # ~540 m: distinct slide
    r = deduplicate.deduplicate(df, 0, 2.0, CFG["dedup"]["source_priority"], 0.1)
    assert r.is_duplicate.tolist() == [False, True, False]


def test_undated_or_ungeolocated_never_merged():
    df = frame([rec(0, "2013-06-16", 30.5, 79.0), rec(1, None, 30.5, 79.0), rec(2, "2013-06-16", np.nan, np.nan)])
    assert not deduplicate.deduplicate(df, 0, 2.0, (), 0.1).is_duplicate.any()


def test_region_fallback_code_beats_bbox_and_flags_method():
    df = frame([rec(0, "2013-06-16", 30.5, 79.0, code="RUD"), rec(1, "2013-06-16", 30.5, 79.0, code="BAG"),
                rec(2, "2013-06-16", 30.5, 79.0), rec(3, "2013-06-16", 40.0, 90.0)])
    r, info = regions.assign(df, CFG, ROOT / "does_not_exist")
    assert not info["polygons"]
    assert r.in_rudraprayag.tolist() == [True, False, True, False]
    assert r.in_garhwal.tolist() == [True, False, True, False]
    assert r.region_method.tolist() == ["district_code", "district_code", "bbox_approx", "none"]


def test_gate_scenarios_and_cluster_warning():
    rows = [rec(i, "2013-06-16", 30.5 + 0.0001 * i, 79.0, acc=1.0, trig="rain", code="RUD") for i in range(160)]
    df = frame(rows)
    df, _ = regions.assign(df, CFG, ROOT / "nope")
    df["is_duplicate"] = False
    res = decision_gate.run(df, CFG)
    s = {x["scenario"]: x for x in res["scenarios"]}["accuracy_documented_<=5km"]
    assert s["pooled_garhwal_positives"] == 160 and "PROCEED" in s["pooled_verdict"]
    assert s["independent_clusters_garhwal"] == 1            # one day, one 10 km block
    assert "one day" in decision_gate.render_markdown(res, CFG, True)


def test_gate_fallback_below_threshold():
    pool, rud, notes = decision_gate.verdict(149, 10, CFG["gate"])
    assert "FALL BACK" in pool and "TRANSFER" in rud and notes


def test_shared_repo_loader_leaves_unknowns_unknown(tmp_path):
    p = tmp_path / "p.csv"
    pd.DataFrame({"id": ["BH_1"], "lat": [30.5], "lon": [79.0], "event_date": ["2013-06-16"], "event_end": ["2013-06-17"],
                  "range_days": [2], "state": ["UK"], "source": ["Bhusanket"], "tier": ["A"], "also_in_glc": [False],
                  "slide_no": ["UK/RUD/53N/2013/01"]}).to_csv(p, index=False)
    d = collect_data.load_shared_repo(p, CFG)
    assert np.isnan(d.location_accuracy_km[0]) and d.trigger_raw.isna()[0]
    assert d.district_code_raw[0] == "RUD" and d.date_precision[0] == "range" and d.source[0] == "GSI_Bhusanket"


def test_glc_loader_parses_accuracy_and_trigger(tmp_path):
    p = tmp_path / "g.csv"
    pd.DataFrame({"event_id": [1], "event_date": ["07/25/2013 12:00:00 AM"], "latitude": [30.8], "longitude": [78.6],
                  "location_accuracy": ["5km"], "landslide_trigger": ["downpour"], "event_title": ["t"],
                  "event_description": ["d"], "admin_division_name": ["Uttarakhand"]}).to_csv(p, index=False)
    d = collect_data.load_nasa_glc(p, CFG)
    assert d.location_accuracy_km[0] == 5 and d.event_date[0] == pd.Timestamp("2013-07-25")
