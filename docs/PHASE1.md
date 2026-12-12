# Phase 1: foundation, inventory, audit, decision gate

No model has been trained. Everything below is about whether the labels can support the study.

## What was added (existing code kept; old tests still pass)
```
configs/config.yaml            all Phase-1 parameters (sources, region fallbacks, dedup rule, gate thresholds)
main.py                        python main.py phase1
src/data/inventory.py          schema (24 columns incl. provenance + licence_status), accuracy/trigger parsing
src/data/collect_data.py       loaders: NASA GLC/COOLR CSV, shared repo positives_v5.csv, generic NRSC/GSI/other CSV
src/data/deduplicate.py        date+distance de-duplication (flags, never deletes), sensitivity table
src/data/regions.py            Garhwal/Rudraprayag flags: polygons > source district code > coarse box (method recorded per row)
src/data/audit.py              audit tables + report
src/data/decision_gate.py      150 / 50 / 30 rules under three explicit scenarios, plus independence check
scripts/fetch_boundaries.py    district polygons from geoBoundaries (run on your machine)
scripts/fetch_coolr.py         NASA COOLR/GLC via the ArcGIS REST service -> data/raw/nasa_glc.csv (fetch_glc.py is the old 2016-only export)
tests/test_phase1_inventory.py 9 tests (dedup, regions, gate, loaders)
data/raw/shared_repo/          copy of positives_v5.csv + SOURCE.txt (upstream commit 469b44e)
```
Outputs: `data/inventory/inventory_raw.csv`, `inventory_deduplicated.csv`, `reports/results/data_audit.md`, `decision_gate.md|json`, `reports/tables/audit_*.csv`.

## Commands
```
pip install -r requirements.txt
python scripts/fetch_boundaries.py         # district polygons -> data/external/boundaries/ (needed for exact Garhwal/Rudraprayag counts)
python scripts/fetch_coolr.py              # NASA COOLR/GLC -> data/raw/nasa_glc.csv
python main.py phase1                      # rebuild inventory, audit, gate
python -m pytest -q tests/test_phase1_inventory.py
```
NRSC / GSI files: put your CSV in `data/raw/`, set `enabled: true` and the column mapping under `sources:` in the config.

## Design decisions to review
* **Duplicates.** Between different sources: same day and <= 2 km. Inside one source: same day and <= 0.1 km only, because the shared inventory has many genuinely distinct slides on one day a few hundred metres apart. Duplicates are flagged, never deleted. The sensitivity table shows the choice barely matters for the current data.
* **Accuracy and trigger are never guessed.** The shared repository has neither, so those rows are `unknown`. They are counted only in the `permissive` gate scenario.
* **Trigger classes** come from the GLC vocabulary mapping in the config (`flooding` and `cloudburst` are mapped to rain; change if you disagree).
* **Region.** Without polygons, membership uses the source's district code (Bhusanket `slide_no`, where `RPG` is an assumption) and coarse boxes. These are provisional.
* **Independence.** The gate also counts distinct (date x 10 km) clusters, because one storm produces hundreds of records.

## Licence / provenance (action needed)
The shared repository has no LICENSE file, so default copyright applies; the underlying GSI Bhusanket terms were not checked. Ask the repository authors for permission, cite them and GSI, and keep `licence_status` visible. The loader writes this status on every row.

## Not reached from the build sandbox
NASA data portals, geoBoundaries (the raw GitHub file is an LFS pointer), Earth Engine and OSM were not reachable. Nothing from them was invented.
