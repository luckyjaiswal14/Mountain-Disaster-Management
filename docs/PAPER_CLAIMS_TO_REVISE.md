# Paper / report / PPT: what must change once real results exist

Rule: no number in any deliverable may come from `outputs/sample_runs/` (synthetic) unless it is explicitly captioned as a pipeline check. Fill the items below only from `outputs/reports/label_audit.md`, `feature_quality.md` and `real_results.md` produced by YOUR run.

| Where | Current text | Change |
|---|---|---|
| Paper abstract, `\tbd` headline | placeholder | One sentence: n real events, period, PR-AUC with CI **and the rainfall-baseline PR-AUC next to it**; say EXPLORATORY if the report says so |
| `sections/data.tex` study area | "approximate placeholder bounding box" | District from FAO GAUL (or Survey of India), cell count from the static export; justify the district with the audit's event count |
| `data.tex` "Planned real-data sources" / Table 1 | "None has been ingested" | Replace with the table in `docs/REAL_DATA.md` (IDs, resolution, licence) once ingested; remove "unverified" |
| `data.tex` synthetic subsection | describes synthetic generator as the data | Keep as a short "pipeline verification" paragraph; do not discuss its numbers elsewhere |
| `data.tex` features | 14 features, equal-weight HDI | Replace with the real feature list (`real_features.py`), the leakage rules (30-day optical gap), cloud masking, and the correlation/VIF findings from `feature_quality.md`. Drop HDI unless you run the weight-sensitivity analysis |
| `experiments.tex` | B0-B4, single splits, 200 resamples | Spatial 5-fold + leave-one-year-out, pooled OOF, 500 block-bootstrap resamples, baselines incl. road-only |
| `experiments.tex` negative sampling `\tbd` | three schemes | Real run uses season-matched, road-reweighted negatives; state it and report sensitivity if you run others |
| `results.tex` Real-data subsection | `\tbd` | Insert `real_results.md` tables, paired differences vs the rain baseline, failure analysis, label-accuracy sensitivity (1/5/10 km) |
| `results.tex` Table "synth" | synthetic numbers | Keep only if captioned SYNTHETIC; better move to an appendix |
| Discussion / conclusion | claims about anthropogenic value, deep models | Only claim what the paired intervals support; if the CI contains 0, write "no demonstrated gain". CNN/fusion: state they were not run on real data and why |
| Draft-1 PDF (see `deliverables/Audit_Draft1_paper_vs_repo.md`) | 14,820 cells, 1,140 records, 92.15% accuracy, 14-28 day lead times, PostGIS, Twilio SMS | All 13 listed claims remain unsupported; do not submit |
| Progress report and PPT | "M0/M2 pending", synthetic metrics | Update status: real pipeline built, audit result, what is still pending (GEE run). Remove any metric not from a real run |
| Dashboard | SAMPLE MODE banner | Keep until `outputs/models/` contains models trained on the real panel; backend still serves the synthetic models (they also fail to load under scikit-learn 1.10, see README) |
| Accuracy statements | any figure near 90 % or 'high accuracy' | Only: best hold-out accuracy 0.876 (LightGBM) vs majority baseline 0.825, with the interval, recall, PR-AUC and balanced accuracy beside it (`docs/RESULTS_TEMPLATE.md`, section C). EXPLORATORY |
