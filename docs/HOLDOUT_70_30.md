# 70/30 hold-out evaluation (EXPLORATORY)

Run: `python main.py holdout --leaky-compare`   (code: `src/evaluation/holdout.py`; test: `tests/test_holdout_70_30.py`; about 4-8 minutes on a laptop)

## What it does
Fits the same model set as Phase 5 (I-D thresholds, road-only LR, environmental LR, RF, GB, MLP, SoftVoting, Stacking, `*_plus_anthro`) on **70 % of the panel** and scores
the other **30 %** once. Imputation, scaling, hyper-parameter tuning (inner group folds), ensemble weights and stacking meta-data see the 70 % only.
Metrics: PR-AUC, ROC-AUC, Brier, precision, recall, F1, each with a 95 % **block-bootstrap** interval over test blocks. Alerts use probability >= 0.5 (the I-D
threshold for the rainfall baselines); nothing is tuned on the test set.

## Why the split is grouped, not random rows
Landslide events are strongly clustered in space and time. Rows from the same 10 km block (and Type A negatives, which share a place with their positive) are near-copies;
a random row split puts them on both sides and the test score then measures memorisation of neighbours. So the unit of splitting is a **group**: rows sharing a `block_id`
are always together, and positives within 1 day of each other are also bound together when that date-cluster spans at most 3 blocks. Whole groups go to test until about 30 % of rows
(and about 30 % of events) are held out. The code aborts if any block is on both sides.

**Known limit.** The 2013-06-16 storm holds about a quarter of all events across ~44 blocks. Binding it whole would put most of the panel in one group and leave no usable
test set (tested: 17 test events), so it is split by block. The report prints the share of test events that have a training event on the same or adjacent day: the test set
is spatially disjoint but not temporally independent of training. Spatial-block CV in Phase 5 has the same property.

`--leaky-compare` also scores a stratified random-row 70/30 split, **labelled LEAKY**, only to show how much a naive split inflates scores. Never report it as performance.

## Outputs
`reports/results/holdout_70_30.md`; `reports/tables/holdout_70_30_metrics.csv` (point + `_lo`/`_hi`), `holdout_70_30_paired_ci.csv`, `holdout_random_leaky_metrics.csv`,
`holdout_split_assignment.csv` (which point is train/test), `oof_holdout_70_30.csv` (test-set predictions, also shown on the dashboard map).

## Reading it
One split with few independent event clusters: the interval covers test-sample noise only, not the choice of split. Treat PR-AUC differences under ~0.05 as noise unless the
paired interval excludes 0. Chance-level PR-AUC is the test positive share (~0.17). Scores are relative risk on a sampled panel, not probabilities of real-world occurrence.

The same split is reused by the five-model comparison: `docs/FIVE_MODEL.md` (`python main.py fivemodel`).
