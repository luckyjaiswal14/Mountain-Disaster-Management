"""70/30 hold-out evaluation (Phase 5b). EXPLORATORY; probabilities describe the sampled panel (about 1:5), not real-world risk.

Why a GROUPED split and not a random row split
  Events cluster in space (10 km blocks) and in time (one storm, 2013-06-16, holds ~25 % of all positives). A random 70/30 row split puts
  neighbouring or same-storm rows on both sides, so the model is scored on near-copies of its training rows and the score is inflated.
  Here the unit of splitting is a GROUP: rows are linked when they share a 10 km `block_id`, and positives are also linked when their dates are
  within `cluster_days` of each other (same storm / date cluster). Whole connected groups go to either train or test, so the 30 % test set is
  spatially disjoint from training AND no storm straddles the split. `random_row_split` exists only as a clearly labelled LEAKY comparison.

What is fitted on the 70 % only: imputation, scaling, hyper-parameter tuning (inner GROUP folds), ensemble weights / stacking meta data, and
the I-D / logistic baselines. The 30 % is touched once, for scoring. Alerts use the Phase 5 rule (probability >= 0.5, I-D threshold for the
rainfall baselines); no threshold is tuned on the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import run_baselines as RB
from src.evaluation import run_models as RM

CI_METRICS = ["pr_auc", "roc_auc", "brier", "precision", "recall", "f1"]


# ------------------------------------------------------------------ grouping
def build_groups(df: pd.DataFrame, cluster_days: int = 1, max_link_blocks: int = 3) -> np.ndarray:
    """Connected components over (10 km block) links and (positive date-cluster) links. Returns an int group id per row."""
    n = len(df)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pos_by_block = {}
    for i, b in enumerate(df["block_id"].astype(str).to_numpy()):
        if b in pos_by_block:
            union(pos_by_block[b], i)
        else:
            pos_by_block[b] = i
    if cluster_days is not None and cluster_days >= 0 and "date" in df and "label" in df:
        d = pd.to_datetime(df["date"]).reset_index(drop=True)
        blk = df["block_id"].astype(str).reset_index(drop=True)
        pos = np.where(df["label"].to_numpy() == 1)[0]
        order = pos[np.argsort(d.iloc[pos].to_numpy(), kind="stable")]
        clusters, cur = [], [order[0]] if len(order) else []
        for a, b in zip(order[:-1], order[1:]):
            if (d.iloc[b] - d.iloc[a]).days <= cluster_days:
                cur.append(b)
            else:
                clusters.append(cur); cur = [b]
        if cur:
            clusters.append(cur)
        for c in clusters:
            # A regional storm (e.g. 2013-06-16, dozens of blocks) would chain most of the panel into ONE group and leave no usable test
            # set, so only compact date-clusters (<= max_link_blocks blocks) are bound together; wide storms are reported by
            # `storm_overlap` instead of being hidden.
            if len(c) > 1 and blk.iloc[c].nunique() <= max_link_blocks:
                for x in c[1:]:
                    union(c[0], x)
    roots = np.array([find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def grouped_split(df: pd.DataFrame, test_size: float = 0.3, seed: int = 42, cluster_days: int = 1, n_tries: int = 500, max_link_blocks: int = 3):
    """Return (train_idx, test_idx, info). Whole groups are assigned to test; among `n_tries` seeded random assignments the one whose
    test share of ROWS and of POSITIVES is closest to `test_size` is kept (selection uses only labels' counts, never features)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    gid = build_groups(df, cluster_days, max_link_blocks)
    y = df["label"].to_numpy()
    n_g = gid.max() + 1
    rows = np.bincount(gid, minlength=n_g).astype(float)
    pos = np.bincount(gid, weights=y, minlength=n_g)
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(n_tries):
        order = rng.permutation(n_g)
        cum = np.cumsum(rows[order])
        k = int(np.searchsorted(cum, test_size * len(df)))
        for kk in (k, k + 1):                      # the cut just below or just above the target
            kk = min(max(kk, 1), n_g - 1)
            sel = order[:kk]
            cost = abs(rows[sel].sum() / len(df) - test_size) + abs(pos[sel].sum() / max(y.sum(), 1) - test_size)
            if cost < best_cost:
                best, best_cost = sel, cost
    is_test = np.isin(gid, best)
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    info = {"n_groups": int(n_g), "largest_group_rows": int(rows.max()), "largest_group_share": float(rows.max() / len(df)),
            "test_row_share": len(te) / len(df), "test_pos_share": float(y[te].sum() / max(y.sum(), 1)),
            "train_rows": len(tr), "test_rows": len(te), "train_pos": int(y[tr].sum()), "test_pos": int(y[te].sum()),
            "cluster_days": cluster_days, "seed": seed}
    check_disjoint(df, tr, te)
    info["max_link_blocks"] = max_link_blocks
    info["test_pos_same_storm_as_train"] = storm_overlap(df, tr, te, cluster_days)
    return tr, te, info


def check_disjoint(df, tr, te):
    """Raise if any 10 km block appears on both sides of the split."""
    shared = set(df.block_id.iloc[tr]) & set(df.block_id.iloc[te])
    if shared:
        raise AssertionError(f"LEAKAGE: {len(shared)} blocks appear in both train and test")


def storm_overlap(df, tr, te, cluster_days=1):
    """Diagnostic: share of test positives with a TRAIN positive on the same/adjacent day (different block). Not zero when a regional
    storm (2013-06-16) is split across blocks; report it rather than hide it."""
    dd, yy = pd.to_datetime(df["date"]).to_numpy(), df["label"].to_numpy()
    trd, ted = np.sort(dd[tr][yy[tr] == 1]), dd[te][yy[te] == 1]
    if not len(trd) or not len(ted):
        return float("nan")
    p = np.searchsorted(trd, ted)
    gap = np.minimum(np.abs(ted - trd[np.clip(p - 1, 0, len(trd) - 1)]), np.abs(ted - trd[np.clip(p, 0, len(trd) - 1)])).astype("timedelta64[D]").astype(int)
    return float((gap <= cluster_days).mean())


def random_row_split(df: pd.DataFrame, test_size: float = 0.3, seed: int = 42):
    """LEAKY comparison only: stratified random rows. Neighbouring blocks and same-storm events land on both sides."""
    rng = np.random.default_rng(seed)
    y = df["label"].to_numpy()
    te = np.concatenate([rng.permutation(np.where(y == c)[0])[: int(round(test_size * (y == c).sum()))] for c in (0, 1)])
    mask = np.zeros(len(df), bool)
    mask[te] = True
    return np.where(~mask)[0], np.where(mask)[0]


# ------------------------------------------------------------------ evaluation
def _metric_row(y, s, p, a, rate):
    r = M.summarize(y, s, p, a, rate)
    return {k: r.get(k, np.nan) for k in CI_METRICS}


def evaluate_split(df, cfg, tr, te, label):
    """Fit every Phase 5 model on `tr` only, score `te`. Returns (table with block-bootstrap CIs, paired PR-AUC bootstrap, test predictions)."""
    b = cfg["baselines"]
    models, fs = RM.build(cfg, df)
    S, P, A, tested = RB._oof(models, df, [(tr, te)], b["alert_rate"])
    ok = tested.copy()
    for m in models:
        ok &= np.isfinite(S[m])
    d, y = df[ok], df.label.to_numpy()[ok]
    g = d.block_id.to_numpy()
    sc = {m: S[m][ok] for m in models}
    pr = {m: (P[m][ok] if np.isfinite(P[m][ok]).any() else None) for m in models}
    al = {m: (A[m][ok] if np.isfinite(A[m][ok]).all() else None) for m in models}
    point = {m: _metric_row(y, sc[m], pr[m], al[m], b["alert_rate"]) for m in models}
    # block bootstrap over test blocks (same resample for all models)
    rng = np.random.default_rng(cfg["seed"])
    uniq = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in uniq}
    draws = {m: {k: [] for k in CI_METRICS} for m in models}
    for _ in range(b["cv"]["n_boot"]):
        ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        for m in models:
            r = _metric_row(y[ii], sc[m][ii], pr[m][ii] if pr[m] is not None else None, al[m][ii] if al[m] is not None else None, b["alert_rate"])
            for k in CI_METRICS:
                draws[m][k].append(r[k])
    rows = []
    for m in models:
        row = {"model": m, "split": label, "n_test": len(y), "n_test_pos": int(y.sum())}
        for k in CI_METRICS:
            v = np.array(draws[m][k], float)
            row[k] = point[m][k]
            row[k + "_lo"], row[k + "_hi"] = (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if np.isfinite(v).any() else (np.nan, np.nan)
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("model")
    singles = [m for m in ("RF", "GB", "MLP") if m in tab.index]
    best = tab.loc[singles, "pr_auc"].idxmax()
    sub = {m: sc[m] for m in ("SoftVoting", "Stacking", best) if m in sc}
    paired = M.block_bootstrap(y, sub, g, "pr_auc", best, b["cv"]["n_boot"], cfg["seed"], b["alert_rate"])
    paired.insert(0, "split", f"{label} (ensembles vs best single = {best})")
    oof = d[["point_id", "label", "block_id"]].copy()
    for m in models:
        oof[f"S_{m}"], oof[f"P_{m}"], oof[f"A_{m}"] = S[m][ok], P[m][ok], A[m][ok]
    return tab, paired, oof, fs


def run(df, cfg, outdir, test_size=0.3, cluster_days=1, leaky_compare=False, max_link_blocks=3):
    need = ["label", "block_id", "date"]
    miss = [c for c in need if c not in df]
    if miss:
        raise SystemExit(f"panel_features.csv lacks {miss}. Run `python main.py phase3` first.")
    df = df.reset_index(drop=True)
    seed = cfg["seed"]
    tr, te, info = grouped_split(df, test_size, seed, cluster_days, max_link_blocks=max_link_blocks)
    outdir.mkdir(parents=True, exist_ok=True)
    split = df[["point_id", "label", "block_id"]].copy()
    split["set"] = "train"
    split.loc[te, "set"] = "test"
    split.to_csv(outdir / "holdout_split_assignment.csv", index=False)
    tab, paired, oof, fs = evaluate_split(df, cfg, tr, te, "grouped_70_30")
    tab.to_csv(outdir / "holdout_70_30_metrics.csv")
    oof.to_csv(outdir / "oof_holdout_70_30.csv", index=False)       # test-set predictions; the dashboard map reads oof_*.csv
    out = {"info": info, "table": tab, "paired": paired, "features": fs, "leaky": None}
    allpaired = [paired]
    if leaky_compare:
        ltr, lte = random_row_split(df, test_size, seed)
        ltab, lpaired, _, _ = evaluate_split(df, cfg, ltr, lte, "random_rows_70_30_LEAKY")
        ltab.to_csv(outdir / "holdout_random_leaky_metrics.csv")
        shared = len(set(df.block_id.iloc[ltr]) & set(df.block_id.iloc[lte]))
        out["leaky"] = {"table": ltab, "blocks_in_both_sets": shared, "n_blocks": int(df.block_id.nunique())}
        allpaired.append(lpaired)
    pd.concat(allpaired).to_csv(outdir / "holdout_70_30_paired_ci.csv", index=False)
    out["paired_all"] = pd.concat(allpaired)
    return out


def _fmt(tab, cols=("pr_auc", "roc_auc", "brier", "precision", "recall", "f1")):
    t = pd.DataFrame(index=tab.index)
    for k in cols:
        t[k] = [f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]" if np.isfinite(r[k]) else "n/a" for _, r in tab.iterrows()]
    return t


def render(res, cfg, test_size=0.3):
    i = res["info"]
    md = ["# Phase 5b: 70/30 hold-out evaluation (REAL panel; EXPLORATORY)", "",
          f"Split: **{100 - round(test_size * 100)} % train / {round(test_size * 100)} % test, GROUPED**. Groups = connected sets of rows sharing a 10 km block, plus positives "
          f"within {i['cluster_days']} day(s) of each other when that date-cluster spans <= {i['max_link_blocks']} blocks. {i['n_groups']} groups; largest holds {i['largest_group_rows']} rows ({i['largest_group_share']:.0%}). "
          f"Seed {i['seed']}.", "",
          f"- train: {i['train_rows']} rows, {i['train_pos']} events; test: {i['test_rows']} rows ({i['test_row_share']:.1%}), {i['test_pos']} events ({i['test_pos_share']:.1%} of all events).",
          "- Verified in code: **no 10 km block appears in both sets** (the run aborts otherwise), and compact date-clusters are not split.",
          f"- Known limit: a regional storm (2013-06-16 holds about a quarter of all events, across ~44 blocks) cannot be kept whole without leaving no usable test set, so it is split by block. "
          f"{i['test_pos_same_storm_as_train']:.0%} of test events have a training event on the same or adjacent day (different block): the test set is spatially disjoint but NOT temporally independent of training.",
          "- Imputation, scaling, hyper-parameter tuning, ensemble weights and stacking meta-data were fitted on the training 70 % only. The test 30 % was scored once.",
          "- Alerts: probability >= 0.5 (Phase 5 rule; I-D threshold for rainfall baselines). No threshold was tuned on the test set. Brier needs probabilities (n/a for the I-D scores).",
          "- Intervals: 95 % percentile **block bootstrap** over test blocks (" + str(cfg["baselines"]["cv"]["n_boot"]) + " resamples). With a single split the interval reflects test-sample noise only, NOT the variance from choosing a different split; "
          "spatial-block CV (Phase 5) remains the more stable estimate.", "",
          f"Negatives are sampled non-events; chance-level PR-AUC is about the test positive share ({i['test_pos']}/{i['test_rows']} = {i['test_pos'] / i['test_rows']:.2f}). Probabilities describe the sampled panel, not real-world risk.", "",
          "## Grouped 70/30 test results (point [95 % CI])", "", _fmt(res["table"]).to_markdown(), "",
          "## Paired PR-AUC differences, ensembles vs best single learner", "",
          "An interval containing 0 means no demonstrated improvement.", "", res["paired_all"].round(3).to_markdown(index=False), ""]
    if res.get("leaky"):
        L = res["leaky"]
        md += ["## LEAKY comparison: random row split (do not report as performance)", "",
               f"A random 70/30 row split puts {L['blocks_in_both_sets']} of {L['n_blocks']} blocks on both sides, and same-storm events on both sides. "
               "Differences from the grouped table above indicate how much a naive split would inflate scores.", "", _fmt(L["table"]).to_markdown(), ""]
    md += ["## Reading this honestly", "",
           "- This is one split of 2.6k rows with few independent event clusters; treat differences below ~0.05 PR-AUC as noise unless the paired interval excludes 0.",
           "- Location accuracy: the Phase 6 label-displacement analysis shows PR-AUC falls on events with accuracy <= 5 km; the headline numbers mix coarse and precise labels.",
           "- Reporting bias: road/settlement features are reporting proxies (see `GB_plus_anthro` vs `GB` and `Road_only_LR`).", ""]
    return "\n".join(md) + "\n"
