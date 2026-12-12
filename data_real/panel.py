"""Build the (cell, date) training points from real events + sampled negatives.

Negative design (documented because it determines what the model can possibly learn):
  * negatives are cell-days with NO recorded event within +/- exclude_days in the same or adjacent cell.
    'No record' is not 'no landslide' (unreported events); this is label noise we cannot remove.
  * match_season: negatives are drawn from the same calendar months as positives, so the model cannot score by season alone.
  * road_bias_control: negative cells are drawn with probability proportional to the density ratio of the
    positives' road-distance distribution to the cell distribution (histogram reweighting), so road proximity
    alone does not separate classes.
Prevalence is therefore a SAMPLING choice; scores are relative risk, not probabilities per cell-day.
"""
import numpy as np
import pandas as pd


def _road_weights(cells, pos_cells, bins=8):
    if "road_dist_km" not in cells or len(pos_cells) == 0:
        return np.ones(len(cells))
    edges = np.unique(np.quantile(cells["road_dist_km"].dropna(), np.linspace(0, 1, bins + 1)))
    b_all = np.clip(np.digitize(cells["road_dist_km"], edges[1:-1]), 0, len(edges) - 2)
    pc = cells.set_index("cell_id").loc[pos_cells, "road_dist_km"]
    b_pos = np.clip(np.digitize(pc, edges[1:-1]), 0, len(edges) - 2)
    p_pos = np.bincount(b_pos, minlength=len(edges) - 1) / max(1, len(b_pos)) + 1e-3
    p_all = np.bincount(b_all, minlength=len(edges) - 1) / len(b_all) + 1e-3
    return (p_pos / p_all)[b_all]


def build_points(cells, events, start, end, cfg, seed=42):
    p = cfg["panel"]
    rng = np.random.default_rng(seed)
    pos = events[["cell_id", "date"]].drop_duplicates().copy()
    pos["label"] = 1
    n_neg = int(len(pos) * p["negatives_per_positive"])
    cells = cells.reset_index(drop=True)
    w = _road_weights(cells, pos["cell_id"].to_numpy()) if p.get("road_bias_control") else np.ones(len(cells))
    w = w / w.sum()
    all_days = pd.date_range(start, end)
    months = pos["date"].dt.month.to_numpy()
    r_c, c_c = cells["cell_id"].to_numpy() // 10000, cells["cell_id"].to_numpy() % 10000
    cell_pos = {cid: (r, c) for cid, r, c in zip(cells["cell_id"], r_c, c_c)}
    ex = pd.Timedelta(days=p["exclude_days_around_event"])
    ev_by = {}
    for cid, d in zip(pos["cell_id"], pos["date"]):
        ev_by.setdefault(cell_pos[cid], []).append(d)

    def near_event(cid, d):
        r, c = cell_pos[cid]
        return any(abs(d - e) <= ex for dr in (-1, 0, 1) for dc in (-1, 0, 1) for e in ev_by.get((r + dr, c + dc), ()))

    rows, seen, tries = [], set(), 0
    while len(rows) < n_neg and tries < n_neg * 50:
        tries += 1
        cid = int(cells["cell_id"].to_numpy()[rng.choice(len(cells), p=w)])
        if p.get("match_season"):
            m = int(rng.choice(months))
            pool = all_days[all_days.month == m]
        else:
            pool = all_days
        d = pool[rng.integers(len(pool))]
        if (cid, d) in seen or near_event(cid, d):
            continue
        seen.add((cid, d))
        rows.append((cid, d, 0))
    neg = pd.DataFrame(rows, columns=["cell_id", "date", "label"])
    pts = pd.concat([pos, neg], ignore_index=True).merge(cells[["cell_id", "latitude", "longitude"]], on="cell_id")
    pts["date"] = pts["date"].dt.strftime("%Y-%m-%d")
    pts.insert(0, "row_id", np.arange(len(pts)))
    return pts
