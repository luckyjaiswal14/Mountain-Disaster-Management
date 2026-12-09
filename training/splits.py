"""M4 spatial-block + chronological splits with buffer and embargo.

Modes: 'time' (chronological only), 'space' (blocks only), 'strict' (unseen blocks AND later period).
"""
import numpy as np
import pandas as pd

KM_PER_DEG_LAT = 111.0


def assign_blocks(lat, lon, block_km=5.0):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    by = np.floor((lat - lat.min()) * KM_PER_DEG_LAT / block_km).astype(int)
    kmlon = KM_PER_DEG_LAT * np.cos(np.radians(lat.mean()))
    bx = np.floor((lon - lon.min()) * kmlon / block_km).astype(int)
    return by, bx


def make_split(df, mode="strict", block_km=5.0, embargo_days=30, seed=0,
               frac=(0.6, 0.2, 0.2), buffer=True, group=4):
    """Return dict of index arrays {'train','val','test'} (indices of df)."""
    assert mode in {"time", "space", "strict"}
    df = df.reset_index(drop=True)
    d = pd.to_datetime(df["date"])
    train = np.ones(len(df), bool); val = train.copy(); test = train.copy()

    if mode in {"time", "strict"}:
        q1, q2 = d.quantile(frac[0]), d.quantile(frac[0] + frac[1])
        emb = pd.Timedelta(days=embargo_days)
        t_train, t_val, t_test = d <= q1 - emb, (d > q1) & (d <= q2 - emb), d > q2
        train, val, test = train & t_train.values, val & t_val.values, test & t_test.values

    if mode in {"space", "strict"}:
        # Blocks are assigned in contiguous groups (group x group blocks) so the buffer only trims
        # group boundaries; assigning single blocks at random would leave almost no train blocks
        # that do not touch a val/test block.
        by, bx = assign_blocks(df["latitude"], df["longitude"], block_km)
        blk = pd.Series(by * 100000 + bx)
        grp = pd.Series((by // group) * 100000 + (bx // group))
        ug = np.array(sorted(set(grp)))
        order = np.random.default_rng(seed).permutation(len(ug))
        n_tr, n_va = int(frac[0] * len(ug)), int(frac[1] * len(ug))
        tr_g, va_g, te_g = (set(ug[order[:n_tr]]), set(ug[order[n_tr:n_tr + n_va]]), set(ug[order[n_tr + n_va:]]))
        tr_b = set(blk[grp.isin(tr_g)]); va_b = set(blk[grp.isin(va_g)]); te_b = set(blk[grp.isin(te_g)])
        if buffer:  # drop train blocks touching a val/test block (8-neighbourhood)
            near = {b + dy * 100000 + dx for b in (va_b | te_b) for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
            tr_b = {b for b in tr_b if b not in near}
        isin = lambda S: blk.isin(S).values
        train, val, test = train & isin(tr_b), val & isin(va_b), test & isin(te_b)

    return {"train": np.where(train)[0], "val": np.where(val)[0], "test": np.where(test)[0]}


def block_ids(df, block_km=5.0):
    by, bx = assign_blocks(df["latitude"], df["longitude"], block_km)
    return by * 100000 + bx


def check_no_leakage(df, split, mode, block_km=5.0, embargo_days=30):
    """Raise AssertionError if a block spans two splits (space/strict) or time ordering/embargo is violated."""
    df = df.reset_index(drop=True)
    if mode in {"space", "strict"}:
        b = block_ids(df, block_km)
        sets = {k: set(b[v]) for k, v in split.items()}
        assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]), "block shared across splits"
    if mode in {"time", "strict"}:
        d = pd.to_datetime(df["date"])
        tr, va, te = (d.iloc[split[k]] for k in ("train", "val", "test"))
        gap = pd.Timedelta(days=embargo_days)
        assert va.min() - tr.max() >= gap, "train/val embargo violated"
        assert te.min() - va.max() >= gap, "val/test embargo violated"
    allidx = np.concatenate(list(split.values()))
    assert len(allidx) == len(set(allidx)), "row in more than one split"
    return True
