"""70/30 hold-out tests on a SYNTHETIC TEST FIXTURE: they check the split logic and leakage guards, not model quality."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from src.evaluation import holdout as H  # noqa: E402
from test_phase4_baselines import fixture_panel  # noqa: E402


def test_grouped_split_is_block_disjoint_and_about_70_30():
    df = fixture_panel(60, 10)
    tr, te, info = H.grouped_split(df, 0.3, seed=1)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == len(df)
    assert set(df.block_id.iloc[tr]).isdisjoint(df.block_id.iloc[te])
    assert abs(len(te) / len(df) - 0.3) < 0.05 and abs(info["test_pos_share"] - 0.3) < 0.08
    assert df.label.iloc[te].sum() > 0 and df.label.iloc[tr].sum() > 0


def test_split_is_reproducible_and_seed_dependent():
    df = fixture_panel(60, 10)
    a, b = H.grouped_split(df, 0.3, 7)[1], H.grouped_split(df, 0.3, 7)[1]
    c = H.grouped_split(df, 0.3, 8)[1]
    assert (a == b).all() and not np.array_equal(a, c)


def test_compact_date_cluster_across_blocks_is_kept_together():
    df = fixture_panel(40, 8).reset_index(drop=True)
    pos = df.index[df.label == 1]
    two = [pos[0], df.index[(df.block_id != df.block_id[pos[0]]) & (df.label == 1)][0]]   # two events in two different blocks
    df.loc[two, "date"] = "2012-06-16"
    g = H.build_groups(df, cluster_days=1, max_link_blocks=3)
    assert g[two[0]] == g[two[1]]
    for seed in range(5):
        tr, te, _ = H.grouped_split(df, 0.3, seed, max_link_blocks=3)
        assert (two[0] in te) == (two[1] in te)


def test_check_disjoint_raises_on_shared_block():
    df = fixture_panel(10, 6)
    idx = np.arange(len(df))
    with pytest.raises(AssertionError):
        H.check_disjoint(df, idx[::2], idx[1::2])        # rows of the same block on both sides


def test_random_row_split_is_labelled_leaky_and_shares_blocks():
    df = fixture_panel(40, 10)
    tr, te = H.random_row_split(df, 0.3, 1)
    assert set(df.block_id.iloc[tr]) & set(df.block_id.iloc[te])     # that is exactly the leak


def test_bad_test_size_rejected():
    with pytest.raises(ValueError):
        H.grouped_split(fixture_panel(10, 6), 1.2)
