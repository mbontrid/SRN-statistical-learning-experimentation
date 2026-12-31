"""The loaders must reflect the experiment's design, and the published CSVs must be current."""

import numpy as np
import pandas as pd
import pytest

from srn.data import PUBLIC_DIR, as_streams, load_stim_s1, load_tr24


@pytest.fixture(scope="module")
def tr24():
    return load_tr24()


@pytest.fixture(scope="module")
def stim():
    return load_stim_s1()


def test_tr24_has_six_participants_with_ten_sessions(tr24):
    sizes = tr24.groupby(["participant", "session"]).size()
    assert sizes.index.tolist() == [(p, s) for p in range(1, 7) for s in range(1, 11)]
    assert (sizes == 648).all()


def test_head_fixes_tail(tr24):
    streams, symbols = as_streams(tr24)
    triplets = symbols[streams].reshape(-1, 3)
    pairs = {(h, t) for h, _, t in triplets}
    assert pairs == {("a", "d"), ("b", "e"), ("c", "f")}
    assert len({tuple(t) for t in triplets}) == 72


def test_stim_words_have_two_then_three_items(stim):
    assert stim.groupby("language")["position"].max().to_dict() == {1: 2, 2: 3}
    assert stim["language"].is_monotonic_increasing
    assert np.array_equal(np.sort(stim["item"].unique()), np.arange(1, 13))


def test_published_csvs_match_the_raw_files(tr24, stim):
    published = pd.read_csv(PUBLIC_DIR / "tr24.csv", dtype={"label": str})
    pd.testing.assert_frame_equal(published, tr24, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(PUBLIC_DIR / "stim_s1.csv"), stim, check_dtype=False)
