"""The SRN defined in the notebook learns the head-tail rule; without context it cannot."""

import sys

import numpy as np
import pytest

from srn.data import ROOT

sys.path.insert(0, str(ROOT / "notebooks"))
from srn_human_comparison import train  # noqa: E402


def tail_probability(recurrent):
    rng = np.random.default_rng(0)
    heads = rng.integers(3, size=(4, 800))
    middles = rng.integers(6, 12, size=(4, 800))
    streams = np.stack([heads, middles, heads + 3], axis=2).reshape(4, -1)
    _, prob, _, _ = train(streams, n_symbols=12, recurrent=recurrent)
    return prob[:, 2::3][:, -100:].mean()


def test_srn_learns_the_rule():
    assert tail_probability(recurrent=True) > 0.9


def test_network_without_memory_stays_at_chance():
    assert tail_probability(recurrent=False) == pytest.approx(1 / 3, abs=0.05)
