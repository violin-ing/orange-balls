"""
Tests for src/pair_code_check.py. Run from the repository root:

    python -m tests.pair_code_check_test

No GDELT files are needed; the events are made up.

They cover:
    1. Counting by pair, root and QuadClass uses the same events as the
       stored pair table (aggregate.to_pair_day), written one way round.
    2. Excluding root codes takes them out of both the cooperative count
       and the total, and gives the smoothed share used by pairs.py.
    3. Root shares and band counts.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.pair_code_check import (
    band_counts,
    pair_code_counts,
    root_shares,
    scenario_scores,
)
from src.transform.aggregate import to_pair_day
from tests.aggregate_test import make_events


def test_counts_match_the_pair_table() -> None:
    events = make_events()
    counts = pair_code_counts(events)
    pairs = to_pair_day(events)

    assert int(counts["n"].sum()) == int(
        pairs["n_coop"].sum() + pairs["n_conflict"].sum())
    # Written one way round
    assert (counts["a"] < counts["b"]).all()
    # Event 1 (USA -> GBR, code 010, QuadClass 1) is GBR-USA, root 01
    row = counts[(counts["a"] == "GBR") & (counts["b"] == "USA")]
    assert row[["root", "quad", "n"]].values.tolist() == [["01", 1, 1]]


def counts_table() -> pd.DataFrame:
    """
    Pair A-B: 30 statements (01, QuadClass 1), 10 consults (04, QuadClass
    1), 20 threats (13, QuadClass 3), 10 fights (19, QuadClass 4).
    Pair C-D: 2 statements, 8 consults, 20 fights.
    """
    return pd.DataFrame([
        ("A", "B", "01", 1, 30), ("A", "B", "04", 1, 10),
        ("A", "B", "13", 3, 20), ("A", "B", "19", 4, 10),
        ("C", "D", "01", 1, 2), ("C", "D", "04", 1, 8),
        ("C", "D", "19", 4, 20),
    ], columns=["a", "b", "root", "quad", "n"])


def test_excluding_a_root_leaves_both_counts() -> None:
    scores = scenario_scores(counts_table(), frozenset({"01"}), 0.0)
    ab = scores[scores["a"] == "A"].iloc[0]
    assert (ab["n"], ab["coop"], ab["conflict"], ab["material"]) == \
        (40, 10, 30, 10)
    assert ab["value"] == 10 / 40


def test_smoothing_matches_pairs_py() -> None:
    a = 20.0
    scores = scenario_scores(counts_table(), frozenset(), a)
    p0 = (40 + 10) / (70 + 30)
    cd = scores[scores["a"] == "C"].iloc[0]
    assert abs(cd["value"] - (10 + a * p0) / (30 + a)) < 1e-12
    assert bool(cd["enough"]) and cd["n"] == 30


def test_root_shares() -> None:
    shares = root_shares(counts_table()).set_index("a")
    assert shares.loc["A", "share_01"] == 0.75
    assert shares.loc["C", "share_04"] == 0.8
    assert shares.loc["A", "events"] == 70


def test_band_counts() -> None:
    values = pd.Series([0.1, 0.2, 0.39, 0.5, 0.79, 0.95])
    assert band_counts(values, np.array([0.2, 0.4, 0.6, 0.8])) == \
        [1, 2, 1, 1, 1]


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    tests = [
        test_counts_match_the_pair_table,
        test_excluding_a_root_leaves_both_counts,
        test_smoothing_matches_pairs_py,
        test_root_shares,
        test_band_counts,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
