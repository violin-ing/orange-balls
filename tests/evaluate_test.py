"""
Tests for src/score/evaluate.py. Run from the repository root:

    python -m tests.evaluate_test

The tests use small, made-up countries, never the real database.

They cover:
    1. Criteria correlations: strong pairs are found, strongest first, and
       weak ones are left out; each criterion's correlation with the score.
    2. Leaving criteria out: an identical variant agrees completely, and
       rank shifts and band changes are counted correctly.
    3. Income: the straight line through score against log GDP, and the
       sign of the divergence.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.score.evaluate import (
    compare_variant,
    criterion_correlations,
    criterion_vs_score,
    gdp_comparison,
    strong_pairs,
)

COUNTRIES = ["A", "B", "C", "D", "E", "F"]

# a and b put countries in the same order; c in the reverse order;
# d is unrelated to the others
NORM = pd.DataFrame({
    "a": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "b": [0.15, 0.25, 0.35, 0.45, 0.55, 0.65],
    "c": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
    "d": [0.5, 0.1, 0.6, 0.2, 0.4, 0.3],
}, index=COUNTRIES)


# === CRITERIA CORRELATIONS ===

def test_strong_pairs_are_found_strongest_first() -> None:
    pairs = strong_pairs(criterion_correlations(NORM))

    found = {(r.criterion_a, r.criterion_b): r.rho for r in pairs.itertuples()}
    assert found[("a", "b")] == 1.0
    assert found[("a", "c")] == -1.0
    # d is weakly related to everything, so it never appears
    assert "d" not in set(pairs["criterion_a"]) | set(pairs["criterion_b"])
    # strongest first, by size
    assert pairs["rho"].abs().is_monotonic_decreasing


def test_each_criterion_against_the_score() -> None:
    score = NORM["a"] * 0.5 + 0.2
    found = criterion_vs_score(NORM, score)

    assert found["a"] == 1.0
    assert found["c"] == -1.0
    assert abs(found["d"]) < 0.7


# === LEAVING CRITERIA OUT ===

def scored(values: list[float], bands: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"score": values, "band": bands}, index=COUNTRIES)


def test_an_identical_variant_agrees_completely() -> None:
    base = scored([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 3, 4, 5])
    summary, rows = compare_variant(base, base)

    assert summary["rank_correlation"] == 1.0
    assert summary["same_band_share"] == 1.0
    assert summary["mean_rank_shift"] == 0.0
    assert (rows["rank_shift"] == 0).all()


def test_rank_shifts_and_band_changes_are_counted() -> None:
    base = scored([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 3, 4, 5])
    # A moves from lowest to highest and from band 1 to band 4
    other = scored([0.7, 0.2, 0.3, 0.4, 0.5, 0.6], [4, 2, 3, 3, 4, 5])
    summary, rows = compare_variant(base, other)

    assert rows.index[0] == "A"  # the biggest mover comes first
    assert rows.loc["A", "rank_shift"] == 5
    assert summary["moved_two_bands"] == 1
    assert abs(summary["same_band_share"] - 5 / 6) < 1e-12

    # countries missing from either side are left out
    summary, _ = compare_variant(base, other.drop(index="F"))
    assert summary["countries"] == 5


# === INCOME ===

def test_divergence_is_measured_from_the_line_through_log_gdp() -> None:
    gdp = pd.Series([1000, 2000, 4000, 8000, 16000, 32000], index=COUNTRIES,
                    dtype=float)
    # the score rises evenly with log GDP, except that E is well above it
    score = pd.Series(np.log(gdp.to_numpy()) / 20, index=COUNTRIES)
    score["E"] += 0.03  # small enough to keep E below F

    summary, rows = gdp_comparison(score, gdp)
    assert summary["countries"] == 6
    assert summary["rho"] == 1.0  # same order despite the bump
    assert rows.index[-1] == "E"  # highest residual last
    assert rows.loc["E", "residual"] > 0.02


def test_too_few_countries_with_gdp_is_refused() -> None:
    score = pd.Series([0.5, 0.6], index=["A", "B"])
    try:
        gdp_comparison(score, pd.Series([1000.0, 2000.0], index=["A", "B"]))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def main() -> None:
    argparse.ArgumentParser().parse_args()
    tests = [
        test_strong_pairs_are_found_strongest_first,
        test_each_criterion_against_the_score,
        test_an_identical_variant_agrees_completely,
        test_rank_shifts_and_band_changes_are_counted,
        test_divergence_is_measured_from_the_line_through_log_gdp,
        test_too_few_countries_with_gdp_is_refused,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
