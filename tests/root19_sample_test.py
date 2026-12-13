"""
Tests for src/root19_sample.py. Run from the repository root:

    python -m tests.root19_sample_test

No GDELT files are needed; the events are made up.

They cover:
    1. Which events can be sampled, and into which stratum they go.
    2. Drawing: quotas split over tiers, at most 2 per country-day,
       reserves, shortfalls, and the same seed giving the same sample.
    3. Country tiers by median daily events.
    4. Precision, the Wilson interval, unknown outcomes refused, and
       agreement between two codings.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.root19_sample import (
    MAX_PER_COUNTRY_DAY,
    SHEET_COLUMNS,
    agreement,
    candidates,
    check_outcomes,
    country_tiers,
    draw,
    precision_table,
    wilson,
)


def make_events() -> pd.DataFrame:
    """
    id place code actor1 actor2 lead  -> stratum
    1  US    190  USA    -      yes   190
    2  US    193  USA    USA    yes   193
    3  US    190  USA    -      no    excluded
    4  US    141  USA    -      yes   protest
    5  US    141  USA    -      no    (none: control is lead only)
    6  NI    190  NGA    USA    yes   (none: actor 2 foreign)
    7  US    190  USA    USA    yes   (none: target is media)
    8  US    010  USA    -      yes   (none: not unrest)
    """
    rows = [
        (1, "190", "USA", None, None, 1),
        (2, "193", "USA", "USA", None, 1),
        (3, "190", "USA", None, None, 0),
        (4, "141", "USA", None, None, 1),
        (5, "141", "USA", None, None, 0),
        (6, "190", "NGA", "USA", None, 1),
        (7, "190", "USA", "USA", "MED", 1),
        (8, "010", "USA", None, None, 1),
    ]
    frame = pd.DataFrame(rows, columns=[
        "GlobalEventID", "EventCode", "Actor1CountryCode",
        "Actor2CountryCode", "Actor2Type1Code", "IsRootEvent",
    ])
    frame["ActionGeo_CountryCode"] = np.where(frame["GlobalEventID"] == 6,
                                              "NI", "US")
    frame["EventRootCode"] = frame["EventCode"].str.slice(0, 2)
    frame["DATEADDED"] = "20261005120000"
    frame["Day"] = "20261005"
    frame["QuadClass"] = 4
    frame["GoldsteinScale"] = -5.0
    frame["NumMentions"] = 1
    frame["NumArticles"] = 1
    frame["AvgTone"] = -2.0
    for column in ("Actor1Type1Code", "Actor1Type2Code", "Actor1Type3Code",
                   "Actor2Type2Code", "Actor2Type3Code"):
        frame[column] = None
    frame["ActionGeo_FullName"] = "Somewhere"
    frame["Actor1Name"] = "POLICE"
    frame["Actor2Name"] = None
    frame["SOURCEURL"] = [f"http://example.com/{i}" for i in range(8)]

    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].astype("string")
    return frame


def make_pool(n_per: int = 30) -> pd.DataFrame:
    """
    n_per events per stratum for each of 6 countries over 10 days.
    """
    rows = []
    countries = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    for stratum in ("190", "193", "191", "protest", "excluded"):
        for c in countries:
            for i in range(n_per):
                rows.append({
                    "stratum": stratum, "date": f"2026-10-{1 + i % 10:02d}",
                    "iso3": c, "event_code": "190", "location": "x",
                    "actor1": "a", "actor2": "b",
                    "url": f"u/{stratum}/{c}/{i}", "event_id": len(rows),
                })
    return pd.DataFrame(rows)


TIERS = pd.Series({"AAA": "high", "BBB": "high", "CCC": "middle",
                   "DDD": "middle", "EEE": "low", "FFF": "low"})


# === 1. Candidates ===

def test_candidates_and_strata() -> None:
    found = candidates(make_events())
    by_url = dict(zip(found["url"], found["stratum"], strict=True))

    assert by_url == {
        "http://example.com/0": "190",
        "http://example.com/1": "193",
        "http://example.com/2": "excluded",
        "http://example.com/3": "protest",
    }
    # Sheet columns joined back from the right rows
    assert set(found["actor1"]) == {"POLICE"}
    assert set(found["iso3"]) == {"USA"}


# === 2. Drawing ===

QUOTAS = {"190": 9, "193": 6, "191": 3, "protest": 3, "excluded": 3}


def test_quotas_and_tiers() -> None:
    sheet, shortfalls = draw(make_pool(), TIERS, np.random.default_rng(1),
                             QUOTAS)
    main = sheet[sheet["role"] == "main"]

    assert list(sheet.columns) == SHEET_COLUMNS
    assert shortfalls == []
    assert main.groupby("stratum").size().to_dict() == QUOTAS
    # Equal numbers per tier
    assert set(main[main["stratum"] == "190"]
               .groupby("tier").size()) == {3}
    # Reserves exist for every stratum, and every row has an id
    assert set(sheet[sheet["role"] == "reserve"]["stratum"]) == set(QUOTAS)
    assert sheet["sample_id"].is_unique
    # Main rows come first
    assert (sheet["role"].iloc[:len(main)] == "main").all()


def test_at_most_two_per_country_day() -> None:
    sheet, _ = draw(make_pool(), TIERS, np.random.default_rng(2), QUOTAS)
    per = sheet.groupby(["iso3", "date"]).size()
    assert per.max() <= MAX_PER_COUNTRY_DAY


def test_same_seed_same_sample() -> None:
    a, _ = draw(make_pool(), TIERS, np.random.default_rng(7), QUOTAS)
    b, _ = draw(make_pool(), TIERS, np.random.default_rng(7), QUOTAS)
    c, _ = draw(make_pool(), TIERS, np.random.default_rng(8), QUOTAS)
    assert a["url"].tolist() == b["url"].tolist()
    assert a["url"].tolist() != c["url"].tolist()


def test_shortfall_reported() -> None:
    pool = make_pool(n_per=1)
    pool = pool[~((pool["stratum"] == "191") & (pool["iso3"] == "FFF"))]
    pool = pool[~((pool["stratum"] == "191") & (pool["iso3"] == "EEE"))]

    sheet, shortfalls = draw(pool, TIERS, np.random.default_rng(3),
                             {"191": 3})
    assert shortfalls == ["191 low: 0 of 1 available"]
    assert len(sheet[sheet["role"] == "main"]) == 2


# === 3. Tiers ===

def test_country_tiers() -> None:
    rows = []
    for iso3, n in [("AAA", 100), ("BBB", 90), ("CCC", 50), ("DDD", 40),
                    ("EEE", 5), ("FFF", 1)]:
        for d in ("2026-10-01", "2026-10-02", "2026-10-03"):
            rows.append({"iso3": iso3, "date": d, "n_events": n})
    tiers = country_tiers(pd.DataFrame(rows))

    assert tiers.to_dict() == {"AAA": "high", "BBB": "high",
                               "CCC": "middle", "DDD": "middle",
                               "EEE": "low", "FFF": "low"}


# === 4. Results ===

def coded_sheet(outcomes: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": [f"R{i:04d}" for i in range(len(outcomes))],
        "role": "main", "stratum": "190", "tier": "high",
        "outcome": outcomes,
    })


def test_precision_ignores_unavailable() -> None:
    coded = check_outcomes(coded_sheet(
        ["correct"] * 6 + ["not_force"] * 2 + ["unavailable"] * 2 + [""]))
    table = precision_table(coded, ["stratum"])
    row = table.iloc[0]

    assert row["coded"] == 10 and row["unavailable"] == 2
    assert row["precision"] == 6 / 8
    assert row["low_95"] < 0.75 < row["high_95"]
    assert row["not_force"] == 2


def test_wilson_matches_known_values() -> None:
    low, high = wilson(8, 10)
    assert abs(low - 0.4902) < 0.001 and abs(high - 0.9433) < 0.001
    assert all(np.isnan(wilson(0, 0)))


def test_unknown_outcome_refused() -> None:
    try:
        check_outcomes(coded_sheet(["correct", "maybe"]))
    except SystemExit as error:
        assert "maybe" in str(error)
    else:
        raise AssertionError("an unknown outcome was accepted")


def test_agreement_and_kappa() -> None:
    first = coded_sheet(["correct"] * 5 + ["not_force"] * 5)
    same = agreement(first, first)
    assert same["agreement"] == 1.0 and same["kappa"] == 1.0

    second = coded_sheet(["correct"] * 4 + ["not_force"] * 6)
    found = agreement(first, second)
    assert found["events"] == 10 and found["agreement"] == 0.9
    # Expected by chance: 0.5 * 0.4 + 0.5 * 0.6 = 0.5, so kappa 0.8
    assert abs(found["kappa"] - 0.8) < 1e-9


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    tests = [
        test_candidates_and_strata,
        test_quotas_and_tiers,
        test_at_most_two_per_country_day,
        test_same_seed_same_sample,
        test_shortfall_reported,
        test_country_tiers,
        test_precision_ignores_unavailable,
        test_wilson_matches_known_values,
        test_unknown_outcome_refused,
        test_agreement_and_kappa,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
