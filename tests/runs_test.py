"""
Tests for src/store/runs.py and the run_log table. Run from the repository
root:

    python -m tests.runs_test

The tests use an in-memory database, never the real one.

They cover:
    1. A run record holds the command, date, variant codes, settings and the
       reference files' checksums, and reads back unchanged.
    2. Records are kept in order, and a bad record is refused.
    3. The code version is the git commit, or "unknown" without git.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.score.bounds import score_variant
from src.score.settings import Settings
from src.store.database import (
    RUN_COLUMNS,
    connect,
    load_runs,
    save_day,
    save_run,
)
from src.store.runs import code_version, record_run, start_run
from tests.store_test import DAY_1, make_day


def test_a_run_record_holds_what_made_the_result() -> None:
    connection = connect(":memory:")
    save_day(connection, make_day(DAY_1), DAY_1, 96, 96)

    settings = Settings()
    run = start_run("run_sensitivity")
    run_id = record_run(connection, run, settings, date(2026, 10, 31),
                        "data/processed/x.csv")

    runs = load_runs(connection)
    assert list(runs.columns) == RUN_COLUMNS
    row = runs.iloc[0]
    assert row["run_id"] == run_id and run_id.endswith("-run_sensitivity")
    assert row["command"] == "run_sensitivity"
    assert row["assessment_date"] == "2026-10-31"
    assert row["score_variant"] == score_variant(settings)
    assert row["pair_variant"].startswith("pairs-")
    assert row["gdelt_days"] == f"{DAY_1} to {DAY_1} (1 days)"
    assert row["outputs"] == "data/processed/x.csv"

    # every setting is kept, readable as JSON
    stored = json.loads(row["settings"])
    assert stored["baseline_days"] == settings.baseline_days
    assert list(stored["band_percentiles"]) == list(settings.band_percentiles)

    # no reference files loaded in this test database
    assert json.loads(row["reference_files"]) == {}
    connection.close()


def test_runs_are_kept_in_order_and_bad_records_refused() -> None:
    connection = connect(":memory:")
    base = {c: None for c in RUN_COLUMNS}

    for i, when in enumerate(["2026-12-02T10:00:00", "2026-12-01T10:00:00"]):
        save_run(connection, {**base, "run_id": f"r{i}", "started_at": when,
                              "command": "x", "code_version": "abc",
                              "settings": "{}"})

    assert load_runs(connection)["run_id"].tolist() == ["r1", "r0"]

    try:
        save_run(connection, {"run_id": "bad"})
    except ValueError:
        pass
    else:
        raise AssertionError("a record missing columns should be refused")
    connection.close()


def test_the_code_version_is_a_commit_or_unknown() -> None:
    version = code_version()
    assert version == "unknown" or len(version.split("+")[0]) >= 7

    # a folder that is not a git repository
    assert code_version(Path("/")) == "unknown"


def test_the_run_id_starts_with_the_time() -> None:
    run = start_run("export_web")
    stamp = run["run_id"].split("-export_web")[0]
    assert pd.to_datetime(stamp, format="%Y%m%d-%H%M%S") is not None
    assert run["started_at"].startswith(stamp[:4])


def main() -> None:
    argparse.ArgumentParser().parse_args()
    tests = [
        test_a_run_record_holds_what_made_the_result,
        test_runs_are_kept_in_order_and_bad_records_refused,
        test_the_code_version_is_a_commit_or_unknown,
        test_the_run_id_starts_with_the_time,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
