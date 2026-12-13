"""
Tests for the day selection in src/pull_day.py. Run from the repository
root:

    python -m tests.pull_day_test

No GDELT files are downloaded.

They cover:
    1. --catch-up pulls every day after the last complete stored day, up to
       yesterday, plus stored days that are incomplete.
    2. --catch-up with nothing stored is refused, and nothing is pulled when
       the database is up to date.
    3. The file manifest lists every file and which were read.
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from src.gdelt.filelist import GdeltFile
from src.pull_day import catch_up_days, manifest_for
from src.store.database import MANIFEST_COLUMNS


def log(rows: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "complete"])


def test_catch_up_fills_the_gap_and_incomplete_days() -> None:
    stored = log([("2026-11-08", 1), ("2026-11-09", 0), ("2026-11-10", 1)])
    days = catch_up_days(stored, date(2026, 11, 13))

    assert days == [date(2026, 11, 9), date(2026, 11, 11),
                    date(2026, 11, 12), date(2026, 11, 13)]


def test_catch_up_when_up_to_date_pulls_nothing() -> None:
    stored = log([("2026-11-10", 1)])
    assert catch_up_days(stored, date(2026, 11, 10)) == []


def test_catch_up_with_nothing_stored_is_refused() -> None:
    try:
        catch_up_days(log([]), date(2026, 11, 10))
    except SystemExit:
        return
    raise AssertionError("expected SystemExit")


def test_the_manifest_lists_every_file() -> None:
    files = [
        GdeltFile(url=f"http://data.gdeltproject.org/gdeltv2/"
                      f"20261110{h:02d}0000.export.CSV.zip",
                  size_bytes=100 + h, md5=f"md5-{h}",
                  stamp=f"20261110{h:02d}0000", stream="export")
        for h in range(3)
    ]
    read = {files[0].filename, files[2].filename}
    manifest = manifest_for(files, date(2026, 11, 10), read)

    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert manifest["read_ok"].tolist() == [True, False, True]
    assert manifest["md5"].tolist() == ["md5-0", "md5-1", "md5-2"]
    assert (manifest["date"] == "2026-11-10").all()


def main() -> None:
    argparse.ArgumentParser().parse_args()
    tests = [
        test_catch_up_fills_the_gap_and_incomplete_days,
        test_catch_up_when_up_to_date_pulls_nothing,
        test_catch_up_with_nothing_stored_is_refused,
        test_the_manifest_lists_every_file,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
