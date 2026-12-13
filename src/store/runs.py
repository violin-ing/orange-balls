"""
Run provenance: a record of every run of a command that produces results,
so any score, band, export or evaluation result can be traced back to
exactly what made it.

Each record (the run_log table, src/store/database.py) holds:
    run_id           e.g. "20261213-084512-run_sensitivity"
    started_at       when the run started (UTC)
    command          which command produced the result
    assessment_date  the date scored, where there is one
    code_version     the git commit, with "+changes" if the code had
                     uncommitted changes, or "unknown" without git
    score_variant, fast_variant, pair_variant
                     the codes that name the settings (src/score/bounds.py,
                     src/score/pairs.py), so results can be matched to the
                     bounds and cut points they used
    gdelt_days       the complete GDELT days available, e.g.
                     "2026-05-14 to 2026-11-10 (181 days)"
    reference_files  each reference source's file name and SHA-256 checksum
    settings         every setting, as JSON
    outputs          where the results were written

Commands call start_run() when they begin and finish_run() when they have
written their results; finish_run() stores the record and prints the run_id,
so it can be quoted in the write-up. List the runs with
python -m src.store.runs. Nothing about articles is stored, only these
descriptions.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

from src.score.bounds import fast_variant, score_variant
from src.score.pairs import pair_variant
from src.score.settings import Settings
from src.store.database import (
    DB_PATH,
    connect,
    load_pull_log,
    load_reference_files,
    load_runs,
    save_run,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def code_version(root: Path = REPO_ROOT) -> str:
    """
    The current git commit (short form), with "+changes" when there are
    uncommitted changes to tracked files, or "unknown" if git is missing.
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain",
             "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"

    return commit + ("+changes" if changes else "")


def start_run(command: str) -> dict:
    """
    Note the start of a run: its time and id. Pass the result to
    record_run() once the results are written.
    """
    started = datetime.now(UTC)
    return {
        "run_id": started.strftime("%Y%m%d-%H%M%S") + "-" + command,
        "started_at": started.isoformat(timespec="seconds"),
        "command": command,
    }


def _gdelt_days(connection: sqlite3.Connection) -> str:
    log = load_pull_log(connection)
    days = sorted(log.loc[log["complete"] == 1, "date"])
    if not days:
        return "none"
    return f"{days[0]} to {days[-1]} ({len(days)} days)"


def _reference_files(connection: sqlite3.Connection) -> str:
    files = load_reference_files(connection)
    return json.dumps({
        r.source: {"file": r.file_name, "sha256": r.sha256}
        for r in files.itertuples()
    }, sort_keys=True)


def record_run(
        connection: sqlite3.Connection,
        run: dict,
        settings: Settings,
        assessment_date: date | None = None,
        outputs: str = "",
    ) -> str:
    """
    Store the record of a finished run and return its run_id.
    """
    row = {
        **run,
        "assessment_date": (assessment_date.isoformat()
                            if assessment_date else None),
        "code_version": code_version(),
        "score_variant": score_variant(settings),
        "fast_variant": fast_variant(settings),
        "pair_variant": pair_variant(settings),
        "gdelt_days": _gdelt_days(connection),
        "reference_files": _reference_files(connection),
        "settings": json.dumps(asdict(settings), sort_keys=True,
                               default=str),
        "outputs": outputs,
    }
    save_run(connection, row)
    return row["run_id"]


def finish_run(
        run: dict,
        settings: Settings,
        assessment_date: date | None = None,
        outputs: str = "",
        db_path: Path | str = DB_PATH,
    ) -> str:
    """
    Store the record of a finished run in the database and print its run_id.
    """
    connection = connect(db_path)
    try:
        run_id = record_run(connection, run, settings, assessment_date,
                            outputs)
    finally:
        connection.close()

    print(f"run recorded: {run_id}")
    return run_id


def main() -> None:
    """
    Print the recorded runs, oldest first: python -m src.store.runs
    """
    connection = connect(DB_PATH)
    try:
        runs = load_runs(connection)
    finally:
        connection.close()

    if runs.empty:
        print("no runs recorded yet")
        return

    columns = ["run_id", "assessment_date", "code_version", "score_variant",
               "outputs"]
    print(runs[columns].to_string(index=False))


if __name__ == "__main__":
    main()
