"""
Evaluation checks for one assessment date, for the evaluation chapter.

Run from the repository root:

    python -m src.run_evaluation                    # the latest complete day
    python -m src.run_evaluation --date 2026-10-21

What it does (src/score/evaluate.py explains each check):
    1. Scores every country with the default settings (eleven criteria).
    2. Criteria correlations: which criteria move together (possible double
       counting) and how each one moves with the final score.
    3. Leaving criteria out: scores the same date with the ten criteria used
       before 25 November, without the international group, and with the
       six structural criteria only, and compares each with the full score.
       Each variant gets its own band cut points, worked out from the same
       reference period in the same way as compute_bounds (5/20/50/80
       percentiles), but they are not saved.
    4. Income: the score against GDP per capita, for the full score and the
       structural-only score, and the countries that diverge most.
    5. Band 1: which countries are in it and their main reasons, to check
       it holds the countries one would expect (decision log 14.6).

Results are saved as CSV files in data/processed/evaluation_<date>/.

Needs the bounds and cut points first (python -m src.compute_bounds). Step 3
re-scores every reference day for two variants, so it takes a few minutes.
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from src.reference.variables import with_role
from src.score.bands import reference_cut_rows
from src.score.drivers import select_drivers
from src.score.evaluate import (
    STRONG,
    compare_variant,
    criterion_correlations,
    criterion_vs_score,
    gdp_comparison,
    strong_pairs,
)
from src.score.fast import FAST_CRITERIA, load_fast_inputs
from src.score.names import name
from src.score.run import (
    ScoreInputs,
    chosen_criteria,
    reference_scores,
    score_countries,
)
from src.score.settings import Settings
from src.store.database import (
    DB_PATH,
    connect,
    load_band_cuts,
    load_bounds,
    load_pull_log,
    load_reference,
)
from src.store.runs import finish_run, start_run

OUTPUT_DIR = Path("data/processed")
SHOW = 5


def indent(text: str) -> str:
    return textwrap.indent(text, "   ")


def variants(settings: Settings) -> dict[str, tuple[str, ...]]:
    """
    The criterion sets to compare with the full set.
    """
    full = chosen_criteria(settings)
    structural = with_role("criterion")
    return {
        "ten criteria (before 25 November)":
            tuple(c for c in full if c != "relations"),
        "without the international group (eight)":
            tuple(structural + ["unrest", "media_pressure"]),
        "structural only (six)": tuple(structural),
    }


def gdp_for(reference: pd.DataFrame, year: int) -> tuple[pd.Series, int]:
    """
    GDP per capita per country for the reference year, or the latest earlier
    year where that year is missing. Returns the values and how many
    countries needed an earlier year.
    """
    rows = reference[(reference["variable"] == "gdp_pc")
                     & (reference["year"] <= year)].dropna(subset=["value"])
    latest = rows.sort_values("year").groupby("iso3").tail(1)
    earlier = int((latest["year"] < year).sum())
    return latest.set_index("iso3")["value"], earlier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluation checks for one assessment date"
    )
    parser.add_argument("--date", type=date.fromisoformat)
    args = parser.parse_args()
    run = start_run("run_evaluation")

    settings = Settings().validate()
    connection = connect(DB_PATH)

    try:
        log = load_pull_log(connection)
        complete = sorted(
            pd.to_datetime(log.loc[log["complete"] == 1, "date"]).dt.date
        )
        if not complete:
            raise SystemExit("no complete GDELT days: run src.pull_day")

        day = args.date or complete[-1]

        # Everything scoring needs for the whole period, loaded once (as in
        # compute_bounds), so the variants can be re-scored on every day
        inputs = ScoreInputs(
            fast=load_fast_inputs(connection, complete[-1], settings,
                                  first_date=complete[0]),
            reference=load_reference(connection),
            bounds=load_bounds(connection),
            band_cuts=load_band_cuts(connection),
        )
    finally:
        connection.close()

    out = OUTPUT_DIR / f"evaluation_{day}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Evaluation checks for {day} ===")


    # === 1. Score with the full set ===

    result = score_countries(inputs, day, settings)
    scores = result.scores.dropna(subset=["score"])
    norm = result.norm.loc[scores.index]
    print(f"   {len(scores)} countries scored on "
          f"{len(norm.columns)} criteria")


    # === 2. Criteria correlations ===

    corr = criterion_correlations(norm)
    corr.round(3).to_csv(out / "criteria_correlations.csv",
                         index_label="criterion")
    strong = strong_pairs(corr)

    print(f"\n1. Criteria that move together (|rho| >= {STRONG})")
    if strong.empty:
        print("   none")
    for r in strong.itertuples():
        print(f"   {name(r.criterion_a):<28} {name(r.criterion_b):<28} "
              f"{r.rho:+.2f}")

    with_score = criterion_vs_score(norm, scores["score"])
    with_score.round(3).to_csv(out / "criteria_vs_score.csv",
                               header=["rho"], index_label="criterion")

    print("\n   each criterion against the final score:")
    for criterion, rho in with_score.sort_values().items():
        print(f"   {name(criterion):<28} {rho:+.2f}")


    # === 3. Leaving criteria out ===

    print("\n2. Leaving criteria out (each with its own cut points)")
    summaries = []
    variant_scores: dict[str, pd.DataFrame] = {}

    for label, criteria in variants(settings).items():
        chosen = replace(settings, criteria=criteria)
        uses_gdelt = any(c in FAST_CRITERIA for c in criteria)
        days = complete if uses_gdelt else [day]

        reference, _ = reference_scores(inputs, days, chosen)
        cut_rows = reference_cut_rows(reference, chosen)
        scored = score_countries(replace(inputs, band_cuts=cut_rows), day,
                                 chosen).scores.dropna(subset=["score"])
        variant_scores[label] = scored

        summary, per_country = compare_variant(scores, scored)
        summaries.append({"variant": label, **summary})
        slug = label.split(" (")[0].replace(" ", "_")
        per_country.to_csv(out / f"leave_out_{slug}.csv",
                           index_label="iso3")

        print(f"\n   {label}: {summary['countries']} countries")
        print(f"     rank correlation with the full score "
              f"{summary['rank_correlation']:.2f}")
        print(f"     same band {summary['same_band_share']:.0%}, "
              f"{summary['moved_two_bands']} moved two bands or more, "
              f"average rank shift {summary['mean_rank_shift']:.1f} places")

        movers = per_country.head(SHOW)
        print("     moved most: " + ", ".join(
            f"{iso} ({int(r.rank_shift):+d}, band {int(r.band_base)}->"
            f"{int(r.band_variant)})" for iso, r in movers.iterrows()))

    pd.DataFrame(summaries).to_csv(out / "leave_out_summary.csv",
                                   index=False)


    # === 4. Income ===

    gdp, earlier = gdp_for(inputs.reference, result.reference_year)
    print(f"\n3. Against GDP per capita ({result.reference_year}"
          + (f"; {earlier} countries use an earlier year" if earlier else "")
          + ")")

    if gdp.empty:
        print("   no GDP data loaded: run src.load_reference with the "
              "World Bank file")
    else:
        full, table = gdp_comparison(scores["score"], gdp)
        slow, _ = gdp_comparison(
            variant_scores["structural only (six)"]["score"], gdp)
        table.round(4).to_csv(out / "gdp_comparison.csv", index_label="iso3")

        print(f"   rank correlation with GDP: full score {full['rho']:.2f}, "
              f"structural only {slow['rho']:.2f} "
              f"({full['countries']} countries)")
        print("   (a smaller value for the full score means the news layer "
              "adds information that income does not carry)")

        def listing(rows: pd.DataFrame) -> str:
            return ", ".join(f"{iso} ({r.residual:+.2f})"
                             for iso, r in rows.iterrows())

        print(f"\n   score lower than income suggests: "
              f"{listing(table.head(SHOW * 2))}")
        print(f"   score higher than income suggests: "
              f"{listing(table.tail(SHOW * 2).iloc[::-1])}")


    # === 5. Band 1 ===

    drivers = select_drivers(norm, settings)
    named = drivers.groupby("iso3")["criterion"].apply(list).to_dict()
    band_1 = scores[scores["band"] == 1].sort_values("score")

    print(f"\n4. Band 1 ({len(band_1)} countries), lowest score first")
    for iso, r in band_1.iterrows():
        reasons = ", ".join(name(c) for c in named.get(iso, [])) or "none"
        print(f"   {iso}  {r['score']:.3f}  main reasons: {reasons}")

    finish_run(run, settings, day, str(out))
    print(f"\nDone: results saved in {out}/")


if __name__ == "__main__":
    main()
