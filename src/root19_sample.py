"""
The root-19 hand-check: draws a sample of GDELT events to read by hand,
and works out the precision from the coded sheet (decision log 15.1 to
15.5).

Run from the repository root, on the computer that holds the GDELT cache
(data/cache/gdelt), since the sample needs each event's article address:

    python -m src.root19_sample --seed 2026            # 1. draw the sample
    python -m src.root19_sample --score SHEET          # 2. precision
    python -m src.root19_sample --recode SHEET         # 3. 25 to re-code
    python -m src.root19_sample --score SHEET --compare RECODED
                                                       # 4. agreement

=== 1. Drawing the sample ===
    From every complete stored day (or --from / --to), read from the cache.
    The population is what the unrest criterion counts: domestic events
    (same rule as src/transform/aggregate.py), not aimed at the media.

    Strata (15.1), 250 events:
        190, 193                      50 each  root 19, lead paragraph
        191, 192, 194, 195, 196       20 each  root 19, lead paragraph
        protest                       25       root 14, lead paragraph (the
                                               control, to compare against)
        excluded                      25       root 19 events the
                                               lead-paragraph filter dropped

    Within each stratum, equal numbers from three country tiers (high,
    middle, low median daily events; 15.2), at most 2 events from one
    country-day, and a reserve list in a fixed order, to replace any event
    whose article cannot be reached (drawn after every stratum's events to
    code, so reserves never crowd them out). Where a stratum has fewer
    events than its quota, all are taken and the shortfall is reported.

    The seed is in the file name and the notes file, so the same sample can
    be drawn again.

=== 2. Coding (by hand, in a spreadsheet) ===
    Fill the "outcome" column with one of OUTCOMES (15.3) and a one-line
    "note". Where an article is unavailable, code the next reserve of the
    same stratum and tier. The bright line for crime_not_unrest: does a
    collective or state actor appear on either side? If not, it is crime.

=== 3. Results ===
    --score: per stratum, the precision (correct / (coded - unavailable))
    with a 95% Wilson interval, the count of each outcome, and the
    unavailable rate; and the precision of root 19 by country tier (a
    difference between tiers is a bias, 15.2). Written without article
    addresses to data/coding/root19_results_<seed>.csv.

    --recode makes a blank sheet of 25 coded events in a random order, to
    code again at least a week later without looking at the first answers
    (15.4); --compare then gives the agreement rate and Cohen's kappa.

=== Ethics (15.5, 18.3) ===
    The sheets hold article addresses and names from GDELT, so they stay on
    this computer in data/coding/ (not committed to git, not copied to
    OneDrive). Only the results file, which holds counts, leaves it.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.gdelt.download import read_events
from src.gdelt.schema import USED_COLUMNS
from src.store.database import (
    DB_PATH,
    connect,
    load_country_day,
    load_pull_log,
)
from src.transform.aggregate import RELATION_DOMESTIC, _prepare

CACHE_DIR = Path("data/cache/gdelt")      # same as src/pull_day.py
CODING_DIR = Path("data/coding")

# The columns read from each cached file: the ones the criteria use, plus
# the place, actor names and article address shown on the coding sheet
SAMPLE_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys(USED_COLUMNS + (
    "ActionGeo_FullName", "Actor1Name", "Actor2Name", "SOURCEURL",
)))

QUOTAS: dict[str, int] = {
    "190": 50, "193": 50,
    "191": 20, "192": 20, "194": 20, "195": 20, "196": 20,
    "protest": 25, "excluded": 25,
}
TIERS: tuple[str, ...] = ("high", "middle", "low")
MAX_PER_COUNTRY_DAY = 2
RESERVE_SHARE = 0.5

OUTCOMES: tuple[str, ...] = (
    "correct", "not_force", "wrong_place", "not_domestic",
    "crime_not_unrest", "not_current", "unavailable",
)

SHEET_COLUMNS: list[str] = [
    "sample_id", "role", "order", "stratum", "tier", "date", "iso3",
    "event_code", "location", "actor1", "actor2", "url", "outcome", "note",
]


# === Country tiers ===

def country_tiers(country_day: pd.DataFrame) -> pd.Series:
    """
    Each country's tier (high, middle, low) by its median daily events over
    the period, counting days without events as 0. Thirds of countries.
    """
    daily = country_day.pivot_table(index="iso3", columns="date",
                                    values="n_events", aggfunc="sum",
                                    fill_value=0)
    median = daily.median(axis=1)
    order = median.rank(method="first")
    return pd.qcut(order, 3, labels=["low", "middle", "high"]).astype(str)


# === Candidates from one day's events ===

def candidates(events: pd.DataFrame) -> pd.DataFrame:
    """
    The events that can be sampled, with their stratum: domestic, not aimed
    at the media, with a country; root 19 by lead-paragraph status, and
    root 14 lead-paragraph events as the control.
    """
    work = _prepare(events).work

    # _prepare keeps only the columns it needs, but keeps each row's
    # position, so the sheet's extra columns are joined back by it
    extra = events.loc[work.index, ["ActionGeo_FullName", "Actor1Name",
                                    "Actor2Name", "SOURCEURL"]]
    domestic = (
        work["iso3"].notna()
        & (work["relation"] == RELATION_DOMESTIC)
        & ~work["media_target"]
    )
    code = work["EventCode"].astype("string").fillna("")
    root19 = domestic & code.str.startswith("19")
    protest = domestic & code.str.startswith("14") & work["is_root"]

    stratum = pd.Series(pd.NA, index=work.index, dtype="string")
    stratum[root19 & work["is_root"]] = code.str.slice(0, 3)
    stratum[root19 & ~work["is_root"]] = "excluded"
    stratum[protest] = "protest"

    keep = stratum.notna() & stratum.isin(list(QUOTAS))
    picked = work[keep]

    return pd.DataFrame({
        "stratum": stratum[keep],
        "date": picked["date"].dt.date.astype(str),
        "iso3": picked["iso3"],
        "event_code": code[keep],
        "location": extra.loc[keep, "ActionGeo_FullName"],
        "actor1": extra.loc[keep, "Actor1Name"],
        "actor2": extra.loc[keep, "Actor2Name"],
        "url": extra.loc[keep, "SOURCEURL"],
        "event_id": picked["GlobalEventID"],
    }).reset_index(drop=True)


# === Drawing ===

def _split(quota: int) -> dict[str, int]:
    """
    A quota split as evenly as possible over the tiers, high first.
    """
    base, extra = divmod(quota, len(TIERS))
    return {t: base + (1 if i < extra else 0) for i, t in enumerate(TIERS)}


def draw(
        pool: pd.DataFrame,
        tiers: pd.Series,
        rng: np.random.Generator,
        quotas: dict[str, int] = QUOTAS,
    ) -> tuple[pd.DataFrame, list[str]]:
    """
    The sample sheet (SHEET_COLUMNS, main rows then reserves) and a list of
    shortfalls.
    """
    pool = pool.assign(tier=pool["iso3"].map(tiers).fillna("low"))
    pool = pool.sample(frac=1.0, random_state=rng.integers(2**32 - 1)) \
        .reset_index(drop=True)

    per_country_day: dict[tuple[str, str], int] = {}
    used: set[int] = set()
    rows: list[dict] = []
    shortfalls: list[str] = []

    # Every (stratum, tier) cell, scarcest first, so the cap of 2 events
    # per country-day does not use up a rare stratum's events
    cells = [(s, t, n) for s, q in quotas.items()
             for t, n in _split(q).items()]
    available = pool.groupby(["stratum", "tier"]).size()
    cells.sort(key=lambda c: available.get((c[0], c[1]), 0))

    def take(stratum: str, tier: str, wanted: int, role: str) -> int:
        group = pool[(pool["stratum"] == stratum) & (pool["tier"] == tier)]
        taken = 0
        for r in group.itertuples():
            if taken >= wanted:
                break
            key = (r.iso3, r.date)
            if r.Index in used or \
                    per_country_day.get(key, 0) >= MAX_PER_COUNTRY_DAY:
                continue
            used.add(r.Index)
            per_country_day[key] = per_country_day.get(key, 0) + 1
            taken += 1
            rows.append({
                "role": role, "order": taken, "stratum": stratum,
                "tier": tier, "date": r.date, "iso3": r.iso3,
                "event_code": r.event_code, "location": r.location,
                "actor1": r.actor1, "actor2": r.actor2, "url": r.url,
                "outcome": "", "note": "",
            })
        return taken

    # Pass 1: the events to code. Pass 2: reserves, from what is left
    for stratum, tier, wanted in cells:
        taken = take(stratum, tier, wanted, "main")
        if taken < wanted:
            shortfalls.append(
                f"{stratum} {tier}: {taken} of {wanted} available")
    for stratum, tier, wanted in cells:
        take(stratum, tier, max(1, int(np.ceil(wanted * RESERVE_SHARE))),
             "reserve")

    sheet = pd.DataFrame(rows)
    if sheet.empty:
        return pd.DataFrame(columns=SHEET_COLUMNS), shortfalls

    # Main rows first, then reserves; within each, by stratum and tier
    sheet["_reserve"] = sheet["role"] == "reserve"
    sheet = sheet.sort_values(["_reserve", "stratum", "tier", "order"],
                              ignore_index=True)
    sheet.insert(0, "sample_id", [f"R{i + 1:04d}" for i in range(len(sheet))])

    return sheet[SHEET_COLUMNS], shortfalls


# === Results ===

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    The 95% Wilson interval for k successes out of n (better than the plain
    interval for small samples and shares near 0 or 1).
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = (z / (1 + z * z / n)) * np.sqrt(p * (1 - p) / n
                                           + z * z / (4 * n * n))
    return (float(centre - half), float(centre + half))


def check_outcomes(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    The coded rows; refuses an outcome that is not one of OUTCOMES.
    """
    outcome = sheet["outcome"].fillna("").astype(str).str.strip()
    unknown = sorted(set(outcome) - set(OUTCOMES) - {""})
    if unknown:
        raise SystemExit(f"unknown outcomes {unknown}; use one of {OUTCOMES}")
    return sheet[outcome != ""].assign(outcome=outcome[outcome != ""])


def precision_table(coded: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    For each group: coded, unavailable, correct, precision, its 95%
    interval, and the count of each outcome.
    """
    rows = []
    for key, group in coded.groupby(by):
        counts = group["outcome"].value_counts()
        unavailable = int(counts.get("unavailable", 0))
        usable = len(group) - unavailable
        correct = int(counts.get("correct", 0))
        low, high = wilson(correct, usable)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({
            **dict(zip(by, key, strict=True)),
            "coded": len(group), "unavailable": unavailable,
            "correct": correct,
            "precision": correct / usable if usable else float("nan"),
            "low_95": low, "high_95": high,
            **{o: int(counts.get(o, 0)) for o in OUTCOMES},
        })
    return pd.DataFrame(rows)


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> dict[str, float]:
    """
    Agreement between two codings of the same events (matched by
    sample_id): the share coded the same, and Cohen's kappa, which allows
    for agreement expected by chance.
    """
    both = check_outcomes(first)[["sample_id", "outcome"]].merge(
        check_outcomes(second)[["sample_id", "outcome"]], on="sample_id",
        suffixes=("_1", "_2"),
    )
    n = len(both)
    if n == 0:
        raise SystemExit("no event is coded in both sheets")

    observed = float((both["outcome_1"] == both["outcome_2"]).mean())
    p1 = both["outcome_1"].value_counts(normalize=True)
    p2 = both["outcome_2"].value_counts(normalize=True)
    expected = float(sum(p1.get(o, 0) * p2.get(o, 0) for o in OUTCOMES))
    kappa = ((observed - expected) / (1 - expected)
             if expected < 1 else float("nan"))

    return {"events": n, "agreement": observed, "kappa": kappa}


# === Commands ===

def _draw(args: argparse.Namespace) -> None:
    connection = connect(DB_PATH)
    try:
        log = load_pull_log(connection)
        days = sorted(
            pd.to_datetime(log.loc[log["complete"] == 1, "date"]).dt.date
        )
        if args.start:
            days = [d for d in days if d >= args.start]
        if args.end:
            days = [d for d in days if d <= args.end]
        if not days:
            raise SystemExit("no complete stored days in that range")
        tiers = country_tiers(load_country_day(connection, days[0],
                                               days[-1]))
    finally:
        connection.close()

    print(f"\n=== Root-19 sample: {days[0]} to {days[-1]} "
          f"({len(days)} days), seed {args.seed} ===")

    pieces, missing = [], 0
    for i, day in enumerate(days, start=1):
        files = sorted(CACHE_DIR.glob(f"{day:%Y%m%d}*.export.CSV.zip"))
        if not files:
            missing += 1
            continue
        events = pd.concat([read_events(f, SAMPLE_COLUMNS) for f in files],
                           ignore_index=True)
        pieces.append(candidates(events))
        if i % 10 == 0 or i == len(days):
            print(f"   read {i} of {len(days)} days")

    if missing:
        print(f"   {missing} days not in the cache, skipped")
    if not pieces:
        raise SystemExit(f"no cached GDELT files found in {CACHE_DIR}")

    pool = pd.concat(pieces, ignore_index=True)
    sheet, shortfalls = draw(pool, tiers, np.random.default_rng(args.seed))

    CODING_DIR.mkdir(parents=True, exist_ok=True)
    path = CODING_DIR / f"root19_sample_{args.seed}.csv"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists; use --force to replace it")
    sheet.to_csv(path, index=False)

    notes = {
        "seed": args.seed, "days": [str(days[0]), str(days[-1]), len(days)],
        "quotas": QUOTAS, "max_per_country_day": MAX_PER_COUNTRY_DAY,
        "tier_countries": tiers.value_counts().to_dict(),
        "available": pool.groupby("stratum").size().to_dict(),
        "shortfalls": shortfalls,
    }
    (CODING_DIR / f"root19_sample_{args.seed}_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8")

    main = sheet[sheet["role"] == "main"]
    print(f"\n   events available: {len(pool):,}")
    print("   drawn per stratum: " + ", ".join(
        f"{s} {n}" for s, n in main.groupby("stratum").size().items()))
    print(f"   {len(main)} to code, {len(sheet) - len(main)} reserves")
    for s in shortfalls:
        print(f"   shortfall: {s}")
    print(f"\nDone: coding sheet {path}")
    print("   Fill 'outcome' with one of: " + ", ".join(OUTCOMES))
    print("   It holds article addresses: keep it on this computer.")


def _score(args: argparse.Namespace) -> None:
    sheet = pd.read_csv(args.score, keep_default_na=False, dtype=str)
    coded = check_outcomes(sheet)

    print(f"\n=== Root-19 results: {len(coded)} of "
          f"{int((sheet['role'] == 'main').sum())} events coded ===")

    table = precision_table(coded, ["stratum"])
    for r in table.itertuples():
        print(f"   {r.stratum:<9} precision {r.precision:5.0%} "
              f"({r.low_95:.0%} to {r.high_95:.0%}), {r.coded} coded, "
              f"{r.unavailable} unavailable")

    root19 = coded[coded["stratum"].str.match(r"^19\d$")]
    tiers = precision_table(root19, ["tier"])
    print("\n   root 19 by country tier (a difference is a bias):")
    for r in tiers.itertuples():
        print(f"   {r.tier:<9} precision {r.precision:5.0%} "
              f"({r.low_95:.0%} to {r.high_95:.0%}), {r.coded} coded")

    rate = (coded["outcome"] == "unavailable").mean()
    print(f"\n   unavailable articles: {rate:.0%}")

    stem = Path(args.score).stem.replace("root19_sample", "root19_results")
    out = Path(args.score).with_name(f"{stem}.csv")
    pd.concat([table.assign(group="stratum"),
               tiers.assign(group="root 19 tier")]).to_csv(out, index=False)
    print(f"\nDone: results (counts only, no addresses) in {out}")

    if args.compare:
        found = agreement(sheet, pd.read_csv(args.compare,
                                             keep_default_na=False,
                                             dtype=str))
        print(f"\n   re-coded {found['events']} events: agreement "
              f"{found['agreement']:.0%}, Cohen's kappa {found['kappa']:.2f}")


def _recode(args: argparse.Namespace) -> None:
    sheet = pd.read_csv(args.recode, keep_default_na=False, dtype=str)
    coded = check_outcomes(sheet)
    coded = coded[coded["outcome"] != "unavailable"]
    if len(coded) < args.count:
        raise SystemExit(f"only {len(coded)} usable coded events")

    pick = coded.sample(n=args.count, random_state=args.seed)
    blank = pick.assign(outcome="", note="")
    out = Path(args.recode).with_name(
        Path(args.recode).stem + "_recode.csv")
    blank.to_csv(out, index=False)
    print(f"Done: {len(blank)} events to code again in {out}")
    print("   Code them without looking at the first sheet, ideally a week "
          "or more later, then run --score FIRST --compare SECOND.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Root-19 hand-check sample")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument("--force", action="store_true",
                        help="replace an existing sample sheet")
    parser.add_argument("--score", help="a coded sheet: work out precision")
    parser.add_argument("--compare", help="a re-coded sheet: agreement")
    parser.add_argument("--recode", help="a coded sheet: make a re-code sheet")
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()

    if args.score:
        _score(args)
    elif args.recode:
        _recode(args)
    else:
        _draw(args)


if __name__ == "__main__":
    main()
