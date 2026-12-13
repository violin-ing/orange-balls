"""
Checks what the pair (relation) score is made of, across every pair of
countries, by CAMEO root code (decision log 34.1 and 34.5). Read-only: it
changes nothing in the database.

Needs the GDELT files saved on this computer (data/cache/gdelt), because the
stored pair table keeps only four totals per pair and day, not event codes.
Run from the repository root, on the computer that holds the cache:

    python -m src.pair_code_check                         # 90 days to the
                                                          # latest stored day
    python -m src.pair_code_check --to 2026-11-10
    python -m src.pair_code_check --pair USA IRN --pair USA MDA

=== What it answers ===
    1. What cooperation is made of. Across all pairs, the share of
       cooperative events (QuadClass 1 and 2) from each root code: 01 make
       public statement, 02 appeal, 03 intent to cooperate, 04 consult,
       05 diplomatic cooperation, 06 material cooperation, 07 aid, 08 yield,
       09 investigate (GDELT counts it as material cooperation).

    2. Whether root 01 (and 02) favour heavily reported pairs. The rank
       correlation, over pairs with enough contact, between a pair's number
       of events and the share of its cooperation that is root 01 (or 02).
       Clearly positive: busy pairs are padded with statements, so
       excluding the code changes their scores more than quiet pairs' (34.2
       would fix inversions). Near zero: excluding it shifts every pair by
       about the same amount, so the order, and any inversion, stays.

    3. Whether sparse pairs look more conflictual (34.5). The rank
       correlation between a pair's number of events and its conflictual
       share. Clearly negative: quiet pairs are mostly reported when there
       is friction, which no choice of codes can fix (the case for 35.5).

    4. What each exclusion would do. The pair scores recomputed without
       root 01, and without roots 01 and 02 (34.2: out of both the
       cooperative count and the total), against the current score: how many
       pairs have enough contact, the rank correlation with the current
       scores, the spread of scores, and the bands under the fixed cut-offs
       0.2 / 0.4 / 0.6 / 0.8 (35.1).

    5. Whether the score is blind to scale. The pairs with the most material
       conflict (fighting, coercion, sanctions) and where their scores sit
       among all pairs. Sustained material conflict with a high cooperative
       share is the US-Iran pattern, found in general.

    6. Named pairs (--pair): their events by root and QuadClass.

    It also checks that its event totals match the stored pair table, so
    the answers are about the same events the map uses.

=== Output ===
    Printed results, and data/processed/pair_codes_<from>_<to>.csv: events
    per pair, root code and QuadClass. Counts only, no article addresses;
    data/ is not committed to git.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.gdelt.download import read_events
from src.gdelt.schema import USED_COLUMNS
from src.score.pairs import stored_pair_cuts
from src.score.settings import Settings
from src.store.database import (
    DB_PATH,
    connect,
    load_band_cuts,
    load_pair_day,
    load_pull_log,
)
from src.transform.aggregate import _prepare

CACHE_DIR = Path("data/cache/gdelt")      # same as src/pull_day.py
OUT_DIR = Path("data/processed")

# GDELT counts root 09 (investigate) as material cooperation (QuadClass 2)
COOP_ROOTS = ["01", "02", "03", "04", "05", "06", "07", "08", "09"]
ROOT_NAMES = {
    "01": "make public statement", "02": "appeal",
    "03": "intent to cooperate", "04": "consult",
    "05": "diplomatic cooperation", "06": "material cooperation",
    "07": "provide aid", "08": "yield", "09": "investigate",
}

# The exclusions to try (34.2), by name
SCENARIOS: dict[str, frozenset[str]] = {
    "current": frozenset(),
    "without 01": frozenset({"01"}),
    "without 01, 02": frozenset({"01", "02"}),
}
FIXED_CUTS = np.array([0.2, 0.4, 0.6, 0.8])      # 35.1
TOP_MATERIAL = 15


# === Counting ===

def pair_code_counts(events: pd.DataFrame) -> pd.DataFrame:
    """
    Events between two different countries (the same rule as
    aggregate.to_pair_day), written one way round (a < b), counted by root
    code and QuadClass: a, b, root, quad, n.
    """
    work = _prepare(events).work
    between = (
        work["actor1"].notna() & work["actor2"].notna()
        & (work["actor1"] != work["actor2"]).fillna(False)
    )
    pairs = work[between]
    if pairs.empty:
        return pd.DataFrame(columns=["a", "b", "root", "quad", "n"])

    one, two = pairs["actor1"].astype(str), pairs["actor2"].astype(str)
    frame = pd.DataFrame({
        "a": np.where(one < two, one, two),
        "b": np.where(one < two, two, one),
        "root": pairs["EventCode"].astype("string").str.slice(0, 2),
        "quad": pd.to_numeric(pairs["QuadClass"], errors="coerce"),
    })
    frame = frame[frame["quad"].isin([1, 2, 3, 4])]
    return (frame.groupby(["a", "b", "root", "quad"]).size()
            .rename("n").reset_index())


# === Scores under an exclusion ===

def scenario_scores(
        counts: pd.DataFrame,
        exclude: frozenset[str],
        prior_strength: float,
    ) -> pd.DataFrame:
    """
    One row per pair: n, coop, conflict, material, value (the smoothed
    cooperative share, as in pairs.py) and enough (n >= prior_strength),
    with the excluded root codes left out of both counts.
    """
    kept = counts[~counts["root"].isin(exclude)]
    by = kept.assign(
        coop=np.where(kept["quad"].isin([1, 2]), kept["n"], 0),
        conflict=np.where(kept["quad"].isin([3, 4]), kept["n"], 0),
        material=np.where(kept["quad"] == 4, kept["n"], 0),
    ).groupby(["a", "b"])[["coop", "conflict", "material"]].sum()
    by["n"] = by["coop"] + by["conflict"]
    by = by[by["n"] > 0]

    a = prior_strength
    p0 = by["coop"].sum() / by["n"].sum()
    by["value"] = (by["coop"] + a * p0) / (by["n"] + a)
    by["enough"] = by["n"] >= a
    return by.reset_index()


def root_shares(counts: pd.DataFrame) -> pd.DataFrame:
    """
    Per pair: total events, and each cooperative root's share of the pair's
    cooperation (columns share_01 ... share_08).
    """
    coop = counts[counts["quad"].isin([1, 2])]
    table = coop.pivot_table(index=["a", "b"], columns="root", values="n",
                             aggfunc="sum", fill_value=0)
    table = table.reindex(columns=COOP_ROOTS, fill_value=0)
    total = table.sum(axis=1)
    shares = table.div(total.where(total > 0), axis=0)
    shares.columns = [f"share_{r}" for r in shares.columns]
    n = counts[counts["quad"].isin([1, 2, 3, 4])].groupby(["a", "b"])["n"]
    return shares.join(n.sum().rename("events")).reset_index()


def band_counts(values: pd.Series, cuts: np.ndarray) -> list[int]:
    """
    How many values fall in bands 1 to 5 under the given cut points.
    """
    bands = np.searchsorted(cuts, values.to_numpy(), side="right") + 1
    return [int((bands == b).sum()) for b in range(1, 6)]


# === Reading the days ===

def window_days(start: date | None, end: date | None,
                settings: Settings) -> list[date]:
    connection = connect(DB_PATH)
    try:
        log = load_pull_log(connection)
    finally:
        connection.close()
    complete = sorted(pd.to_datetime(
        log.loc[log["complete"] == 1, "date"]).dt.date)
    if not complete:
        raise SystemExit("no complete days stored")
    end = end or complete[-1]
    start = start or end - timedelta(days=settings.baseline_days - 1)
    days = [d for d in complete if start <= d <= end]
    if not days:
        raise SystemExit(f"no complete stored days from {start} to {end}")
    return days


def count_days(days: list[date]) -> tuple[pd.DataFrame, list[date]]:
    """
    Counts by pair, root and QuadClass over the days, and the days read
    (days missing from the cache are skipped).
    """
    pieces, read = [], []
    for i, day in enumerate(days, start=1):
        files = sorted(CACHE_DIR.glob(f"{day:%Y%m%d}*.export.CSV.zip"))
        if not files:
            continue
        read.append(day)
        events = pd.concat([read_events(f, USED_COLUMNS) for f in files],
                           ignore_index=True)
        pieces.append(pair_code_counts(events))
        if i % 10 == 0 or i == len(days):
            print(f"   checked {i} of {len(days)} days, "
                  f"{len(read)} found in the cache")
    if len(read) < len(days):
        print(f"   WARNING: {len(days) - len(read)} day(s) not in the cache "
              f"were skipped, so the results cover {len(read)} days")
    if not pieces:
        raise SystemExit(f"no cached GDELT files found in {CACHE_DIR}")
    counts = (pd.concat(pieces, ignore_index=True)
              .groupby(["a", "b", "root", "quad"])["n"].sum().reset_index())
    return counts, read


def stored_total(days: list[date]) -> int:
    connection = connect(DB_PATH)
    try:
        table = load_pair_day(connection, days[0], days[-1])
    finally:
        connection.close()
    wanted = set(days)
    table = table[pd.to_datetime(table["date"]).dt.date.isin(wanted)]
    return int(table["n_coop"].sum() + table["n_conflict"].sum())


# === Report ===

def spearman(x: pd.Series, y: pd.Series) -> float:
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def report(counts: pd.DataFrame, settings: Settings,
           cuts: np.ndarray | None, named: list[tuple[str, str]]) -> None:
    a = settings.prior_strength
    current = scenario_scores(counts, SCENARIOS["current"], a)
    judged = current[current["enough"]]

    # 1. What cooperation is made of
    coop = counts[counts["quad"].isin([1, 2])]
    by_root = coop.groupby("root")["n"].sum()
    print("\n1. Cooperative events by root code, all pairs")
    for root in COOP_ROOTS:
        share = by_root.get(root, 0) / by_root.sum()
        print(f"   {root} {ROOT_NAMES[root]:<24} {share:6.1%}")

    # 2. Do statements favour busy pairs?
    shares = root_shares(counts).merge(judged[["a", "b"]], on=["a", "b"])
    print(f"\n2. Busy pairs and statement codes ({len(shares)} pairs with "
          f"enough contact; rank correlation with number of events)")
    for root in ("01", "02", "04"):
        rho = spearman(shares["events"], shares[f"share_{root}"])
        print(f"   share of cooperation from {root} "
              f"({ROOT_NAMES[root]}): {rho:+.2f}")

    # 3. Do sparse pairs look more conflictual?
    conflict_share = judged["conflict"] / judged["n"]
    rho = spearman(judged["n"], conflict_share)
    quiet = judged["n"] <= judged["n"].median()
    print("\n3. Quiet pairs and conflict")
    print(f"   rank correlation, number of events with conflictual share: "
          f"{rho:+.2f}")
    print(f"   median conflictual share: quieter half "
          f"{conflict_share[quiet].median():.0%}, busier half "
          f"{conflict_share[~quiet].median():.0%}")

    # 4. What each exclusion would do
    print("\n4. Scores under each exclusion (bands under fixed cut-offs "
          "0.2/0.4/0.6/0.8, 35.1)")
    print(f"   {'':<16}{'pairs':>7}{'rank corr':>11}{'median':>8}"
          f"{'10%':>7}{'90%':>7}   bands 1-5")
    base = judged.set_index(["a", "b"])["value"]
    for name, exclude in SCENARIOS.items():
        s = scenario_scores(counts, exclude, a)
        s = s[s["enough"]]
        both = s.set_index(["a", "b"])["value"].to_frame("new").join(
            base.rename("old"), how="inner")
        rho = spearman(both["old"], both["new"])
        q = s["value"].quantile([0.1, 0.5, 0.9])
        print(f"   {name:<16}{len(s):>7}{rho:>11.2f}{q[0.5]:>8.2f}"
              f"{q[0.1]:>7.2f}{q[0.9]:>7.2f}   "
              f"{band_counts(s['value'], FIXED_CUTS)}")
    if cuts is not None:
        print(f"   current bands under the stored percentile cuts "
              f"{np.round(cuts, 3).tolist()}: "
              f"{band_counts(judged['value'], cuts)}")

    # 5. Is the score blind to scale?
    ranked = judged.assign(pct=judged["value"].rank(pct=True))
    others = {name: scenario_scores(counts, ex, a).set_index(["a", "b"])
              ["value"] for name, ex in SCENARIOS.items() if ex}
    top = ranked.nlargest(TOP_MATERIAL, "material")
    print(f"\n5. The {TOP_MATERIAL} pairs with the most material conflict: "
          f"score, and its percentile among all pairs (100 = most "
          f"cooperative)")
    print(f"   {'pair':<10}{'events':>9}{'material':>10}{'score':>7}"
          f"{'pct':>6}" + "".join(f"{n:>16}" for n in others))
    for r in top.itertuples():
        extra = "".join(f"{others[n].get((r.a, r.b), np.nan):>16.2f}"
                        for n in others)
        print(f"   {r.a}-{r.b:<6}{r.n:>9}{r.material:>10}{r.value:>7.2f}"
              f"{100 * r.pct:>6.0f}" + extra)
    high = (top["pct"] > 0.5).sum()
    print(f"   {high} of these {TOP_MATERIAL} score above the median pair")

    # 6. Named pairs
    for x, y in named:
        a_, b_ = sorted((x, y))
        rows = counts[(counts["a"] == a_) & (counts["b"] == b_)]
        print(f"\n6. {a_}-{b_}: {int(rows['n'].sum())} events by root "
              f"and QuadClass")
        if rows.empty:
            print("   none")
            continue
        table = rows.pivot_table(index="root", columns="quad", values="n",
                                 aggfunc="sum", fill_value=0)
        print("   " + table.to_string().replace("\n", "\n   "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument("--pair", nargs=2, action="append", default=[],
                        metavar=("A", "B"), help="ISO3 codes, e.g. USA IRN")
    args = parser.parse_args()

    settings = Settings()
    days = window_days(args.start, args.end, settings)
    print(f"\n=== Pair code check: {days[0]} to {days[-1]} "
          f"({len(days)} days) ===")

    counts, read = count_days(days)

    found, stored = int(counts["n"].sum()), stored_total(read)
    same = "yes" if found == stored else f"NO (difference {found - stored})"
    print(f"   events between countries: {found:,}; matches the stored "
          f"pair table: {same}")

    connection = connect(DB_PATH)
    try:
        cuts = stored_pair_cuts(load_band_cuts(connection), settings)
    finally:
        connection.close()

    report(counts, settings, cuts, [tuple(p) for p in args.pair])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"pair_codes_{days[0]}_{days[-1]}.csv"
    counts.to_csv(out, index=False)
    print(f"\nDone: counts by pair, root and QuadClass in {out} "
          f"(counts only)")


if __name__ == "__main__":
    main()
