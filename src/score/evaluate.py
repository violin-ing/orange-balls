"""
Checks on the scores for the evaluation chapter: how the criteria relate to
each other and to the composite, what changes when criteria are left out,
and how the scores relate to income.

All correlations are Spearman rank correlations: they ask whether two
measures put countries in the same order, without assuming a straight-line
relationship.

=== 1. Criteria correlations (criterion_correlations, strong_pairs) ===
    The correlation between every two criteria across countries on one
    date. A very strong correlation suggests two criteria measure much the
    same thing (double counting, decision log 4.4 and 11.9); a criterion
    that correlates with nothing may measure something unrelated. 0.7 and
    above is reported as strong, a common rule of thumb in composite
    indicator audits (OECD/JRC handbook).

=== 2. Each criterion against the composite (criterion_vs_score) ===
    How strongly each criterion moves with the final score. A criterion with
    a correlation near 0 contributes little to the ranking whatever its
    weight; a negative one pulls against the others.

=== 3. Leaving criteria out (compare_variant) ===
    Score the same date with fewer criteria (e.g. the six structural ones
    only) and compare with the full score: rank correlation, share of
    countries in the same band, and the countries whose rank moves most.
    The difference between "all eleven" and "structural only" is the
    contribution of the GDELT layer (decision log 11.18).

=== 4. Income (gdp_comparison) ===
    Correlation of the score with GDP per capita (log), reported
    descriptively, not as a pass/fail test (decision log 10.8). The
    divergent countries are those furthest from the straight line through
    score against log GDP: richer than their score suggests, or scoring
    better than their income suggests (11.18).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STRONG = 0.7


def criterion_correlations(norm: pd.DataFrame) -> pd.DataFrame:
    """
    Spearman correlations between criteria (criterion x criterion), over the
    countries in norm (normalised values, country x criterion).
    """
    return norm.corr(method="spearman")


def strong_pairs(corr: pd.DataFrame,
                 threshold: float = STRONG) -> pd.DataFrame:
    """
    Pairs of criteria whose correlation is at least threshold in size,
    strongest first: criterion_a, criterion_b, rho.
    """
    rows = []
    names = list(corr.columns)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho = corr.at[a, b]
            if pd.notna(rho) and abs(rho) >= threshold:
                rows.append((a, b, float(rho)))

    table = pd.DataFrame(rows, columns=["criterion_a", "criterion_b", "rho"])
    order = table["rho"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def criterion_vs_score(norm: pd.DataFrame, score: pd.Series) -> pd.Series:
    """
    Spearman correlation of each criterion with the composite score.
    """
    joined = norm.join(score.rename("__score__"), how="inner")
    return joined.corr(method="spearman")["__score__"].drop("__score__")


def compare_variant(
        base: pd.DataFrame,
        variant: pd.DataFrame,
    ) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Compare a variant's scores with the base ones, over the countries scored
    in both. base and variant: country-indexed, with score and band.

    Returns a summary (countries, rank_correlation, same_band_share,
    mean_rank_shift, moved_two_bands) and one row per country (base and
    variant score, band and rank, rank_shift = variant rank - base rank,
    where rank 1 = lowest score).
    """
    both = base[["score", "band"]].join(
        variant[["score", "band"]], how="inner", lsuffix="_base",
        rsuffix="_variant",
    ).dropna()

    both["rank_base"] = both["score_base"].rank(method="min").astype(int)
    both["rank_variant"] = both["score_variant"].rank(method="min") \
        .astype(int)
    both["rank_shift"] = both["rank_variant"] - both["rank_base"]
    band_gap = (both["band_variant"] - both["band_base"]).abs()

    summary = {
        "countries": len(both),
        "rank_correlation": float(
            both["score_base"].corr(both["score_variant"], method="spearman")
        ),
        "same_band_share": float((band_gap == 0).mean()),
        "mean_rank_shift": float(both["rank_shift"].abs().mean()),
        "moved_two_bands": int((band_gap >= 2).sum()),
    }

    order = both["rank_shift"].abs().sort_values(ascending=False).index
    return summary, both.loc[order]


def gdp_comparison(
        score: pd.Series,
        gdp: pd.Series,
    ) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Score against GDP per capita (log), over countries with both.

    Returns a summary (countries, rho) and one row per country: score,
    gdp_pc, expected (from the straight line through score against log
    GDP) and residual = score - expected. A positive residual means the
    country scores better than its income suggests.
    """
    both = pd.DataFrame({"score": score, "gdp_pc": gdp}).dropna()
    both = both[both["gdp_pc"] > 0]

    if len(both) < 3:
        raise ValueError("fewer than three countries have a score and GDP")

    log_gdp = np.log(both["gdp_pc"].to_numpy(dtype=float))
    slope, intercept = np.polyfit(log_gdp, both["score"].to_numpy(), 1)
    both["expected"] = intercept + slope * log_gdp
    both["residual"] = both["score"] - both["expected"]

    summary = {
        "countries": len(both),
        "rho": float(both["score"].corr(both["gdp_pc"], method="spearman")),
    }

    return summary, both.sort_values("residual")
