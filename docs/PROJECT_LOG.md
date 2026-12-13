# Project log

A few dated lines per working session: what was done, what was decided,
what is next. Method decisions are recorded in full in the decision log
(kept in the Claude Project); this log points to its sections.

Entries before 12 December 2026 were reconstructed from the commit history
and the decision log.

## 2026-09-10 to 2026-10-15: setup and ingestion
- Repo, pyproject, directory tree; GDELT file list, download and parsing.
- Country crosswalk (FIPS to ISO3) and country-day aggregation.
- Full-day pull script; ruff passing.

## 2026-11-01 to 2026-11-06: reference layer and scoring
- V-Dem v16, WGI 2026, World Bank GDP loaded with checksums
  (`docs/VERSIONS.md`); `data/` kept out of git.
- Scoring layer: settings, GDELT criteria (smoothing, standard errors),
  normalisation, aggregation. Decision log sections 9 to 12.

## 2026-11-08 to 2026-11-11: bands and first real run
- Weights sensitivity analysis; internal and public bands.
- First run on 181 days (14 May to 10 November 2026). Decision log 13.
- Band cut points from reference-period percentiles, 5/20/50/80
  (decision log 14).

## 2026-11-14 to 2026-11-19: mockup and demo
- Front-end mockup with a zoomable world map; backend demo output tidied.
- Supervisor meeting, 12 November (decision log 16).

## 2026-11-25: manifest, drivers, Bilateral View
- GDELT file manifest (ethics commitment, decision log 18.1 and 27.1).
- Criterion texts and per-country drivers; three public bands (27).
- 11th criterion (international relations), country-pair table, relation
  bands, web export, International and Bilateral Views (28).

## 2026-12-11: before the holidays
- All days rebuilt with the --force option (pair table and manifest), bounds
  and cut points recomputed, dates exported.
- Working data copied to University OneDrive for work away from the main PC;
  the GDELT cache stays on the main PC.

## 2026-12-12: evaluation checks
- New `python -m src.run_evaluation`: criteria correlations, leaving
  criteria out (10, 8 and 6 criteria against all 11), score against GDP
  per capita with divergent countries, and the band 1 list.
- Next: rerun the weights sensitivity on 11 criteria; run the evaluation
  checks on real data; update the code documentation.
