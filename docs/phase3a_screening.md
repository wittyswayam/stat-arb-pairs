# Phase 3A: statistical screening engine

Run on a machine with statsmodels (>= 0.14.1): `python scripts/run_phase3a.py` (optional `--windows train-02 ...` for a partial run).
Outputs go to `results/phase3a/` (CSVs, `phase3a_summary.md`, `run_manifest.json`). Exit codes: 2 no statsmodels, 3 frozen hash differs,
4 stop condition (universe/window/spin-off reconciliation, hash mismatch of processed data), 5 reconciliation mismatch after the run.

## Status of this delivery
(Updated in v4.) The original delivery was written without statsmodels. The empirical Phase 3A run has since been completed (see
`results/phase3a/run_manifest.json`, statsmodels 0.15.0). In the v4 validation review the nine real-statsmodels tests
(`tests/test_phase3a_statsmodels.py`) were executed and passed, and hand-coded ADF, KPSS, Engle-Granger and Johansen statistics were
compared with the real library (`tests/test_independent_validation.py`); see `docs/validation_report.md`. What the original delivery
had executed: the pure-Python
tests (BH, Bonferroni, pair handling, FDR accounting, windows, spin-off exclusion), mock tests of parsing and orchestration with stand-in
statistical functions (plumbing only, tests/fake_statsmodels.py), and the real-data reconciliation of universes, windows and spin-off counts
(derived from `data/processed`, independent of any statistical test).

## Design (approved)
Modules: `stats/integration.py` (ADF/KPSS), `stats/cointegration.py` (Engle-Granger, OLS spread, spread diagnostics), `stats/johansen.py`,
`stats/multiple_testing.py` (Bonferroni, BH), `selection/pairs.py`, `selection/fdr_accounting.py`, `selection/phase3a.py` (orchestration),
`selection/outputs.py`, `selection/reporting.py`.

Decisions: signal panel `prices_signal_adj_close.csv` (T rebuilt); config `selection.price_series` unchanged; BH denominator = full gross candidate count
per universe and window (111 / 175); spin-off-excluded, EG-unavailable and (selection-oriented) I(1)-failing or I(1)-unavailable pairs carry p = 1.0;
ungated q-values are reported separately and are descriptive; pair p = min(1, 2 min(p1, p2)) and is unavailable if either ordering fails;
Phase 2 forward-fills are kept and counted (`n_filled` columns), nothing else is filled; pair identity is alphabetical (Y = first ticker);
Johansen beta is normalised to +1 on log Y (spread = log Y - beta log X) and compared with OLS beta at the 0.25 relative tolerance.
Per-ticker pretests and per-pair results are computed once per window and shared by both universes (identical data); the multiple-testing accounting
is separate for each universe and window.
