# Research limitations

This document lists what the research does **not** establish. Items are recorded, not fixed: the approved methodology, thresholds,
windows and universes are unchanged. Section A (implementation) and Section B (methodology) are kept apart on purpose.

## A. Implementation defects and accepted implementation limitations

No reproducible defect in the statistical implementation was found in the v4 validation review (`docs/validation_report.md`).
Accepted limitations of the implementation:

| ID | Limitation | Effect |
|---|---|---|
| D1 | Numbers pass through a pandas float round-trip (CSV text) between stages | Stored values are not bit-identical to Phase 3A; no effect on any decision. Accepted. |
| I1 | No concurrency lock on publication (`selection/staged_publish.py`) | Two simultaneous runs against the same output directory are not supported. Atomic exchange is used on Linux (`renameat2`); elsewhere a two-rename fallback leaves a short window that `recover_interrupted()` can detect. |
| I2 | No historical hashes exist for `signal_series_source.csv` and `phase2_universes.csv` | They are labelled "observed now", not "historical", in manifests. |
| I3 | R2 (same-day exclusion) is opt-in and has not been applied to any historical data | Historical outputs are R1. The defect R2 addresses is latent (0 observations). |
| I4 | Orchestration tests use stand-in statistics (`tests/fake_statsmodels.py`) | They test plumbing only; statistical correctness rests on the real-statsmodels and independent tests. |

## B. Methodological limitations (approved design; not changed)

1. **In-sample reuse of formation observations.** The pair p-value, hedge ratio, spread, half-life, zero-crossing count and
   split-half drift are all computed on the same 504 formation sessions that were used to choose the pair. The screen is therefore
   an in-sample selection; only the OOS block is out of sample.
2. **Regression orientation.** The Phase 3B spread uses the alphabetical orientation (Y = first ticker). Engle-Granger is run in
   both orientations and the smaller p-value is used (Bonferroni over two), but the hedge ratio and spread come from the
   alphabetical regression, not from the orientation that produced the smaller p-value. beta(y|x) x beta(x|y) = R^2, so the two
   hedge ratios differ unless R^2 = 1.
3. **Weak zero-crossing threshold.** A white-noise series crosses zero about 250 times in 504 sessions; the >= 12 requirement is
   met by almost any stationary-looking series and is not a strong filter (QQQ|SPY failed by one crossing).
4. **No significance requirement on the half-life.** The half-life is a point estimate from AR(1) OLS (valid iff -1 < b < 0) with
   bounds 3..60 sessions; no confidence interval or test of b < 0 is applied beyond the Engle-Granger screen.
5. **Multiple testing.** Benjamini-Hochberg runs per universe and window (denominator 111 primary / 175 expanded). Windows overlap
   (504-session formation, 126-session step: 75% shared data) and pairs share tickers, so tests are dependent and the same pair
   recurs; FDR control is not claimed across windows, and BH under dependence is not guaranteed in general.
6. **Survivorship and universe construction.** The universe (59 primary / 73 expanded tickers) is a fixed list of currently
   available ETFs/stocks from Yahoo Finance; delisted or merged instruments are absent, and the list was chosen with knowledge of
   the present. Yahoo adjusted prices are a single vendor with no cross-check.
7. **Limited and dependent OOS evidence.** 18 pair-universe-window records of 126 sessions each, 13 unique pair-windows, no
   test-period selection at all, no multiple-testing correction. ADF/KPSS on an estimated spread use standard critical values that
   are not strictly valid for estimated residuals; the checks are descriptive.
8. **No profitability evidence.** There are no entry/exit rules, position sizing, portfolio construction, transaction costs,
   borrow/short constraints, execution model or backtest. Statistical persistence of a spread is not trading profitability, and
   nothing in this repository shows that a strategy is profitable.
9. **Threshold sensitivity not studied.** All thresholds are fixed approved values; no sensitivity analysis was run.
