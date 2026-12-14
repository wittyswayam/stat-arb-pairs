# Phase 2 - Data Collection & Processing

Status: **complete.** The pipeline was run on the real Yahoo Finance download (75 of 75 symbols,
downloaded 2026-11-30 on Windows, pandas 3.1.1, yfinance 1.8.0). Sections 1-6 describe the code and
its synthetic-data tests; section 7 holds the real-data findings, kept separate on purpose. The full
generated report is `reports/data_quality_report.md`.

## 1. What was built

| Module | Purpose |
|---|---|
| `data/download.py` (Phase 1) | Raw download with manifest and hashes |
| `data/reconcile.py` | Adjusted-price vs Close-ledger reconciliation: dividends, short liabilities, splits |
| `data/clean.py` | Load, integrity check, calendar, per-ticker validation, cleaning, panel, processed output |
| `data/eda.py` | Return summary, correlations, coverage, 5 figures, data-quality report generator |
| `scripts/run_phase2.py` | End-to-end driver; refuses to run (writes nothing) without real raw data |

## 2. Reconciliation of the signal series and the Close ledger

Identity checked on every day: Adj Close return = total return implied by Close and Dividends.
Two position P&L bases exist and are never added together:

- **Ledger:** `shares x (close change)` plus `shares x dividends` for ex-dates in `(entry, exit]`.
  Shorts have negative shares, so they pay the dividend.
- **Total return:** `entry notional x (adj_close change)`; dividends are already inside it.

Entitlement rule: held at the close of the day before the ex-date. Entering on the ex-date earns
nothing; exiting on the ex-date still earns it.

### Technical finding: two adjustment conventions

The textbook identity (reinvest at the ex-date close) and the Yahoo/CRSP back-adjustment factor
`1 - D/prev_close` differ by roughly (ex-date price move x dividend yield). The synthetic tests
show this is about 5 bp for a 5% move and a 1% dividend. I therefore did not hard-code either one:
`adjustment_convention: auto` fits both per ticker on ex-dividend days and reports the winner.
Which one Yahoo actually follows is an empirical question that the real-data run answers; I have
not verified it.

### Two different gaps, deliberately not conflated

- **Data gap** (ledger with dividends reinvested vs Adj Close return): must be ~0. Tolerance
  `reconcile_tolerance_bps` applies here. A failure means missed dividend, double adjustment or
  split mismatch.
- **Convention gap** (cash dividends vs reinvested): real and small; reported, not an error. A
  real ledger holds dividends as cash while a total-return index reinvests them. Its exact size is
  asserted against an analytic formula in the tests.

### Synthetic test evidence (`tests/test_reconcile.py`, 76 tests)

The generator builds true unadjusted economics first, derives Yahoo-style columns from them, and
compares against an independent real-world oracle that tracks real shares through splits.

| Risk | Test result |
|---|---|
| Long dividend reconciles | data gap < 1e-8 bp, both conventions |
| Short pays dividend | sign negative, ledger is the exact mirror of the long, reconciles |
| Price-only ledger omits short liability | gap > 50 bp; including the liability brings it under 5 bp |
| Ex-date boundaries | entry day-before / on / exit on / before / after: 5 cases, each counted correctly |
| Dividends double counted (TR P&L + explicit dividends) | overstates by about one dividend yield, shown in test |
| Dividend adjusted twice inside Adj Close | flagged as a dividend-day break; reconciliation fails |
| Dividend missing from Dividends column | flagged as a non-event-day break |
| Splits 2:1, 3:2, 4:1, 1:2, 1:10; long and short; both conventions; dividends before and after | ledger equals real-world oracle to 1e-9 |
| Split and dividend on the same day | equals oracle |
| Split adjusted twice | detected; P&L error > 5% of notional if ignored |
| Split not adjusted at all | detected |
| Dividends not split-adjusted | detected as dividend-day break |
| Undeclared split-like move | flagged, not dropped |
| Genuine -30% crash | not mistaken for a split |

One bug found by these tests and fixed: the undeclared-split heuristic first used the broad 10%
tolerance and labelled a -30% crash a 3:2 split. It now has its own 3% tolerance
(`undeclared_split_tolerance`).

## 3. Cleaning rules

Raw files are never modified. Only price gaps of at most 3 consecutive sessions inside a
ticker's own span are forward-filled, each recorded in `filled_mask.csv` (volume set to 0 on
filled days). No leading or trailing gap is filled; no dividend or split is created or moved.
Nonpositive prices are treated as missing.

Exclusion (logged with reasons): fewer than 95% of calendar days, more than 2% internal
missing, a gap longer than 3 days, a declared split that is unadjusted or double-adjusted, or a
residual above 500 bp (structural inconsistency).
Flag only (data kept): large returns (> 40%, labelled split / dividend / unexplained), OHLC
inconsistency, stale price runs, adjustment breaks above 10 bp, dividends above 5% of price,
possible undeclared splits.

## 4. Deviations from Phase 1 (technical reasons, no parameter changes)

| Change | Reason |
|---|---|
| `calendar: reference_ticker` (SPY) instead of `XNYS` | No exchange-calendar package, installs disabled. Calendar gaps relative to other tickers are reported. |
| `adjustment_convention: auto` and a `data.quality` block | Finding in section 2; the quality thresholds were previously implicit. |
| `crosscheck_enabled: false` (already in v2) | Stooq terms unverified. |

Universe, periods, walk-forward windows, selection rule, trading rules and portfolio limits are
unchanged, and the test enforcing the periods and windows still passes.

## 5. How to run on real data

```powershell
python scripts\download_data.py
python scripts\run_phase2.py
```

Outputs: `data\processed\*.csv`, `reports\data_quality_report.md`, `results\tables\*.csv`,
`results\figures\eda_*.png`.

## 6. Limitations (design level)

Survivorship bias; single vendor; SPY-derived calendar; forward-filled prices are stale, not
observations; dividend pay-date lag, taxes and withholding ignored; the live Yahoo download path
has never been exercised.

## 7. Real-data results (computed by `scripts/run_phase2.py`, not synthetic)

### Dataset and integrity
- 75 CSV files + `manifest.json`; 75/75 downloaded, 0 failed; every SHA-256 matches the manifest;
  the manifest's config fingerprint equals the current `config.yaml`. Raw files were copied
  byte-for-byte into `data/raw/yahoo/` and re-verified after the run.
- Calendar (SPY): 4,276 sessions, 2009-01-02 to 2025-12-31, no weekend dates, and no date that
  most other tickers have but SPY lacks.
- Included 73 of 74 universe tickers. All 73 are complete for the train, validation and test periods.

### Exclusion
| Ticker | Reason | Detail |
|---|---|---|
| VOO | `insufficient_history` | First price 2010-09-09; 90.1% of calendar days, below the pre-registered 95% rule |

VOO is excluded by the unchanged rule, not by a data defect. Note it would be usable in walk-forward
windows after 2012; whether to relax the rule is a decision for you (Section 8).

### Data-quality counters (73 included tickers, 312,148 rows)
No nonpositive prices, duplicate dates, rows outside the calendar, missing days, filled days,
zero-volume days, OHLC inconsistencies or adjustment breaks. Longest run of identical closes: 3
sessions. Two large moves (|log return| > 0.40), both genuine and explained: Citigroup 2009-02-27
(-49%) and Occidental 2020-03-09 (-73%, oil crash). One large dividend: Costco 2012-12-06
(special dividend, 6.6% of price). One possible undeclared split: EOG 2020-03-09 (-32%, same oil
crash; a false positive of the heuristic, kept as a flag).

### Adjusted-price vs ledger reconciliation
- **Convention.** All 73 tickers follow `prev_close` (Adj Close factor 1 - D / previous Close). RMS
  residual on ex-dividend days about 0.002 bp, against up to 38 bp for the alternative convention.
- **Data gap** (ledger with dividends reinvested vs Adj Close return): at most 0.18 bp over
  17-year buy-and-hold positions; at most 0.027 bp over any 60-session window (4,216 windows per
  ticker). Long and short, all periods: every position within the 5 bp tolerance.
- **Short dividend liability.** A short owes exactly the dividend a long receives; over 60-session
  windows the mean dividend is 59 bp of entry price (largest 797 bp). Ignoring it would misstate a
  short's P&L by that amount.
- **Convention gap** (cash dividends vs reinvested index): mean 3.3 bp, worst 232 bp (XLE, a 4.3%
  dividend inside a window followed by a price rebound) over 60 sessions. It reaches thousands of
  bp only over multi-year holds. For the strategy's maximum 60-day hold it is small but not
  zero; Phase 5 must use the cash ledger and report P&L on that basis, not the index.
- **Corporate actions.** 37 entries in the Stock Splits column (32 tickers, VOO's event included), classified by
  rule: **20 genuine splits** and **17 spin-off-like events on 13 tickers** (ABT, COP, EXC, HON x4, IBM, KMB, MMM,
  MRK, OXY x2, PFE, T, VZ, XLF). The event-day Close return is an ordinary market move, not forced to zero (corrected statement; see the addendum); for
  ratios near 1 the price-jump test reports `declared_split_small_ratio` (cannot decide). Spin-offs are not splits; see
  [phase2_corporate_actions.md](phase2_corporate_actions.md) for how Yahoo adjusts them, the traded-price
  reconstruction, the ledger guard and a unit inconsistency in T's dividends.

### Bug found on real data and fixed
OXY and HON were first excluded as "double-adjusted splits": the price-jump test could not
distinguish ratios near 1 from a real adjustment error (an ordinary +3.8% day looked like a 1.042
factor). That was a flaw in my check, not in the data. Fractional ratios are now classified as
indeterminate and kept. Three regression tests cover it. This is the only change to the pipeline
logic made after seeing the data.

### Limitations that matter for later phases
1. Yahoo derives Adj Close from its own Close and Dividends, so the near-zero gaps prove internal
   consistency, not that Yahoo's dividend and split records are right. No independent source
   (Stooq disabled).
2. Spin-off-adjusted Close is not the traded price for the 13 spin-off tickers before each event. Traded prices
   are reconstructed (Close x F) and labelled exact or estimated; positions across spin-off ex-dates are not
   allowed. T's Dividends are unscaled against a scaled Close, so its Adj Close overstates total return by about
   148 bp/yr (flagged, not replaced). See the addendum.
3. Survivorship bias and the SPY-derived calendar are unchanged.

## 8. Decision for you
VOO fails the 95% history rule only because it launched in Sept 2010. Options: keep it excluded
(default, no change), or allow per-window availability in Phase 3 (a ticker joins a formation
window once it has enough history). Nothing has been changed pending your choice.

## 9. Test results (separate from the real-data results above)
Command: `python -m pytest`. Result: **246 passed, 0 failed, 0 skipped** (config 30, download 12,
reconcile 76, clean 27, eda 9, corporate actions 54, windows 10, dividend units 28). All tests use synthetic data only.
