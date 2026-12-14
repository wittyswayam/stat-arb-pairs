# Phase 1 - Research Design & Implementation Plan (v2)

Status: revised after review, **awaiting approval**. Nothing here has been run on market data.

## 0. What changed from v1

| # | Requested change | Where addressed |
|---|---|---|
| 1 | Do not require all four tests to agree; report independently; justify a selection rule | Section 6 |
| 2 | Review adjusted-price methodology (dividends, splits) and document series used | Section 3 |
| 3 | Portfolio-level allocation: per-pair cap, gross cap, max positions, overlap management | Section 8 |
| 4 | Keep train/validation/test periods and walk-forward | Section 5 (unchanged, enforced by a test) |
| - | statsmodels via requirements/pyproject; no hand-written tests | Section 11 |
| - | Reproducible download script for Windows | Section 4 |

## 1. Research question

Do statistically validated, cointegrated pairs of liquid US ETFs and large-cap equities
produce mean-reversion profits that survive realistic costs, out-of-sample, across market
regimes? A null or weak result is an acceptable outcome and will be reported as such.

## 2. Universe

74 tickers in 14 economically-motivated groups (`config/config.yaml`), plus SPY (already in the
universe) and ^VIX as benchmark/context series only. Pairs are formed within a group:
181 candidate pairs instead of 2,701. This is an economic prior that reduces the
multiple-testing burden.

Limitations to be documented in the final report:
- **Survivorship bias.** The universe is today's liquid names; free sources do not carry
  delisted securities. It can be mitigated, not removed. Tickers lacking history are dropped by
  rule and logged, never patched. Single-stock results are likely biased upward.
- **Single data vendor** (Yahoo). A Stooq cross-check is configured but **disabled**
  (`crosscheck_enabled: false`) because its current terms and coverage are unverified.
- **No tax or dividend-withholding effects.**

## 3. Price-series methodology (dividends and splits)

### Series available from the source (downloaded with `auto_adjust=False, actions=True`)

| Column | Meaning |
|---|---|
| `Close` | split-adjusted only: the price a share actually traded at, in today's share units |
| `Adj Close` | split- and dividend-adjusted: a **total-return index** |
| `Dividends` | cash dividend per share on the ex-date |
| `Stock Splits` | split ratio on the split date |

Raw files keep all of these exactly as returned. Nothing is silently adjusted.

### Which series is used where

| Purpose | Series | Reason |
|---|---|---|
| Spread, OLS/rolling-OLS hedge ratio, all stationarity/cointegration tests, z-score, half-life | `log(Adj Close)` | Strategy P&L is the change in the *total-return* spread. A raw-close spread shows spurious jumps on ex-dates (a price drop that is not a loss because the holder receives cash). |
| Benchmark and any return statistic | `Adj Close` returns | Total return, consistent with the signal series. |
| Share counts, dollar costs, mark-to-market, borrow fee base | `Close` | Real prices are needed to size integer share positions. |
| Dividend cash flows in the ledger | `Dividends` x shares, on the ex-date | Longs receive, **shorts pay**. This is the cost a total-return series also embeds for the short leg. |

### Why using adjusted prices does not leak the future

Yahoo rescales all history before each new ex-date by one constant factor. In logs that is an
additive constant per leg. Every statistic used here (OLS slope with intercept, ADF, KPSS,
Engle-Granger and Johansen with a constant, rolling z-score, half-life, returns) is
invariant to an additive constant in each leg's log price. The adjustment therefore carries no
information about the future. This is also why `use_log_prices: true` is enforced by the
config validator for `adj_close`.

### Splits

`Close` is already split-adjusted by the source, and so are the `Dividends` amounts, so the
ledger works in one consistent unit (today's share units). **No second split adjustment is
applied**, which would double-count. Integer rounding in those units is slightly unrealistic
for heavily split stocks; its effect is measured in Phase 5.

### Checks (Phase 2, logged per ticker; failures are flagged or the ticker is excluded)

1. **Split check:** large daily moves must coincide with a `Stock Splits` event, otherwise they
   are flagged as an unadjusted split or a bad tick.
2. **Adjustment-factor check:** the step in `Adj Close / Close` at each ex-date should equal
   roughly `1 - Dividend / previous Close`. Mismatches (including special dividends) are reported.
3. **Ledger reconciliation (Phase 5):** per-trade P&L from the share/cash ledger versus P&L
   from total-return series must agree within `reconcile_tolerance_bps`.

### Data vintage

Adjusted history changes whenever a new dividend is paid. Reproducibility therefore rests on a
pinned snapshot: the download manifest records the time, library versions, a hash of the data
configuration and a SHA-256 per file. Reported results will cite the manifest. Dividend pay-date
lag (ex-date vs cash receipt) is ignored.

I have not verified these Yahoo conventions empirically in this environment (no network);
the two Phase 2 checks above are what confirm them.

## 4. Data collection (reproducible, runs on your Windows machine)

`scripts/download_data.py` downloads every ticker to `data/raw/yahoo/<TICKER>.csv` and writes
`manifest.json`. It is resumable (existing files are kept unless `--force`), retries with
exponential backoff, writes atomically (no half-written CSVs), records failures without
aborting, and returns a non-zero exit code if anything failed. `^VIX` is saved as `_VIX.csv`
and Windows reserved names are handled. End date is made inclusive (Yahoo's `end` is exclusive).

Tested offline with an injected fake fetcher (11 tests). The live Yahoo path itself is
**untested here** because the network is blocked; the first run on your machine is its first
real test.

## 5. Chronology and walk-forward (unchanged)

| Period | Dates | Use |
|---|---|---|
| Train | 2010-2017 | Develop methods, debug, first parameter exploration |
| Validation | 2018-2020 | Compare parameter settings, hedge methods and selection rules |
| Test | 2021-2025 | Touched once, for the final out-of-sample report |

Inside each period: 504-day formation window, 126-day trading window, re-selection every
trading window, using only data available before each window. Positions are flattened at period
boundaries, so nothing is carried across a split.

## 6. Statistical methodology and pair-selection rule

### 6.1 What each test actually asks

| Test | Applied to | H0 | Evidence we want | Role |
|---|---|---|---|---|
| ADF (levels) | each leg | unit root | fail to reject | I(1) pretest |
| ADF (first differences) | each leg | unit root | reject | I(1) pretest (rules out I(2)) |
| KPSS (levels) | each leg | stationary | reject | I(1) pretest, reported; gates only if `kpss_gates_i1` |
| **Engle-Granger** | pair | no cointegration (residual has a unit root) | reject | **Primary test** |
| Johansen trace | pair | cointegration rank <= r | reject r = 0 | Confirmatory, reported |
| ADF on spread | estimated spread | unit root | reject | Diagnostic only |
| KPSS on spread | estimated spread | stationary | fail to reject | Diagnostic only |

All of these are computed and reported for every candidate pair in every formation window
(Phase 3 writes one table per window: statistics, p-values or critical values, and which gates
each pair passed), so they can be examined independently.

### 6.2 Why they are not simply AND-ed together

- **ADF/KPSS on an estimated spread are not valid as stand-alone tests.** The spread uses an
  estimated hedge ratio, so standard ADF/KPSS critical values are wrong. Engle-Granger is
  exactly the ADF-on-residuals test with the correct (MacKinnon) critical values, so a separate
  ADF on the spread adds no independent evidence. They remain useful as descriptive diagnostics.
- **Engle-Granger is the only test here that yields p-values**, which a false-discovery-rate
  procedure needs. statsmodels' Johansen returns statistics and critical values only.
- **An unadjusted AND of several tests has an unquantified false-discovery rate** and discards
  power, which already matters with ~504 observations.
- **Engle-Granger depends on which series is the dependent one**, so both orderings are run and
  combined as `p = min(1, 2 * min(p_y|x, p_x|y))` (Bonferroni over two).

### 6.3 Selection rule (default `eg_fdr`)

A pair (Y, X) in a formation window is a candidate if:

1. **I(1) pretest:** both legs fail to reject a unit root in levels and reject it in first
   differences (`i1_pretest.require`).
2. **Cointegration:** its adjusted Engle-Granger p-value passes Benjamini-Hochberg at FDR 10%.
   The denominator counts **all** within-group pairs, not only those surviving the correlation
   screen, so screening is never treated as inference and the control is conservative.
3. **Tradability (economic filters, not tests):** half-life in [3, 60] days (AR(1)/OU fit,
   requires a negative coefficient), at least 12 zero crossings in the window, hedge ratio > 0,
   and hedge-ratio drift across window halves <= 30%.
4. **Pool construction:** rank by adjusted p-value, at most one candidate pair per ticker, keep
   the best 20.

Johansen, ADF/KPSS-on-spread and the correlation are recorded, not gated. The correlation
screen (|rho| >= 0.5 on log returns) is a workload filter only.

### 6.4 Testing the rule instead of assuming it

Phase 6 compares three rules on **validation** data: `eg_fdr`, `eg_fdr_and_johansen`,
`eg_fdr_and_johansen_and_kpss`. Metrics: number of pairs, **out-of-sample persistence** (does
the spread stay stationary in the trading window; reported, never used for selection, which
would be look-ahead), and strategy results. The default is only changed if validation evidence
supports it, and the change is documented.

### 6.5 Caveats to report

- Tests have low power on ~2 years of daily data; some windows may select zero pairs. The
  strategy then holds cash, and the fraction of such windows is reported.
- BH assumes independence or positive dependence; tests sharing a ticker are dependent.
  Benjamini-Yekutieli is available as a conservative sensitivity check.
- A relationship that tested as cointegrated can break afterwards; this is exactly what the
  out-of-sample windows measure.

## 7. Trading rules and execution

Z-score of the spread (60-day rolling, configurable). Enter at |z| >= 2, exit at |z| < 0.5,
stop at |z| >= 4, max holding 60 days, 5-day cooldown after a stop. Signal at the close of day
t, fill at the close of day t+1 (a lag of 0 is rejected by the validator). Costs: 0.5 bp
commission + 5 bp slippage per side per leg, plus 50 bp/year borrow on shorts (an assumption,
stated in the config). Cost scenarios 0-20 bp per side are swept in Phase 6.

## 8. Portfolio-level capital allocation and overlap management

All fractions are of equity marked at the signal date. Gross of a pair = |long| + |short|.

### 8.1 Limits

| Requirement | Parameter | Default |
|---|---|---|
| Maximum allocation per pair | `max_gross_per_pair_fraction` | 10% |
| Maximum gross exposure | `max_gross_exposure_fraction` | 100% |
| Maximum simultaneous positions | `max_simultaneous_pairs` | 10 |
| Maximum net exposure | `max_net_exposure_fraction` | 10% |
| Maximum gross in any one ticker | `max_single_name_gross_fraction` | 10% |
| Concurrent pairs sharing a ticker | `max_pairs_per_ticker` | 1 |

With the defaults, 10 pairs x 10% reaches exactly the gross cap, so the cap is the binding
constraint at full capacity. Leg sizing is hedge-neutral: X notional = hedge ratio x Y notional.

### 8.2 Overlap rules

| Situation | Rule (default) |
|---|---|
| More entry signals than free slots on one day | Entry priority by selection rank (best Engle-Granger evidence first); `abs_zscore` is a variant |
| An entry would breach any limit | **Skip** the entry (no partial scaling); the reason is logged and reported as a table |
| Two pairs share a ticker | Disallowed while one is open (`max_pairs_per_ticker: 1`) |
| Hedge ratio changes while holding | **Frozen at entry**; legs are not rebalanced mid-trade |
| Pair re-estimated while holding | Exit and stop use the **entry-time spread definition** (`exit_signal_spread`) |
| Open pair is dropped at re-selection | `run_to_exit` (bounded by stop-loss and max holding); it still occupies a slot. `close_at_next_execution` is compared in Phase 6 |
| Capital freed at exit | Usable the next day |
| Re-entry into the same pair | Allowed after exit; cooldown after a stop |
| End of train/validation/test period | **Flatten**; costs are charged; nothing carried across periods |

Entry checks run in a fixed order (selected and not in cooldown, not already held, free slot,
ticker overlap, gross cap, net cap, single-name cap, minimum notional) and each rejection is
counted by reason. Notionals are set at entry from equity at that date and not resized.

## 9. Evaluation

Sharpe, Sortino, annualised return, maximum drawdown, win rate, profit factor, turnover, with a
stationary-bootstrap confidence interval on the Sharpe ratio. Benchmarks: SPY total return,
equal-weight universe, cash. Parameters are pre-registered in the config; sweeps are judged on
validation only; Sharpe is never the sole selection criterion (drawdown, turnover, trade count
and neighbouring-parameter stability are reported with it).

## 10. Repository layout

```
stat-arb-pairs/
  config/config.yaml           single source of truth, validated on load
  requirements.txt, pyproject.toml
  scripts/    download_data.py, check_environment.py
  src/statarb/
    config.py, logging_utils.py
    data/       download.py (done); clean, align, EDA     (Phase 2)
    stats/      ADF, KPSS, EG, Johansen, OLS, half-life    (Phase 3)
    selection/  walk-forward pair selection                (Phase 3)
    strategy/   signals, state machine, sizing, risk       (Phase 4)
    backtest/   engine, costs, ledger, walk-forward        (Phase 5)
    evaluation/ metrics, benchmarks, regimes, plots        (Phases 5-6)
  tests/      pytest suite (statsmodels tests auto-skip when it is absent)
  data/raw, data/processed, results/, reports/, docs/, logs/
```

## 11. Environment and dependencies

- `statsmodels>=0.14.1` is in both `requirements.txt` and `pyproject.toml`. No test is
  reimplemented by hand. Tests that need it carry `@pytest.mark.requires_statsmodels` and are
  **skipped, not faked,** when it is missing.
- `scripts/check_environment.py` reports which packages are present.
- (Updated in v4.) This paragraph originally recorded that statsmodels, yfinance and the network were unavailable in the authoring
  sandbox. Phases 2-3B and the OOS run have since been completed on the researcher's machine (statsmodels 0.15.0), and the real-statsmodels
  tests pass in an isolated environment; see `docs/validation_report.md`.
- Open risk: I could not verify that the newest pandas (3.x, which is installed here) works with
  the statsmodels release you will install. If it does not, pin pandas below 3 in
  `requirements.txt`; the environment check will show it immediately.

## 12. Phase plan

| Phase | Deliverable | Main tests |
|---|---|---|
| 2 | Cleaner, aligner, price-methodology checks, EDA | Synthetic gaps, outliers, split and dividend factors |
| 3 | Stat tests, hedge ratios, half-life, per-window test tables, selection | Known-answer simulations: cointegrated vs independent random walks; false-positive rate under the null |
| 4 | Signal state machine, sizing, overlap rules | Hand-computed entry/exit/stop sequences; each limit rejects as specified |
| 5 | Backtest engine, ledger, costs, walk-forward, metrics | Accounting identities; no-look-ahead test; ledger vs total-return reconciliation |
| 6 | Experiments 1-5, selection-rule and overlap-policy comparisons, regimes | Reproducibility with fixed seed |
| 7 | Full suite, charts, report, README | End-to-end run from a clean checkout |
