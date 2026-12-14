# Phase 4 data readiness (revision 4)

Status: proposal input (no backtest implemented or run). Facts come from the v4_validated baseline (ZIP SHA-256 `c87e6076…0da21`, verified before
extraction). Numbers marked *(formation data only)* use pre-trading-window data and are **not** performance estimates.

## 1. What the frozen research supplies, and how sessions are counted

| Fact (verified in `results/phase3b/funnel_by_period.csv`, `candidate_pool.csv`, `oos_persistence.csv`) | Value |
|---|---|
| Available walk-forward windows | 30 of 32 (train-00/01 lack 504 sessions of history); 14 train, 6 validation, 10 test |
| Selected pair-window observations | **6 primary, 12 expanded** (13 unique pair-windows, 12 distinct pairs across both universes) |
| Windows containing a selected pair | **primary 3** (train-02, train-07, validation-00); **expanded 4** (those plus train-12). The union across universes is 4 of 30 |
| Validation-period selected records | 3 (primary COP\|CVX; expanded XLU\|XLV, COP\|CVX), all in validation-00 |
| Test-period selected records | **0 in either universe** (6 FDR candidates existed — 4 primary, 2 expanded — all failed an economic filter) |
| OOS persistence (126-session ADF/KPSS, 18 records) | 1 of 18 meets both criteria (IJR\|MDY, expanded, train-02: ADF p = 0.000265, KPSS p ≥ 0.10 at the table boundary) |
| Profitability evidence | none |

### 1a. The 504 versus 3,772 denominators (investigated)

Both are **unique calendar sessions**, not repeated observations: trading windows tile each period in non-overlapping 126-session blocks, so a window-session and
a unique session are the same thing (checked by counting: 3,772 window-sessions = 3,772 distinct dates; all 32 windows give 4,024 = 4,024).

| Quantity | Count | Meaning |
|---|---|---|
| Calendar sessions 2009-01-02 … 2025-12-31 | 4,276 | whole processed panel |
| Sessions in all 32 trading windows | 4,024 | 2010-01-04 … 2025-12-31 |
| Sessions in the **30 available** windows | **3,772** | train 1,761 + validation 756 + test 1,255 (train-00/01 contribute the 252 unavailable sessions) |
| Sessions in windows with a selected pair, **expanded** (4 windows × 126) | **504** | 13.4% of 3,772 |
| Sessions in windows with a selected pair, **primary** (3 windows × 126) | **378** | 10.0% of 3,772 |
| **Pair-session observations** (pair-windows × 126) | expanded 1,512; primary 756 | these overlap in calendar time (up to 8 pairs trade the same session) and are **not** independent sessions |

Revision 1 said "504 of 3,772 available trading sessions (13%)" without saying which universe and without distinguishing pair-sessions; the figure is correct only
for the expanded universe (and the union), and the primary figure is 378 (10%). Corrected in this revision. Any statement about "time in the market" must use unique sessions; pair-session counts must never be used as a sample size.

Consequence: a backtest of the frozen pool can only trade in 2011, 2013-14, 2016 and 2018 (expanded) or 2011, 2013-14 and 2018 (primary), in clusters that are cross-correlated within a window (train-02 holds 8 of the 12 expanded observations). It has **no test-period trades by construction**. Any performance figure is a small-sample, in-sample-period description.

## 2. Data available

| Item | Location | Notes |
|---|---|---|
| Daily raw OHLCV + dividends + splits, 73 tickers + `^VIX` | `data/raw/yahoo/*.csv` (+ `manifest.json`, SHA-256 per file) | Yahoo, `auto_adjust=False`; 2009-01-02 … 2025-12-31 |
| Processed panel: Close, Adj Close, signal Adj Close, Volume, reconstructed traded close and reliability flags | `data/processed/` | 4,276 sessions on the SPY calendar; **0 missing cells and 0 forward-filled cells** (checked: `prices_close.csv` has no NaN; `filled_mask.csv` sums to 0; `quality_by_ticker.csv` shows 4,276 valid days and 0 internal missing days for every selected ticker) |
| Dividends, splits and spin-off-like events | `data/processed/dividends.csv`, `results/tables/corporate_events.csv` | 20 genuine splits, 17 spin-off-like; frozen dividend-unit classifier (R1); R2 opt-in only |
| Forced-exit schedule | `results/tables/phase2_forced_exit_schedule.csv` | 17 rows (exit signal, flat-at-close, ex-date) |
| Walk-forward windows | `results/tables/phase2_windows_lookback.csv` | formation 504, trading 126, lookback convention |
| Selected pools; formation alpha/beta | `results/phase3b/candidate_pool.csv`, `economic_filters.csv` (`alpha_refit`, `beta_refit`), Phase 3A `spread_diagnostics.csv` (`ols_alpha`, `ols_beta`) | alpha is not in `candidate_pool.csv` |
| Accounting helpers | `src/statarb/data/reconcile.py` (`ledger_position_pnl`, `reinvested_ledger_pnl`, `total_return_position_pnl`, `reconcile_position`), `corporate_actions.py` (`reconstruct_traded_close`, `spinoff_trading_masks`, `forced_exit_schedule`, `assert_no_spinoff_crossing`) | Phase 2 tested; reusable |
| Empty placeholders | `src/statarb/strategy/`, `backtest/`, `evaluation/` | no trading code exists |
| Pre-registered trading parameters | `config/config.yaml` (`signal`, `sizing`, `execution`, `costs`, `evaluation`, `experiments`) | described as fixed before any backtest; not independently verifiable (no version history in the archive) |

## 3. Data missing (not invented; assumptions flagged)

| Missing | Effect | Treatment proposed |
|---|---|---|
| Bid/ask quotes, depth | true spread cost unknown | the single pre-registered baseline cost (methodology §D2); cost scenarios and an optional Corwin-Schultz proxy from High/Low are deferred to Phase 6 |
| Historical borrow fees and availability | short cost and recall risk unknown (easy-to-borrow status cannot be verified from the data) | 50 bp/yr flat assumption, flagged; ACT/365 accrual; any borrow sweep deferred to Phase 6 |
| Broker commissions, regulatory fees | | 0.5 bp per side per leg stand-in |
| Intraday prices, auction prints | close fills assumed | next-session close (baseline); a next-open variant (needs OHLC processing) is deferred to Phase 6 |
| Dividend **payment dates** | cash timing | ex-date booking, stated assumption |
| Risk-free rate series | | 0 (config) |
| Delisted or merged securities, historical index membership | survivorship | fixed universe of 73 survivors, documented |
| Independent verification of Yahoo adjusted prices | single vendor | existing Phase 2 internal checks; independent dividend check covers a subset (`data/external/README.md`) |
| Taxes, withholding, margin financing | | ignored (stated) |

## 4. Data-quality points that matter for trading

- **Spin-off-like events** (17) make a held position unvaluable across the ex-date; `flatten_before_ex` (flat at the prior close, 5-session entry blackout) must be enforced (exit signal at ex−2, fill at ex−1, entry-fill blackout ex−5 … ex−1, ex-date entry fill allowed, either leg's ticker triggers; all 17 rows of the frozen schedule were read-only checked to have ex−signal = 2 and ex−flat = 1 sessions; methodology §C5). For the selected windows I compared the event table with the window dates plus a 60-session maximum holding horizon after the entry fill (checked with a one-session margin): no selected ticker has a split or spin-off-like ex-date inside a selected trading window or that horizon (COP 2012-05-01 and KMB 2014-11-03 fall later; the CL split on 2013-05-16 precedes train-07). The rule must still be implemented and tested.
- **Dividends and units.** Seven tickers that appear in selected pairs have `dividend_units_status = unverified` in the frozen Phase 2 table (IJR, XLK, XLY, XLU, EWU, CL, WMT; MA's assessment is unverified although its status is `verified_scaled`). The adjustment convention fitted for all 22 selected tickers is `prev_close`. The per-leg 5 bp reconciliation is an **internal consistency check** between Yahoo `Close`, `Dividends` and `Adj Close`; it is **not independent verification** of dividend amounts or units (two vendor series can share the same error), so cash-dividend accounting for unverified tickers stays uncertain. Phase 4 would report the dividend cash of **legs** (each leg's own entry and exit fill, including any orphan period and open legs of incomplete runs) spanning ex-dates of these tickers separately (methodology §D4, D14d: proposed, AWAITING USER APPROVAL). The frozen classifier and its table are not changed. The selected trading windows contain 31 (train-02), 4 (train-07), 5 (train-12) and 8 (validation-00) dividend ex-dates across the expanded-universe tickers of those windows.
- **Reconstructed traded closes.** `traded_close = Close × F`: exact for genuine splits, **estimated** where a later spin-off-like factor exists (COP before 2012-05-01, KMB before 2014-11-03 — both relevant to selected windows); `traded_close` is used only for traded-share granularity, not for marking or execution prices; but the rounded quantity sets the actual position size and so can affect P&L (by at most one traded share per leg). Trades whose rounding used an estimated price are flagged.
- **Whole-share rounding:** with $1m and a 10% pair gross, $100k is far above single-share prices, so rounding error is small.
- **Liquidity** (median daily dollar volume in the selected windows, Close × Volume): smallest is EWU at about $26m (train-02); most legs are $140m–$3bn. A $100k pair leg is under 1% of median volume everywhere. This says nothing about capacity at scale.
- **Spread scale** *(formation data only)*: residual standard deviation of the formation spread ranges from 158 bp (IJR\|MDY) and 173 bp (CL\|KMB) to 1,220 bp (BAC\|JPM). The pre-registered round-trip cost is 11 bp of pair gross. Costs are not obviously prohibitive against nominal spread volatility, but the rolling 60-session volatility at trade time is what matters and has not been looked at.
- **Hedge ratios are not 1** (formation beta 0.73–2.31, e.g. COST\|WMT 2.31, BAC\|JPM 1.64): ratio-neutral positions are not dollar-neutral, so portfolio net exposure is nonzero by construction.

### 4a. Adjusted-price "vintage independence": what is and is not claimed

Revision 1 and `docs/phase1_research_design.md` §3 say the adjustment "carries no information about the future" because Yahoo rescales all earlier history by one constant factor at each new ex-date.
The precise, qualified statement is:

**Claim (holds under the assumptions below).** For any two dates s < u that both precede a later ex-date, ln(Adj_u / Adj_s) is the same in every vintage of the series taken after u. Hence (i) returns, (ii) OLS slopes with an intercept, (iii) ADF/KPSS with a constant and (iv) a rolling z-score (mean and standard deviation inside the window) are identical whichever vintage is used, **provided the whole window comes from one vintage**.

**What the claim does not cover.**
1. A **fixed-α spread** s_u = ln Y_u − α − β ln X_u is *not* vintage-independent if α is fitted in one vintage and applied to prices from another: moving from vintage F to a later vintage *t* shifts each leg's log price by a constant (the log of the dividend factors for ex-dates in (F, t]), so s moves by the constant (Δc_Y − β·Δc_X) — the effect of dividends paid between formation and decision date. The backtest is consistent because α, β and the trading-window spread both come from the **single final snapshot**. A live implementation would have to re-base α whenever a dividend adjustment occurs; a live system holding a stale α would **not** reproduce the backtest. Rolling z-scores are unaffected.
2. It says nothing about the **cash P&L**, which comes from `Close` and explicit dividends, not from `Adj Close` (and the cash and total-return conventions differ by a reported gap).

**Assumptions the statement rests on (each is an assumption, not a measurement):**
- A1. The vendor's adjustment factor for an ex-date depends only on that dividend and a close known by that date (`prev_close` or `ex_close` convention), and is applied uniformly to all earlier history. The Phase 2 reconciliation tests this per ticker within tolerance (RMS in bp reported per ticker); it does not prove exactness, and the Phase 1 sentence quoted above was written before any empirical check.
- A2. The vendor did not restate dividends, closes or splits retroactively between vintages. Only one snapshot exists (download time and file hashes in `data/raw/yahoo/manifest.json`); earlier vintages are **not observable**, so "what a trader would have seen" cannot be reproduced, only argued.
- A3. Tickers with a rebuilt signal series (R1 `rebuild_separate`, e.g. T) follow the same property through the rebuilt total-return series; none of them is in a selected pair.
- A4. Float round-trip noise (accepted limitation D1) is negligible relative to the 5 bp tolerance.
- A5. Dividend ex-dates and amounts are known on the ex-date (no later revisions).

A test is proposed for the Phase 4 test suite: rebuild the adjusted series from `Close`, `Dividends` and splits with data truncated at several earlier dates (reusing `rebuilt_adj_close`) and confirm that log differences between dates inside the truncated range equal those of the final-vintage series to within float tolerance; this tests the rebuild, not the vendor.

## 5. Can the project support realistic backtesting?

- **Mechanically, yes** for a daily, close-to-close, baseline-cost backtest of the frozen pool in a continuous account: all inputs exist, the panel has no missing values, and tested accounting helpers exist. The missing-price and orphan-leg paths cannot be exercised on real data (0 missing cells) and are synthetic-test cases only (including the proposed account-wide entry suspension, D15e, AWAITING USER APPROVAL).
- **Statistically, no** for any claim about profitability: 3 (primary) or 4 (expanded) active windows, 6–12 dependent pair-window observations, no test-period trades, no tuning sample (validation has 3 records in one window), no quotes or borrow data.
- **Realism is bounded** by closing-price fills, assumed costs and an assumed borrow rate. Results must be presented as descriptions under the assumed baseline costs, not as achievable returns; Phase 4 runs no cost scenarios.
