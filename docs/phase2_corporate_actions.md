# Phase 2 addendum - spin-offs, distributions and share-level accounting

Scope: the 13 tickers with spin-off-like entries in Yahoo's `Stock Splits` column. Universe and strategy
parameters are unchanged. Real-data facts come from the downloaded files; test results are in section 6.

## 1. What Yahoo does (established from the raw files)
Entries in `Stock Splits` are classified by rule (ratio or its reciprocal an integer >= 2 -> `genuine_split`,
otherwise `spinoff_like`): 37 entries, 32 tickers: **20 genuine splits** and **17 spin-off-like events on 13
tickers** (ABT, COP, EXC, HON x4, IBM, KMB, MMM, MRK, OXY x2, PFE, T, VZ, XLF). The earlier "20 integer /
6 non-integer / 11 small-ratio" wording was a different grouping of the same 37 entries and is superseded.

- Yahoo back-adjusts `Close`, `Volume` and (mostly) `Dividends` by F, the product of later factors.
  **Correction (v2.4):** an earlier version of this document, and my first report, said the factor is the price ratio
  P_cum / P_ex so that Close is continuous across the ex-date. That is wrong. On the real data the event-day Close return is
  an ordinary market move that is not forced to zero (T +7.7%, MMM +6.0%, EXC +3.9%, OXY +3.8%, COP +3.5%, KMB +1.6%,
  VZ +1.6%, PFE +1.8%, MRK +2.1%, ABT +2.0% while SPY was about 0 or negative; 10 of 17 above +1.5%). The factor behaves
  like a vendor-supplied distributed-value fraction phi = 1 - 1/k of the previous close (XLF 19%, COP 24%, T 24%,
  EXC 29%, MMM 16%, ABT 52%, HON/OXY/KMB/PFE/MRK/IBM/VZ 0.2-6%), and the adjusted series is the parent's own return
  ex-distribution. How Yahoo derives the number cannot be verified from this data.
- Reconstruction identity: traded close = Close x F. It reproduced known prices (AAPL 2014-06-06 = 645.57,
  ABT 2012-12-31 = 65.50). Volume is scaled by F, so dollar volume is invariant.
- Adj Close treats the distributed value as an adjustment of earlier prices, equivalent to reinvesting it in the parent. The holder in reality owns parent shares plus a separate security that is not in the data.
- A spin-off is not a split: after a split the claim is unchanged; after a spin-off the holder has two securities
  that then diverge. Treating the factor as a split makes a ledger in adjusted units wrong by
  distributed value x (R_parent - R_spun) over [ex, exit] when the ex-date market move is zero (the synthetic identity test), plus terms in
  that move otherwise; mirrored for a short, who must also deliver the spun-off shares.

## 2. Can Close be used for share quantities, execution prices, costs?
| Use | Verdict |
|---|---|
| Dollar notionals, bps costs, return P&L | Safe: invariant to F. |
| Share counts / integer rounding / minimum-notional | Only on reconstructed traded prices (Close x F). Exact (float rounding) for genuine splits; for spin-off tickers an ESTIMATE bounded by factor precision (3-4 decimals, about 0.01-0.05% per factor), not covering vendor error in the factor. |
| "Actual execution price" | Not available: the data are daily closes; the traded price is reconstructed, never observed. |
| Position held across a spin-off ex-date | Cannot be valued (spun-off security has no prices). |

Reliability labels in `prices_traded_close_reconstructed.csv` / `traded_close_reliability.csv` /
`traded_close_rel_error_bound.csv`: `as_reported` 236,172 cells, `exact_split_only` 44,496, `estimated_spinoff` 31,480.

## 3. The previous ledger
It tracked fixed shares in adjusted units with no corporate-action awareness. Correct for dividends and genuine
splits (tests), but across a spin-off it silently reinvests the distributed value in the parent. Fixed: the ledger now
accepts `spinoff_dates` and raises `SpinoffCrossingError` when `entry < ex_date <= exit`.

## 4. Accounting policy (config `corporate_actions`)
- `flatten_before_ex`: flat at the close before a spin-off-like ex-date (`flatten_lead_days: 1`); no new fills in
  the `entry_blackout_days: 5` sessions before it; entry at the ex-date close is allowed. `spinoff_trading_masks()`
  produces the masks. This assumes ex-dates are known in advance (they are announced); that is an assumption, not tested.
- Reported P&L uses real traded-price shares with a reliability flag; adjusted prices are never presented as execution prices.
- Integer-share execution is claimed exact only where the label is `as_reported` or `exact_split_only`; elsewhere "estimated".

## 5. Dividend units: a Yahoo defect found (T)
Round-amount test per segment (independent of Adj Close): Dividends x F round -> scaled like Close.
- Scaled (consistent): AAPL, ABT, COP, IBM, KMB, KO, MA, MMM, MRK, OXY, PFE, V, VZ.
- **T: unscaled** (hit rate 1.00 unscaled vs 0.08 scaled over 53 dividends; e.g. 0.41 stored for an adjusted-unit 0.31)
  while Close is scaled. Adj Close therefore overstates T's total return before 2022-04-11 (78% of days):
  **about 148 bp/yr** (7.93% vs 6.45% log TR/yr); mean 35 bp, max 66 bp over a 60-session window. The existing
  reconciliation could not see it because Yahoo derives Adj Close from the same inconsistent columns.
- Indeterminate (test cannot decide): CL, DUK, EOG, EWJ, EWU, EXC, HON, IJR, WMT, XLB/XLE/XLF/XLK/XLU/XLY, VOO. Not shown to be wrong; not shown to be right.
- No corrected series was substituted. `rebuilt_tr_log_returns(..., scale_dividends=True)` is the proposed alternative.

## 6. Tests (synthetic only; separate from real-data results)
`tests/test_corporate_actions.py`: 54 tests (40 before the approved changes, 14 after)  (classification, exact/estimated reconstruction with error bound, spin-off
economy oracle for long and short, guard boundaries, masks, dividend-unit check, rebuilt total return, config, pipeline
integration). Full suite: **246 passed, 0 failed** after the second round (see section 9).
One bug found in my own tests while writing them (NaN spun-off price before the ex-date) and fixed.

## 7. Remaining limitations
Signals: the Adj Close index treats a spin-off as reinvested in the parent, so a pair spread through the event contains
a structural step in the parent leg's economics; not corrected. Factor precision and vendor error untested without a
second source. Ex-date foreknowledge assumed. Dividend-unit test is indeterminate for 16 tickers.

## 8. Approved decisions and their implementation (v2.3)
1. **Flatten / blackout:** kept (`flatten_lead_days: 1`, `entry_blackout_days: 5`, both configurable). Assumption: ex-dates are
   known in advance. `forced_exit_schedule()` gives the exit signal and flat-at-close dates with reason `forced_spinoff`
   (`results/tables/phase2_forced_exit_schedule.csv`, 17 events); the Phase 5 backtester must log these exits separately.
2. **T rebuilt, Yahoo untouched:** `prices_adj_close.csv` is Yahoo as downloaded; `prices_signal_adj_close.csv` equals it for 72
   tickers and holds the rebuilt series for T (`signal_source = rebuilt_from_close_and_rescaled_dividends`). Justification is
   automatic and unanimous-evidence-only (every testable segment unscaled); otherwise the ticker is excluded
   (`dividend_units_unreconstructable`). Method check: Yahoo's formula reproduces Yahoo's Adj Close for all 14 tested tickers to
   0.002 bp RMS, so only the dividend units differ. T: annualised return 8.26% (Yahoo) vs 6.66% (rebuilt), difference 159 bp/yr
   (train 195, validation 197, test 66; zero after 2022-04-11). Rolling 60-session difference: mean 35 bp, median 43 bp, max 66 bp,
   74% of windows differ by more than 10 bp. Yield on the traded basis 4.9-7.1% (2009-2022) vs 6.4-9.4% implied by Yahoo.
3. (superseded by section 9) **16 indeterminate tickers** stay flagged `dividend_units_unverified` (status `unverified`, never promoted): CL, DUK, EOG, EWJ,
   EWU, EXC, HON, IJR, VOO (excluded from the universe), WMT, XLB, XLE, XLF, XLK, XLU, XLY; plus 2 `untested_few_dividends`.
4. **Formation-window exclusion:** `src/statarb/selection/windows.py`; a pair is ineligible for a window if either ticker has a spin-off-like
   ex-date inside the (inclusive) formation window.
5. Universe and strategy parameters unchanged.

## 9. Second round of decisions (v2.4)
1. **Look-back convention (approved).** Each trading window uses the preceding 504 sessions even across the previous period; nothing after the
   formation end is read (tested). `selection.formation_window_convention: lookback` is validated; the inside-period variant is removed
   from the pipeline outputs. 32 windows, 30 available (the two early training windows lack 504 sessions of history and stay unavailable).
   Spin-off rule: 250 of 5,250 pair-window slots excluded (4.8%), 50 distinct pairs, all 30 windows affected, no pair permanently excluded.
2. **Stricter dividend-unit assessment** (`src/statarb/data/dividend_units.py`; config `corporate_actions.unit_assessment`).
   *Same-vendor limit: all checks use the same Yahoo files; agreement is internal consistency, not independent validation.*
   M1 round amounts (binomial vs chance rate, Bonferroni over 3 grids); M2 annual-dividend continuity across genuine splits only (not at
   spin-offs, where companies reset dividends); M3 ex-date price drop, diagnostic only. Two methods concordant (a strong M1 counts twice)
   verify; evidence on both sides is a conflict; partial evidence is never promoted.
3. **Results over the 32 tickers with corporate-action entries (31 included + VOO excluded; first-pass status preserved):**
   - verified_scaled (14): AAPL, ABT, COP, EOG, EXC, IBM, KMB, KO, MMM, OXY, PFE, V, VZ, WMT. EOG, EXC and WMT are upgraded from the
     first-pass `unverified`.
   - verified_unscaled_reconstructable (1): T (M1: 53 dividends, 53 of 53 dividends are round cents in traded units (p about 2e-42), 4 of 53 after rescaling (p = 1)).
   - no_dividends_in_adjusted_history (1): USO.
   - unverified_insufficient_evidence (15): CL, DUK, EWJ, EWU, HON, IJR, XLB, XLE, XLF, XLK, XLU, XLY (unchanged from the first pass), plus MA
     and MRK (downgraded: the stricter binomial test cannot confirm what the first-pass hit rate suggested) and C (too few dividends in its
     adjusted history). VOO (excluded from the universe) is also unverified.
   - inconsistent_unreconstructable: none.
   For integer split factors M1 can verify "scaled" but never "unscaled" (cent amounts times an integer are still cents), so integer-split
   tickers can only be verified unscaled through M2.
4. **Disclosures about the assessment.** (a) M3 was demoted from a scoring method to a diagnostic AFTER I saw the results: it leaned
   "unscaled" for XLB, XLE and XLU, yet one external spot check (stockanalysis.com, XLE: 0.71633, 0.71826 and 0.74873 for Mar/Jun/Sep 2025, against
   Yahoo's 0.358, 0.359 and 0.3745, i.e. exactly half) shows Yahoo's XLE dividends are scaled; and M3 leaned "scaled" for T (slope 1.03)
   against the strong round-amount evidence. M3 stays in the segment table. (b) The grid selection was changed to the grid that separates the
   two hypotheses best, after a synthetic test showed that finer grids create chance hits; no real-data class changed. (c) The XLE spot check is
   one ticker and one aggregator; it is not a validation of the other ETFs. T has no external check yet; the 0.52 quarterly amounts in 2021
   should be compared with AT&T's declared dividends.
5. **Signal series.** `prices_adj_close.csv` stays Yahoo as downloaded. `prices_signal_adj_close.csv` equals it for every ticker except T.
   `signal_series_source.csv` labels each ticker and `rebuilt_vs_yahoo_adj_close.csv` holds both T series side by side.
6. **Sensitivity (unverified set of 15 excluded vs included), look-back windows, eligibility and the descriptive correlation screen only:**
   candidate pair-windows 5,250 -> 3,210; eligible 5,000 -> 3,064; passing the |corr| >= 0.5 screen 3,921 -> 2,278 (-41.9%; train -43.3%,
   validation -38.7%, test -41.7%). **Selected pairs and research results do not exist yet** (cointegration tests, selection and backtests belong
   to Phase 3+; statsmodels is not installed here) and are not estimated. A hypothetical table shows how large the distortion would be if
   these tickers' dividends were unscaled (for example XLE +159, XLU +174, XLB +106 bp/yr; DUK -234, EWJ -205 bp/yr). It is arithmetic under a
   stated hypothesis, not evidence; the XLE spot check contradicts it for XLE.
7. **Tests:** 28 in `tests/test_dividend_units.py` (methods, scoring, classification, pipeline, T-like case with both series kept, config,
   sensitivity incl. a no-look-ahead test). Full suite: **246 passed, 0 failed** (config 30, download 12, reconcile 76, clean 27, eda 9,
   corporate actions 54, windows 10, dividend units 28).

## 10. Methodology freeze, independent-source comparison, two-universe configuration (config v2.5)

### 10.1 Freeze and exploratory decisions
The dividend-unit classification (`src/statarb/data/dividend_units.py` and `corporate_actions.unit_assessment`) is **frozen**; its SHA-256 and parameters are in `config/frozen_methodology.json` and enforced by `tests/test_frozen_methodology.py`. Three changes were made while it was being built, after seeing data or synthetic-test results, and are exploratory decisions, not pre-registered:
1. M3 (ex-date price drop) was demoted to diagnostic-only after it gave false "unscaled" leans (XLB, XLE, XLU) and a "scaled" lean for T.
2. The M1 grid is chosen to maximise separation of the two hypotheses, after a T-like synthetic test failed; no real-data class changed.
3. M2 was restricted to genuine splits, after spin-off dividend resets (ABT) looked like unit errors.
No further data-driven change is made. The independent-source thresholds were fixed before any comparison and were not changed after it.

### 10.2 Independent-source comparison (does not change any class)
Sources, URLs and retrieval date (2026-12-01) are in `data/external/independent_dividends.csv`; results in `results/tables/phase2_independent_dividend_{summary,details}.csv`.
| Ticker | Result |
|---|---|
| T | confirms **unscaled** (53/53 informative rows): Yahoo raw equals the AT&T amounts |
| CL | confirms **scaled** (18/18) |
| DUK | **inconclusive_mixed**: 12 of 14 informative rows fit scaled, 0 fit unscaled; the two misses are irregular official amounts (2009-05, 2010-02). Under the pre-registered 0.9 threshold it is not a confirmation |
| EWJ, EWU, IJR | uninformative: retrieved rows lie after the last split, so scaled and unscaled coincide (Yahoo raw equals published amounts) |
| XLB, XLE, XLF, XLK, XLU, XLY | no usable official source retrieved (State Street page lists no amounts; XLSX not reachable from this environment) |
| HON, MA, MRK, C | no official issuer table retrieved |
Nothing is forced into a class where evidence is missing. The frozen classification still labels CL and DUK `unverified_insufficient_evidence`.

### 10.3 Two-universe configuration
`universes:` in the config; membership in `results/tables/phase2_universes.csv`. FDR is applied per universe, never pooled.
- **Primary (conservative)**: 58 tickers, 107 within-group candidate pairs. Classes no_adjustment_applied, verified_scaled, verified_unscaled_reconstructable (T, rebuilt signal series), no_dividends_in_adjusted_history (USO: zero dividends, no spin-off events, only an exactly reconstructable 1:8 reverse split).
- **Expanded (sensitivity)**: 73 tickers, 175 pairs, adding the 15 unverified tickers with flags preserved; 68 pairs exist only in the expanded universe.
Independent confirmation for CL does not move it into the primary universe; that would be a decision for the user.
