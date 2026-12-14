# Phase 4 methodology proposal: trading rules and backtest framework (revision 4)

Status: **PROPOSAL for review. Nothing is approved, implemented or run.** No source, configuration, historical result, manifest or frozen file
was changed to write it. Every rule below is "proposed" and every recommendation is only a recommendation until you approve it; open decisions are listed in
`docs/phase4_open_decisions.md` (IDs D01–D24 with sub-items), data facts in `docs/phase4_data_readiness.md`, what changed in
revisions 2, 3 and 4 in `docs/phase4_revision_changelog.md` (revisions 1, 2 and 3 are kept as backups), and the task list in `docs/phase4_implementation_roadmap.md`.

Naming: `docs/phase1_research_design.md` splits trading work into plan-Phase 4 (signal state machine, sizing, overlap) and plan-Phase 5
(engine, ledger, costs, metrics). This proposal's "Phase 4" covers both (D01).

## 0. Starting position (verified, and kept visible in every Phase 4 output)

1. Phase 3B selected **6 primary and 12 expanded** pair-window observations. Selected pairs exist in **3 primary windows**
   (train-02, train-07, validation-00) and **4 expanded windows** (those three plus train-12), out of 30 available windows.
   The validation period holds 3 of the 18 records (one window); **the test period holds none in either universe.**
2. OOS persistence is weak: **1 of 18** records meets both ADF and KPSS criteria.
3. **No profitability has been demonstrated.** Statistical persistence of a spread is not trading profit.
4. The trading parameters already in `config/config.yaml` (z window 60, entry 2.0, exit 0.5, stop 4.0, max hold 60, 5-session
   cooldown, costs 0.5 + 5 bp per side per leg, borrow 50 bp/yr, the limits in section C) are described there as fixed before
   any backtest. I could not verify that independently. They are the proposed baseline; no new values are chosen here.

Guiding decisions (all proposed): trade the **frozen pool** only (no new selection); a window with no eligible pair is a result, not a gap to fill;
pre-register and hash the Phase 4 configuration, log every run, touch the test period once; label results **descriptive**.
**Phase 4 is baseline-only (D05 Option B, recommended):** one run per universe with the pre-registered commission, slippage (0.5 + 5.0 bp per side per leg), borrow (50 bp/yr, ACT/365) and rules.
No parameter, cost or borrow sweep, no sensitivity analysis and no control experiment is run in Phase 4; nothing is selected or optimised. Those items are **deferred to Phase 6** and
specified only as a future outline in Appendix P6. Phase 4 results therefore make no claim that the economic filters beat random alternatives.

## A. Universe and pair selection

**A1. Tradable set.** For signal date *t* in window *w* and universe *u* the tradable pairs are the rows of
`results/phase3b/candidate_pool.csv` with that `universe` and `window_id`. Orientation is the frozen alphabetical Y|X. Alpha and beta are
the **formation-window** values (Phase 3A `ols_alpha`, `ols_beta`; Phase 3B re-fitted them to RTOL 1e-8 / ATOL 1e-10), with no refit during trading,
as in the OOS diagnostic.

**A2. Rolling historical information only.** Window *w* uses the 504 sessions strictly before its first trading session. Phase 4 adds
provenance gates: `formation_end < trading_start` for every window, the pool file hash equals the recorded Phase 3B manifest hash, and no
input changes during a run (same `provenance.check` mechanism as the OOS stage).

**A3. Preventing future information.** Signals at close *t* use data through *t* only (property test: truncating all data after *t* leaves
every decision up to *t* unchanged); pool membership is fixed before the window starts; spread history before the first trading session uses
the formation parameters (B2); the engine receives price views truncated at the decision date and reads *t+1* prices only in the fill step.

**A4. Windows without selected pairs (all 10 test windows, and 26 of the 30 windows overall).** Baseline: no positions, zero return,
reported as "no signal supply". Relaxing filters or trading unfiltered FDR candidates would change the research question; it is allowed only
as a separately labelled exploratory study with its own pre-registration, never merged into the confirmatory tables (D03).

**A5. Primary vs expanded.** Two independent accounts, ledgers and report sets; never pooled (primary is a near-subset of expanded). A comparison
table states the overlap (13 unique pair-windows).

## B. Signal generation

| Element | Alternatives | Proposed baseline | Reason |
|---|---|---|---|
| Spread | static formation α, β; rolling OLS (126 d); Kalman | **static formation α, β** | same as Phase 3B / OOS; rolling OLS is a documented alternative, with any sensitivity run deferred to Phase 6 |
| Standardisation | rolling 60; fixed formation μ, σ; 3 × half-life window (clipped 20–120) | **rolling 60** (config) | adapts to level shifts; the formation half-lives are 7.5–14.6 sessions |
| Entry / exit / stop / time stop | grids in config `experiments` (Phase 6) | **\|z\| ≥ 2.0 / ≤ 0.5 / ≥ 4.0 / maximum holding 60 sessions as defined in B3**, 5-session cooldown after a stop | pre-registered; grids are not run in Phase 4 |
| Direction | long and short spread | both (config) | z ≤ −2: buy Y, sell β·X; z ≥ +2: the reverse |
| Neutrality | dollar-neutral; ratio-neutral | **ratio-neutral** (X notional = β × Y notional), hedge frozen at entry, no mid-trade rebalance | consistent with the log spread; net exposure ≠ 0 when β ≠ 1 |

### B1. z-score definition (D07)

Let τ₀ be the first session of the trading window and Δ the 504 formation sessions τ₀−504 … τ₀−1. For **every** session u in Δ ∪ window
define s_u = ln Y_u − α − β ln X_u, with (α, β) estimated from Δ only. For a decision at the close of session *t* ≥ τ₀:

z_t = (s_t − m_t) / sd_t,  m_t = mean(s_{t−59}, …, s_t),  sd_t = sample standard deviation (ddof = 1) of the same 60 values.

The window of 60 **includes** s_t. Missing or non-finite values anywhere in the 60 make z_t undefined (no forward fill).

### B2. Initialisation from the formation window

Worked example (train-02, calendar positions from `data/processed/prices_close.csv`): τ₀ = 2011-01-03; Δ = 2009-01-02 … 2010-12-31;
the "last 59 formation observations" are the sessions **2010-10-08 … 2010-12-31**.

| Decision date *t* | 60 values used | Formation values | Trading values |
|---|---|---|---|
| τ₀ (2011-01-03), first possible signal | s from 2010-10-08 … 2011-01-03 | 59 | 1 |
| τ₀ + k, k = 1…58 | 59 − k formation + (k + 1) trading | 59 − k | k + 1 |
| τ₀ + 59 (2011-03-29) | all trading-window values | 0 | 60 |

**First valid z and the τ₀+59 date (D07).** Because s_u is defined on the formation sessions too, a full 60-value window exists at the close of **τ₀** (59 formation values plus the first trading value), so the **first valid z-score is at τ₀** and the first possible entry fill is τ₀+1. **τ₀+59 is not the start of trading**: it is the first decision date whose 60 values are **all trading-window values** (it includes τ₀; no formation value remains). Any statement of the form "start at τ₀+59" refers only to the non-recommended alternative (b) below.

Causality, confirmed by construction: (i) every s_u with u ≤ t depends on prices up to u and on (α, β), which depend only on sessions ≤ τ₀−1 < t;
(ii) no value dated after t enters m_t or sd_t; (iii) the first decision is at the close of τ₀, never earlier than the window. Properties that
need stating: the 59 formation values are **in-sample residuals** (fitted to the whole 504-session window, hence not drawn from the same
distribution as out-of-sample spread values), so z-scores in the first ~59 sessions are less comparable to later ones; this is a documented limitation,
not corrected. Alternatives (documentation only; neither is proposed): (b) allow no signals before τ₀+59 (loses 59 of 126 sessions, 47% of an already thin window); (c) fixed formation μ, σ for the whole window.
Recommendation unchanged (formation warm-up); decision D07.

**Window change for a pair.** When a pair is selected in two consecutive windows, the new window's (α, β) apply to *new* entries only, and
the rolling series is **recomputed** with the new parameters over the preceding 59 sessions (not stitched to the old definition). A position already open keeps its
entry-time parameters and its spread series until exit (C3).

### B3. Holding age, time stop and maximum holding (D08): one convention

Sessions are numbered by their position in the SPY-calendar panel; s(t) is the session number of date *t*.

- **Age zero** is the **entry fill session** *e* (the close at which the position is opened). age(t) = s(t) − s(e). The entry session is age 0 and is **not** counted in the 60.
- **Elapsed sessions after entry** are ages 1, 2, 3, …; each is one close-to-close interval of the position.
- **`max_holding = 60` means:** the exit **fill** happens no later than **age 60** (session *e* + 60). A time-stop **signal** is generated at the close of **age 59** (session *e* + 59) if the position is still open and no other exit is already pending; the fill is at the close of age 60.
  The position is therefore on the books at the closes of ages 0 … 59 (60 closes) and earns exactly 60 close-to-close intervals. The alternative reading (signal at age 60, fill at age 61, 61 intervals) is **not** proposed.
  **Scope of the age-60 bound (orphan legs).** The bound applies to the **intended pair exit** (the order that closes both legs). If one leg cannot be filled at that close it becomes an orphan leg (D5) and may be filled later, at an age above 60; that later fill is not a breach of B3. Borrow (D3) and dividend accounting (D4) use each leg's **own actual exit fill**, not the pair's intended exit.
- **Other exits** (target, stop, flatten) signalled at the close of ages 0 … 59 fill at ages 1 … 60 under the same next-close rule (a signal can be raised at the close of the entry fill session itself). Reason codes when several conditions hold at the same close (all fill at the same next close; attribution only):
  `forced_spinoff` > `period_flatten` > `stop` > `target` > `time_stop`.
- **Next close outside the permitted period.** Exits are not blocked by window boundaries. If *e* + 60 would fall after the last session of the period, the period flatten (C5) supersedes: signal at the close of period_last − 1, fill at period_last, age < 60, reason `period_flatten`. If *e* + 60 equals period_last the two coincide and the reason is `period_flatten`. A scheduled spin-off exit (D4) supersedes in the same way. Because flatten always precedes data end, a time-stop never needs a close that does not exist.
- **Window changes** do not reset or alter age; cooldown after a stop (5 sessions) is counted in sessions from the stop's exit fill.

Worked example (session numbers; period_last = 200 unless stated):

| Case | Session numbers | Result |
|---|---|---|
| Time stop | entry signal at close of 100; entry fill 101 (age 0); 102 = age 1; …; 160 = age 59 | time-stop signal at close of 160, exit fill at close of **161** (age 60); closes held 101 … 160 = 60 |
| Stop before time stop | stop condition true at close of 120 (age 19) | exit fill 121 (age 20), reason `stop` |
| Period end supersedes | period_last = 150; entry fill 101 | flatten signal at close of 149, fill 150 (age 49), reason `period_flatten`; no time stop |
| Entry at the allowed boundary | period_last = 150; entry signal 148, fill 149 (age 0 ≤ period_last − 1) | flatten signal at close of 149, fill 150 (age 1), costs charged both ways |
| Entry too late | period_last = 150; entry signal 149 | would fill 150 = period_last: not allowed, signal lapses (`fill_after_last_entry_day`) |

The same convention is used by the signal state machine (roadmap T3), the Phase 4 configuration proposal (`signal.max_holding_days: 60` is recorded as "maximum exit-fill age 60 sessions; time-stop signal age 59" when the configuration is written, after approval) and the acceptance tests (boundary tests at ages 58, 59, 60 and 61; window-change independence; flatten supersession; cooldown counting).

## C. Portfolio construction: one continuous chronological account (D12, D10, D11)

### C1. Account structure

One account **per universe**, run once through time over the SPY calendar from the first session of the first available window (2011-01-03)
to 2025-12-31. Windows only decide *which pairs may be entered*; they do not create separate portfolios. Equity and cash carry from session to
session. Open positions are never reset at a window boundary. Period boundaries flatten positions (C5) but the account, and its equity, continue
(D12a: the alternative is to restart at 1,000,000 each period; continuity is recommended because `sizing_base: current_equity` and a single `initial_capital`
are configured). Per-period results are slices of the continuous daily series; each slice is labelled with its role (C6).

### C2. Daily event order (all at the close of session *t*)

1. Cash events dated *t*: dividends for positions held at the close of *t−1* (D4); an open position across a spin-off-like ex-date is a hard error.
2. Fills for orders generated at the close of *t−1*: exits first, then entries (D9). Both legs of one order must have prices (D15).
3. Costs of those fills; borrow accrued for the interval *t−1 → t* (section D).
4. Mark to market at Close_t: equity E_t, gross G_t, net N_t (C4).
5. Update spreads and z-scores for every pair that is in the active window's pool **or** held.
6. Generate orders for fill at *t+1*: (a) exits for held positions: target, stop, time stop, scheduled forced exit, period flatten; (b) entries by selection rank, each checked pro-forma (C4); **proposed D15e (AWAITING USER APPROVAL): no entry order is generated for any pair while any orphan leg or stale mark exists in the account (D5)**.

### C3. Positions that outlive their window

| Item | Rule (proposed) |
|---|---|
| Ownership | A position belongs to the window in which it was **entered** and keeps that window's (α, β), its spread series and its rolling statistics until it exits |
| Exits | Exit rules (target, stop, time stop, forced, flatten) apply regardless of the current window; being deselected changes nothing (`run_to_exit`, config) |
| Clock | Holding age is defined in B3 (age 0 = entry fill session; exit fill no later than age 60); it does not reset at window boundaries |
| Capacity | A held position consumes its slot, gross, net and ticker allowance in every later window until its exit fill (`deselected_position_blocks_capacity`) |
| New entries in the next window | Only pairs in the **new** window's pool; checked pro-forma against *all* open positions, whatever window they came from |
| Ticker conflict | If a candidate shares a ticker with any open position (`max_pairs_per_ticker: 1`) → entry **skipped**, reason `ticker_in_use_by_open_position`; the open position is never closed to make room |
| Same pair re-selected while held | The held position continues unchanged; no second entry (`already_held`); after its exit, new entries use the new window's parameters |
| Same pair after a stop | Cooldown (5 sessions) is keyed on `pair_id` and survives window changes |
| Limits | G_t, N_t, single-name and slot counts are computed on the whole book |

**On the frozen pool this machinery is exercised only partly.** The four windows with pairs are separated by 505, 505 and 376 sessions
(end of one to start of the next). A position lasts at most 60 sessions after its entry fill (B3), so no position can reach another window with pairs; carried positions
only run into windows with empty pools. Ticker-conflict and shared-capacity logic is therefore implemented and tested on synthetic data and is
not expected to bind in the real run. This is stated in every report.

### C4. Exposure definitions and limit checks (D10, D11)

Quantities are shares q_i (signed: long > 0, short < 0) in the units of the split-adjusted `Close` panel.

- Equity: E_t = cash_t + Σ_i q_i · Close_{i,t}  (short proceeds are in cash, so shorts enter with negative market value).
- Gross: G_t = Σ_i |q_i · Close_{i,t}| / E_t.  Net: N_t = Σ_i q_i · Close_{i,t} / E_t  (portfolio-level, summed over **all** legs of **all** pairs; the net of
  one ratio-neutral pair is (1 − β)/(1 + β) × its gross for the long-spread direction and the negative of that for the short-spread direction).
- Single-name gross for ticker *k*: Σ over positions of |q · Close| in *k*, divided by E_t.
- Pair sizing at signal date *t*: gross target w · E_t with w = 10% (`max_gross_per_pair_fraction`); Y leg target w·E_t/(1+β), X leg target β × Y target;
  shares are rounded **down** to whole traded shares using the signal-date reconstructed traded close (D14a), so quantities are fixed before the fill price is known. **The limit checks below use these rounded quantities, not the unrounded targets**; the realised ratio of X to Y notional (and its deviation from β) is reported for every trade.
  Positions below `min_trade_notional` (1,000) are not opened.
- **Pro-forma check at signal date *t*** (all at Close_t): existing positions, entries accepted earlier on the same date, and positions with a pending exit (still held until their exit fill)
  plus the candidate must satisfy G ≤ 100%, |N| ≤ 10%, single-name ≤ 10%, ≤ 10 pairs, ≤ 1 pair per ticker. Fail → entry skipped (no scaling), reason logged. **Entries while an orphan or stale mark exists (proposed D15e, AWAITING USER APPROVAL):** stale-marked values are not reliable inputs to equity, sizing or these limits (position size is 10% of E_t, so a misstated E_t also changes every other trade's size and realised P&L), so **no new entry is made for any pair while any orphan leg or stale mark exists in the account**; skipped entries are logged with reason `entries_suspended_orphan`. Exits, dividend accounting, borrow accrual and the leg retry continue (D5). Entry suspension is lifted at the first close at which no orphan leg and no stale mark remains. If you do not approve D15e, the alternative is the Revision 3 rule (entries allowed, with stale-marked exposure counted in the checks), which carries the sizing and gating distortion just described.
  Limits gate **entries only**;
  later price moves may push exposures above the caps without forcing exits, and the maximum realised exceedance is reported.
- Observations: with a 10% pair gross, a single pair's X leg is β/(1+β) × 10% < 10%, so the single-name cap cannot bind for one pair; with
  `max_pairs_per_ticker: 1` it is redundant here. On the frozen pool ≤ 4 (primary) / ≤ 8 (expanded) pairs are eligible in the busiest window, so the
  gross cap (100%) and the slot limit (10) never bind either; the **net** cap can bind only when several high-β pairs point the same way.
- No margin or financing model: cash may fall below zero only if drift pushes exposures beyond caps; this is logged, not modelled.

### C5. Period boundaries and flattening

Periods: train to 2017-12-31 (last session 2017-12-29), validation to 2020-12-31, test to 2025-12-31 (last data date).

- All positions are flat at the **close of the last session of the period**: an exit order is generated at the close of the previous session and filled at the last session's close (same lag-1 rule). Reason code `period_flatten`.
- No entry may be filled after the period's second-to-last session (`entry fill ≤ period_last − 1`); a one-session round trip created by this rule is allowed, counted and costed. No minimum holding time is proposed (a new rule would be a new decision).
- Equity carries over (C1); positions never do. If flatten cannot be executed because a price is missing, the run stops (D15).
- **Spin-off-like ex-dates (precise timing).** Source: the frozen Phase 2 forced-exit schedule (`results/tables/phase2_forced_exit_schedule.csv`, produced by `forced_exit_schedule` with `flatten_lead_days = 1`; 17 rows, all verified read-only to have ex-date minus signal = 2 sessions and ex-date minus flat = 1 session), read as an input and not recomputed or edited. Sessions are counted on the SPY calendar; let X be the ex-date session.

  | Item | Rule |
  |---|---|
  | Exit **signal** | at the close of session **X − 2** |
  | Exit **fill** (flat) | at the close of session **X − 1** (next-close rule); no position remains open on X |
  | **Entry-fill blackout** | no entry fill at the closes of X − 5 … X − 1 (5 sessions); an entry signal whose next close falls in that range lapses |
  | **Ex-date entry fill** | an entry fill at the close of X itself is allowed (no exposure to the event; the entitlement rule e < ex gives it no dividend either) |
  | **Trigger** | the ex-date of **either leg's ticker** triggers the exit of the whole pair |
  | Reason | `forced_spinoff` (highest precedence in B3); logged separately for all 17 scheduled exits |

  "Flat at the prior close" means the **fill** is at the close of X − 1, i.e. the signal is at X − 2; generating the signal at X − 1 would fill on the ex-date and cross the event, and must fail the acceptance test (F.10). If the fill price of a leg is missing at X − 1, D5 applies (hard stop).

### C6. Roles and evaluation span

Each session carries `period_role` ∈ {in_sample_dev (train), validation, test}. The evaluation span of a period is the set of sessions in its **available** windows
(train: 1,761 sessions from 2011-01-03; validation 756; test 1,255); sessions before the first available window are reported as unavailable. Idle sessions are in the span with zero return.

### C7. Returns and capital efficiency (D11)

- **Equity return** (headline): r_t = E_t / E_{t−1} − 1, after costs, borrow and dividends; idle sessions contribute 0. All headline metrics (annualised return, volatility, Sharpe, Sortino, drawdown, Calmar) use r_t.
- **Capital-efficiency diagnostics** (never headline, never compared with SPY): (i) average gross Ḡ = mean of G_t over all sessions and over sessions with G_{t−1} > 0; (ii) fraction of sessions invested;
  (iii) P&L per unit of deployed gross: R_G = Σ_t PnL_t / Σ_t (G_{t−1} · E_{t−1}), i.e. net P&L per dollar-session of gross exposure, and 252 × R_G as an annualised figure. R_G removes idle-capital dilution, but idle capital has an opportunity cost and
  cannot be redeployed by this strategy, so R_G is **not** an achievable return; it is shown only to separate "how much capital worked" from "how well it worked".
- Per-trade returns: trade P&L / initial pair gross (long leg + short leg) at entry fill.

## D. Execution, costs and corporate actions

### D1. Timing (D09)

- Signal at the close of *t* (data through *t*), order filled at the **close of *t+1*** at the reference close; exits and entries alike.
- **First eligible entry signal:** the close of the window's first trading session τ₀ (fill τ₀+1). Signals dated before τ₀ are not allowed even though formation data exist (conservative; the pool belongs to its window).
- **Final eligible entry signal:** the close of the session *before* the window's last session, i.e. entry fill ≤ window's last session and ≤ period_last − 1 (C5). Example: train-02's last session is 2011-07-01; a signal on 2011-06-30 may fill on 2011-07-01; a signal dated 2011-07-01
  would fill on 2011-07-05, outside the window, so it **lapses** (logged `fill_outside_window`; no fill, no carry-over, no retry).
- Exits are never blocked by window boundaries: an exit signalled on the last session of a window fills on the next session (inside the next window or period interior). Exits are blocked only by missing prices (D15). Period-end flatten is C5.
- Stops fill at the next close, not at the trigger level: realised loss can exceed the z = 4 level (gap risk is reported).
- Exit timing for a time-stop follows B3 (signal at age 59, fill at age 60). Next-session open and lag-2 fills are **not run in Phase 4** (D05 Option B); they are Phase 6 candidates (Appendix P6).

### D2. Transaction costs: baseline only in Phase 4 (D13, D05 Option B)

Costs are cash charges booked per leg per fill: cost = (c_comm + c_slip) / 10,000 × |fill notional|, debited separately from the price, so that price P&L, dividends, commission, slippage and borrow are separate ledger lines that sum exactly to the change in equity.

- **Phase 4 uses exactly one cost configuration:** c_comm = 0.5 bp and c_slip = 5.0 bp, i.e. 5.5 bp per side per leg (config `costs.commission_bps_per_side`, `costs.slippage_bps_per_side`); a full round trip costs 11 bp of pair gross. Borrow is in D3.
- **No cost scenario, slippage grid or borrow grid is run in Phase 4.** The config's `costs.scenarios_bps_per_side` grid is not used until Phase 6; the meaning of that grid is ambiguous in the config (see Appendix P6.2) and is not resolved here.
- **Gross versus net** is the line-item decomposition inside the baseline run: gross P&L = price P&L + dividends; net P&L = gross − commission − slippage − borrow. It is exact as an accounting split. A zero-cost re-run would differ slightly because costs change equity and therefore later position sizes; such re-runs are scenarios and are deferred to Phase 6, as is a break-even-cost analysis.
- Participation (trade notional / median 20-session dollar volume from `volume.csv` × Close) is reported as a diagnostic; it does not alter fills.

### D3. Borrow accrual (D13)

**Baseline (pre-registered, assumption flagged):** borrow is charged on the **short leg of every position** at 50 bp per year, ACT/365, on the previous close's short market value; no other rate is introduced, and no sweep is run in Phase 4.

charge_t = |short market value at close_{t−1}| × 0.005 × (calendar days from session t−1 to session t) / 365, debited at the close of session t.

- **Start:** the position becomes short at the **entry fill close** *e*. Nothing is charged at *e* itself and nothing before it: no borrow is charged before the position exists. The first charge is at the next session *e*+1, covering the calendar days from *e* to *e*+1.
- **Stop:** the position (or, for an orphan leg, **that leg**) is closed at its **own actual exit fill close** *x*; a leg that stays open as an orphan keeps accruing until its own fill.
  For a pair exited normally the stop is at the exit fill close *x*. The last charge is at that leg's *x* and covers *x*−1 → *x* using the market value at the close of *x*−1 (shares held overnight until *x*). Nothing is charged after *x*.
- **Weekends and holidays:** the day count is the actual calendar-day difference between consecutive sessions, so a Friday → Monday step counts 3 days, charged on Friday's close market value; a holiday gap counts its real length.
- **Consistency:** the same rule applies to every short leg (Y or X, depending on the spread direction), in both universes and in all windows. No rebate on the short proceeds, no credit interest on idle cash (config 0%), no hard-to-borrow premium, no recall risk, no borrow on long legs.
- **Worked example (illustrative numbers, rate 0.5% p.a.):** short 1,000 shares of a stock, entry fill at Thursday's close ($100); Friday close $101; exit fill at Monday's close ($99).

| Session | Event | Charge |
|---|---|---|
| Thursday (entry fill) | position opened; **no charge** | 0 |
| Friday | interval Thu → Fri = 1 day on Thursday's market value 100,000 | 100,000 × 0.005 × 1 / 365 = **1.3699** |
| Monday (exit fill) | interval Fri → Mon = 3 days on Friday's market value 101,000 | 101,000 × 0.005 × 3 / 365 = **4.1507** |
| after Monday | position closed; **no charge** | 0 |
| Total | | **5.5205** |

  If the entry fill were on Friday and the exit on Monday there would be a single charge at Monday: 101,000 × 0.005 × 3 / 365 = 4.1507.
- Day-count alternatives (ACT/360 raises the effective rate by 365/360, about 1.4%; 252 trading days under-accrues weekends) are **not proposed** for Phase 4; ACT/365 is recommended (D13) and awaits your approval.

### D4. Dividends, splits and reconstructed traded prices (D14)

- **Entitlement** (rule already implemented in `reconcile.py`): a position held at the close of *d−1* owns the dividend with ex-date *d*. Entitlement is evaluated **per leg with that leg's own entry fill close *e* and its own actual exit fill close *x*** (equal to the pair's for a normal exit; later for an orphan leg): dividends with **e < ex ≤ x** are received by a long and **owed by a short**, including those with ex-dates during an orphan period. A position opened on the ex-date earns and owes nothing.
- **Timing:** the data contain ex-dates only; payment dates are not available. Cash is booked **on the ex-date**. With 0% interest on cash this timing has no P&L effect except through the equity path (equity is slightly different between ex- and pay-date); this is an assumption, not a measurement. Taxes, withholding, dividends-in-lieu tax differences and special-dividend handling beyond the existing yield flag are not modelled.
- **Units:** the panel `Close`, `Dividends` and share quantities are all in **today's (split-adjusted) share units**; no second split adjustment is applied (it would double count). Equity is continuous across splits automatically.
- **Whole shares and reconstructed traded price:** real orders are in traded shares. `traded_close = Close × F` (F = product of later split factors, from `reconstruct_traded_close`) sets the share granularity: n_traded = floor(target / traded_close_t), and q = n_traded × F in panel units.
  `traded_close` is used **only** for that granularity. It is **not** the P&L marking series and **not** the execution price: marking and fills use the panel `Close`. The rounded quantity, however, determines the actual position size, so rounding **does** affect exposure and therefore P&L (by at most one traded share per leg, small at $100k a leg but not zero).
  Reliability is `exact_split_only` for genuine splits and `estimated_spinoff` if a later spin-off-like factor exists (COP before 2012-05-01 and KMB before 2014-11-03 are in this class for the windows concerned); in that case `traded_close` is an **estimate** (`rel_error_bound`), so the granularity inherits that uncertainty. Every trade whose rounding used an estimated price is flagged in the trade table and the report; the flag is never dropped.
  **Actual rounded quantities, not unrounded targets, are what the exposure limits are checked against** (C4). Option A (Phase 1 doc): integer shares in panel units. Recommendation B (traded units; matches `corporate_actions.traded_price: reconstructed`) (D14a).
- **Spin-offs:** positions are flat before the ex-date (C5); `ledger_position_pnl` raises if a position spans one.
- **Dividend-unit status** (`results/tables/phase2_dividend_units_status.csv`): seven tickers that appear in selected pairs have `dividend_units_status = unverified` (IJR, XLK, XLY, XLU, EWU, CL, WMT); MA's frozen assessment is `unverified_insufficient_evidence` although its status column reads `verified_scaled`. Their cash dividends rest on Yahoo values the frozen classifier could not confirm on its own (CL and WMT are in the primary universe through the independent-verdict / assessment rules). The classifier and its table are read-only inputs and are not changed by Phase 4.
- **What the 5 bp reconciliation can and cannot establish (limitation, D14).** It compares a dividend-reinvestment ledger built from Yahoo `Close` and Yahoo `Dividends` with Yahoo `Adj Close`. It is an **internal consistency check** between the project's vendor-derived price and dividend data and the adjustment convention. It is **not independent verification** that Yahoo's dividend amounts, ex-dates or units are economically correct: two vendor-derived series can agree while sharing the same underlying error (for example a wrong dividend amount used consistently in the `Dividends` column and in the back-adjustment). A successful reconciliation therefore does **not** prove that the dividend entitlement or amount is correct. The independent comparison with issuer records in `data/external/` covers only a subset of tickers.
- **Exact scope of the 5 bp tolerance** (retained unchanged; `reconcile_tolerance_bps`, applied by `reconcile_position`):
  - *What it tests:* for **one leg of one trade**, 10⁴ × (P&L of a ledger that reinvests dividends the way the adjusted series does − total-return P&L from `Adj Close`) / |entry notional| must be ≤ 5. It tests **data consistency** (Close, Dividends, Adj Close, splits) between that leg's own entry fill and its own actual exit fill dates (for an orphan leg, the later leg exit), using the ticker's fitted adjustment convention (`prev_close` for all 22 selected tickers).
  - *What it does not test:* the cash-dividend ledger versus the total-return gap (a reported **convention** gap, no tolerance); pair-level or portfolio P&L; commissions, slippage, borrow; or whole-share rounding (both sides use the same shares); and not equity-level identities.
  - *How it is used:* a post-run audit of every leg of every closed trade (and, in an incomplete run, of every leg that was open, up to its last processed session), not a live constraint. A failure means the data or the engine are inconsistent for that trade; proposed handling: the trade is flagged, the run status is `reconciliation_failed`, and results are not published as final until you review (D14b). Separately, the engine must satisfy an exact accounting identity (Σ price P&L + dividends − costs − borrow = ΔE, to floating-point precision), tested on synthetic panels; the 5 bp tolerance is never used to excuse an accounting error.
- **Required reporting of unverified-dividend exposure (D14d, proposed, AWAITING USER APPROVAL).** The flagged set is read from the frozen table `results/tables/phase2_dividend_units_status.csv`: tickers whose `dividend_units_status` is `unverified` or whose `dividend_units_assessment` is `unverified_insufficient_evidence` (currently IJR, XLK, XLY, XLU, EWU, CL, WMT and MA; the table is not edited). Reporting is **leg-level**, using each leg's own entry fill *e_leg* and own actual exit fill *x_leg*:
  - For every leg in a flagged ticker with at least one ex-date with *e_leg* < ex ≤ *x_leg*, the trade table records the ticker, leg direction, *e_leg*, *x_leg*, the ex-dates, and the **dividend cash received or owed as a separate line**, with its share of the trade's net P&L.
  - For a pair that exited normally *x_leg* equals the pair's exit fill. For an **orphan leg** the dividends with ex-dates between the pair's intended exit and the leg's real exit fill (the **orphan period**) are reported in their own line ("of which during orphan period"), and are never dropped by a trade-level definition.
  - **Open legs in incomplete runs** (an unresolved orphan, or a hard stop with a position open) are reported too: their accrued dividends up to the last processed session, marked "open leg, run incomplete", in the diagnostics.
  - The final report shows, per universe and period role, total dividends on flagged legs **separately** from all other dividends and states beside the headline P&L: "includes dividends on tickers whose dividend units/amounts are not independently verified". These dividends are never relabelled as verified, and the report may not present reconciliation success as verification.
  - Recommendation (audit): leg-level scope as above. Not approved until you say so.

### D5. Missing prices, unavailable prices, forced exits, period ends and orphan legs (D15)

The processed panel has **0 missing cells and 0 forward-filled cells** (4,276 sessions × 73 tickers), so none of the rules below is triggered by the real data. They are specified so that a missing price can never be filled silently, and they are **synthetic-test cases only**.
Nothing is forward-filled in any signal or fill. Both legs are never assumed to be closable together.

| Case | Rule (proposed) |
|---|---|
| Price missing at signal date, either leg | z undefined: **no entry**; for held positions no price-based exit signal is formed that day; time-stop, forced-exit and flatten signals are calendar-based and still issued. Counted as `signal_unavailable`. |
| Entry fill: price missing for one or both legs | The whole entry is **cancelled** (never one leg); logged `entry_fill_unavailable`; no automatic retry (a new signal is needed). |
| Exit fill: price missing for one or both legs | Legs are filled **independently**. A leg with a price is closed; a leg without remains open as an **orphan leg** (definition below) and is retried at each following session's close; it must be filled before the K-th consecutive missing session (D5, D15b). Proposed D15e: entries suspended meanwhile. |
| Mark day with a missing price on a held leg | The leg is carried at its last available close as an explicit **stale mark** (flagged and counted). After **K = 3** consecutive sessions without a price the run **halts** (D15b; see below). Reaching K never resolves or liquidates anything. |
| Forced spin-off exit, a leg without price at the flatten close | **Hard stop** (fail closed): holding across the ex-date is not computable. The run is incomplete. |
| Period-end flatten, a leg without price on the last session | **Hard stop** (fail closed): "nothing carried across periods" cannot be honoured and the position cannot be valued; alternative (not recommended): record an `unflattened_at_period_end` terminal mark (D15c). The run is incomplete. |
| Prices after *t* unavailable (end of data) | Signals never read them. A fill needing a non-existent next close cannot occur: no entry signal is issued on the last session, and open positions must have been flattened by the period-end rule (the test period ends on the last data date, 2025-12-31, so its flatten signal is dated 2025-12-30). If data ended earlier than the period end → hard stop. |
| Insufficient spread history (fewer than 60 valid values) at a decision date | Pair untradable that session, counted; cannot occur for the frozen pool (504 formation observations verified), tested synthetically. |

**Orphan legs: definition and rules (D15a, D15b, D15d, D15e).**
- An **orphan leg** is a leg that remains open after its pair's exit was due. It is an **unhedged residual exposure**: the pair's spread hedge no longer exists and the position is a directional bet on one stock or ETF.
- Recording orphan legs is retained as a **diagnostic capability** (so that an investigation can see what happened).
- Its **stale mark is not a reliable executable price**: it is the last available close, carries no liquidity or executability claim, and is used only to show interim equity and exposure in diagnostics.
- While orphaned the leg **still earns or owes dividends** (entitlement per leg with the leg's own exit fill, D4), **still accrues borrow** if short (D3, until that leg's own exit fill), and its exposure is reported. Under the Revision 3 rule it was also counted in gross, net, single-name and slot checks of new entries; under **proposed D15e (AWAITING USER APPROVAL)** no new entry is made at all while it exists (C4).
- It must **never be used to generate a signal**: no z-score, entry or exit decision for that pair uses the stale mark; the pair is excluded from signal generation while an orphan exists, and only the retry at the first real close acts.
- **Account-wide entry suspension (proposed D15e, AWAITING USER APPROVAL; audit recommendation: yes).** While any orphan leg or stale mark exists, no new entry is made for any pair; each skipped entry is logged with reason `entries_suspended_orphan`. Exits, dividend accounting, borrow accrual and the per-session retry of the orphan leg **continue**. Suspension ends at the first close with no orphan leg and no stale mark.
- **Resolution before K (D15b).** An orphan must be closed at a real fill **before the K-th consecutive missing session**; with K = 3 this means before the third consecutive missing session, i.e. after **at most 2** stale-marked closes. On the third consecutive missing session the run halts.
- **K = 3 consecutive missing sessions** is kept. Reaching K halts the run with an incomplete status; it does **not** resolve, liquidate, re-price or write off the position.

**Run status and publication rules (proposed).**

| Status | Condition | Publication |
|---|---|---|
| `completed` | no orphan leg, no stale mark, no hard stop | normal final publication (staged, verified) |
| `completed_with_resolved_orphan_events` | every orphan leg was closed at a real fill before the K-th consecutive missing session (at most 2 stale marks) | **D15d, AWAITING USER APPROVAL.** Audit recommendation: **no headline final publication**; the class exists for synthetic tests, and any real run reaching it is non-final and reviewed by you. Alternative (not recommended): final publication with the path-dependent metrics of the table below **suppressed**, not merely flagged, with the events listed beside every metric |
| `incomplete_unresolved_orphan` | any orphan exposure unresolved at the end of the run or when the run halts (K reached, data end, period end) | **No successful final publication and no normal completed/final status.** Diagnostic output may be retained, clearly marked incomplete (status file and banner in every table), in a location separate from final results (path with the output layout, D23). No P&L or metric from it may be presented as a completed or reliable backtest result |
| `reconciliation_failed` | a leg breaches the 5 bp audit (D14b, proposed) | not published as final until you review |
| `halted_incomplete` | any other hard stop above (forced exit or period end without price, data ended early) | same as `incomplete_unresolved_orphan` |

A stale-marked P&L is never reported as a completed, reliable result.

**Metrics after resolved orphan events (F3; applies to any publication of such a run, including diagnostics).** The orphan trade's **realised** P&L (entry fill to real exit fill, with dividends, borrow and costs) is valid. The **interim daily valuation** is not: the unobserved price move over the stale days lands in one daily return on the day the leg closes, and equity-based position sizes during the stale span are misstated.

| Metrics | Status | Treatment |
|---|---|---|
| Period-end equity, total return, annualised return | valid | reported, with the events listed |
| Realised P&L of the orphan trade itself; its costs, borrow and dividends | valid | reported |
| Daily returns r_t on the affected sessions, volatility, **Sharpe, Sortino** | **unreliable** | suppressed (or labelled "unreliable: stale-marked interim path" if shown in diagnostics) |
| **Maximum drawdown, Calmar** | **unreliable** (path-dependent) | same |
| **Daily beta regressions** (E1 item 4), **ex-post and causal hedged returns** (E1 item 5), **bootstrap or resampling results** (E3) | **unreliable** (built from daily returns) | same |
| **Exposure statistics**: average and peak gross G_t and net N_t, invested fraction, R_G (C7) | **unreliable for the affected sessions** | affected sessions flagged and excluded from any exposure statistic, or the statistic is labelled |
| Realised P&L and trade counts of **other** trades entered during a stale span | **affected** unless D15e is approved (sizing used a misstated E_t) | reported only with the events listed; under D15e no such entries exist |

Exact label text on every affected table: "Contains stale-marked interim valuation (orphan event); path-dependent metrics are unreliable." For an `incomplete_*` run all metrics are diagnostics only.

## E. Performance evaluation

Per universe, per period role, per window, per pair and per trade, for the **single baseline configuration** (gross and net as the line-item split of D2); all with counts of trades, active windows and sessions. After any orphan event the reliability table in D5 decides which of these metrics may be shown. No sensitivity or scenario results are produced in Phase 4.

| Metric | Definition / convention |
|---|---|
| Annualised return, volatility, Sharpe, Sortino, max drawdown, Calmar | on equity returns r_t over the evaluation span (C6); 252 sessions; risk-free 0 (config); Sortino MAR 0. Sharpe and Sortino are shown with the trade and cluster counts and marked "not meaningful" below 30 trades or 10 independent clusters (D18) |
| Win rate, profit factor, average holding period, exit-reason mix | per trade, with stops, time stops, forced and flatten exits counted |
| Turnover | traded notional / average equity, annualised |
| Costs | commission, slippage, borrow separately; gross vs net as the line-item split of the baseline run (break-even cost analysis is deferred to Phase 6) |
| Exposure and efficiency | average and peak G_t, N_t; fraction of invested sessions; R_G (C7); share of windows with zero eligible pairs |

### E1. Benchmarks and market-neutral calculations (D17)

Let r_t be the account's equity return and m_t the SPY total return, both simple daily returns (`Adj Close` pct change).

1. **SPY buy-and-hold** (config): from the first span session, total return. A reference only: the strategy is long/short.
2. **Equal-weight universe, buy-and-hold** (config type `equal_weight_buy_and_hold`): weights 1/N over the universe's tickers with a valid price on the first span session, no rebalancing, dividends reinvested via `Adj Close`. Drift makes it concentrate in winners; stated.
3. **Cash:** 0 return.
4. **Strategy beta to SPY:** OLS r_t = a + b·m_t + e_t over the evaluation span (idle days included, as zeros) and a second regression over sessions with G_{t−1} > 0. Report b, a × 252 (arithmetic), R², and Newey-West (lag 5) standard errors as **descriptive** only; implemented with numpy, no new dependency.
5. **Ex-post beta-hedged return** r_t − b̂·m_t (b̂ from item 4, full span) and a **causal** variant r_t − b̂_{t−1}·m_t with b̂_{t−1} from the 252 sessions strictly before *t* (b̂ = 0 until 252 sessions exist). The first is not tradable; the second could have been.
6. **Matched random-pair controls are not part of Phase 4** (E2 and Appendix P6). Without them, Phase 4 has **no** benchmark that tests whether the economic filters add anything over random pairs, and it makes no such claim.

### E2. Control experiments: deferred to Phase 6 (D16)

Matched random-pair and unfiltered-FDR controls are **not run in Phase 4**: no control draws (in particular no 1,000 random draws), no claim that the economic filters have been validated against random alternatives. The specification is preserved in Appendix P6.3 as a future research outline.

### E3. Uncertainty and the limits of bootstrapping (D19)

Frozen-pool facts: **expanded 4 active windows (12 pair-window observations), primary 3 active windows (6)**; validation contributes 1 window in each universe.

- Resampling windows: with 4 clusters there are only C(7,4) = 35 distinct resamples (expanded) and C(5,3) = 10 (primary); percentile intervals from 2,000 draws of 10 or 35 distinct outcomes are not interval estimates in any inferential sense.
- The windows are not exchangeable: they fall in 2011, 2013-14, 2016 and 2018, in different market regimes, with 1 to 8 pairs per window; one window (train-02) holds 8 of the 12 expanded observations.
- Pairs in the same window share the same market, so pair-level or trade-level resampling treats dependent outcomes as independent.
- Pools are chosen by in-sample statistics; resampling the chosen windows ignores that selection, and no out-of-sample trading period exists to calibrate against.
- A stationary bootstrap of daily equity returns (config: 2,000 resamples, mean block 10) acts on a series that is mostly zeros plus a few hundred active sessions; its dispersion largely reflects how active and idle sessions are shuffled, not the distribution of performance.
- Trade counts will be small; Sharpe-type ratios from them are unstable.
- None of these procedures has coverage guarantees here, and none can produce out-of-sample evidence.

Proposed treatment: report the **complete per-window and per-trade tables** (they contain all the information); compute the config's stationary bootstrap and a window-cluster resample only as "resampling dispersion, **not a confidence interval**", clearly labelled, never in headline tables, always with the number of clusters; or omit them (decision D19; the config's `evaluation.bootstrap` block is not silently dropped, the departure from "confidence interval on the Sharpe ratio" in `docs/phase1_research_design.md` §9 is flagged for your approval).

## F. Validation design

1. **Chronology.** Train (2010-2017; trading 2011-2017), validation (2018-2020), test (2021-2025). Formation windows may reach back, never forward.
2. **Roles.** Train windows are development / in-sample (Phase 3 selection results and the OOS persistence diagnostic have already been looked at for them). Validation has 3 selected records in 1 window. The test period has no pairs under the frozen pool, so it can only show "no eligible pairs".
3. **Parameter sweeps and tuning (D05).** Recommended path, awaiting your approval: **Option B, baseline-only Phase 4**: pre-registered baseline values only; no sweep, no cost or borrow grid, no sensitivity run, no control experiment, and no parameter selected or optimised; all of these are deferred to Phase 6. The comparison with the config's "sweeps judged on validation" text is in `docs/phase4_open_decisions.md` §1. The config itself is not changed.
4. **Labels.** Every table carries `period_role` ∈ {in_sample_dev, validation, test_no_eligible_pairs}; no table mixes roles.
5. **Look-ahead and survivorship.** Look-ahead controls in A3 and B2. Survivorship cannot be removed: the universe is a fixed list of 73 instruments that all survive to 2025; stated beside every result.
6. **Overlapping and dependent observations.** Formation windows overlap 75%; pairs in one window share a regime. Effective evidence is counted in windows with trades (3 primary, 4 expanded), not pairs or days; no pooled t-statistics.
7. **Adjusted-price assumptions.** The vintage statements and their conditions are in `docs/phase4_data_readiness.md` §4a and are part of the validation design: the spread and the live-equivalent α must be built in one price vintage, and the cash P&L is computed separately from `Close` and dividends.
8. **Experiment registry:** config hash, input hashes, code archive hash, purpose (and seeds, if any run uses randomness; none does in Phase 4); the number of configurations examined is printed beside any headline number.
9. **Integrity.** Reuse staged publication and provenance checks; outputs only in `results/phase4/`; never write to `results/phase3a|phase3b|phase3b_oos`; new configuration in a new file (D23).
   **Configuration guard (F10).** `config/phase4.yaml` (written only after approval) must **not inherit active Phase 6 blocks**: the `experiments` grids and `costs.scenarios_bps_per_side` are absent or explicitly disabled (and the baseline cost and borrow values are single values). The config validator has a test that **rejects** any `phase4.yaml` containing an active `experiments` block or an active cost-scenario grid, and a copy of `config.yaml` made verbatim must fail it. `config/config.yaml` itself is not changed.
10. **Acceptance tests before any real run:** exact accounting identity; ledger vs total-return reconciliation on synthetic data with splits, dividends and spin-offs (documented as a consistency check, not verification); no-look-ahead test; hand-computed state-machine sequences; **time-stop boundary tests at ages 58, 59, 60 and 61 using the B3 convention, flatten supersession, and cooldown counting** (an orphan leg filled later than age 60 is not a B3 breach); **z-score warm-up tests (D07): z at τ₀ equals the hand-computed value from the last 59 formation values plus the first trading value; z at τ₀+59 uses 0 formation values and equals the z from trading-window values alone; no signal exists before τ₀; the truncation (no-look-ahead) property test covers the first 60 sessions of a window**; **spin-off timing tests (C5): exit signal at ex−2 and fill at ex−1, no position open on the ex-date, no entry fill at ex−5 … ex−1, an entry fill on the ex-date allowed, either leg's ticker triggers the pair exit, `forced_spinoff` outranks every other reason, schedule rows read from the frozen file, and a signal generated at ex−1 (fill on the ex-date) fails**; each limit rejects as specified and uses **rounded** quantities; continuous-account tests (carry-over, ticker conflict, period flatten, window-end lapse); every missing-price and orphan-leg case in D5 including the run-status and publication rules (an unresolved orphan must block `completed`), resolution before the K-th missing session (2 stale marks allowed, the 3rd halts), the metric-reliability table after resolved orphan events, and, if D15e is approved, suspension of all entries with `entries_suspended_orphan` while exits, dividends, borrow and retries continue; the borrow worked example (weekend) reproduced to the cent; leg-level reporting of flagged-dividend legs including orphan-period dividends and open legs of incomplete runs, borrow and dividends using each leg's own exit fill; the `phase4.yaml` guard test (F10); determinism (repeat run byte-identical); zero-trade path.

## G. Limitations that stay attached to Phase 4

Everything in `docs/research_limitations.md` applies, plus: tiny, dependent sample (3–4 active windows) in train and validation only; in-sample reuse of formation data;
warm-up z-scores use in-sample residuals; alphabetical orientation; assumed costs and borrow; close-price fills and gap risk on stops; single data vendor; survivorship; unverified dividend units for some expanded-universe tickers; no capacity study; descriptive-only uncertainty.
Phase 4 has no controls, sensitivity runs or out-of-sample trades, so it cannot show that the selection filters or any parameter choice matter. A positive Phase 4 number would not establish profitability; a negative one would not show the idea cannot work under other selection rules.

## H. Estimated complexity

Small to medium: roughly 800–1,100 lines of new code in `strategy/`, `backtest/`, `evaluation/` (numpy/pandas/scipy only) and 70–100 tests. The continuous account and the missing-price/orphan paths drive the test effort; sweeps and control sampling are no longer in scope.

## Appendix P6. Future specification: Phase 6 only (not part of Phase 4, not scheduled, not approved)

This appendix keeps the earlier thinking so that it is not lost. **Nothing in it is run, scheduled or recommended for Phase 4.** It would need its own pre-registration and your approval.

### P6.1 Sweeps and sensitivities
Config `experiments` grids (entry, exit, hedge method, selection rule, deselected-position policy), z-window variants, next-open and lag-2 fills; reported as stability tables, never used to pick a best setting unless you approve a selection protocol (see D05).

### P6.2 Cost and borrow sensitivity (D13a, D13b)
The config grid `costs.scenarios_bps_per_side` = {0, 2.5, 5, 10, 20} is ambiguous: it may replace the **total** one-way cost (then the 5.5 bp baseline is not on the grid) or only the **slippage** (totals 0.5, 3.0, 5.5, 10.5, 20.5 bp, which includes the baseline; the reading I would suggest if it is ever run). Each scenario would be a **separate full run** because costs change equity and later position sizes. A borrow sweep (my unapproved suggestion {0, 50, 100, 300} bp/yr; the config has only 50) and a break-even cost analysis belong here. ACT/365 stays the day-count convention.

### P6.3 Control experiments (D16)
Controls run on the **train and validation windows only** (never the test period: trading the test period would be the single touch, and any control that trades there is an exploratory arm requiring separate approval, D03). Each control uses exactly the same account engine, rules, costs and limits.

- **C1, matched random same-group pairs.** For each universe *u* and each window *w* in which the real pool is non-empty, with k = size of the real pool: the eligible set is every within-group pair (from `candidate_pairs`, alphabetical Y|X) that is not spin-off-excluded in the formation window, has the full 504 observations, and has formation β > 0 (needed to go long/short). Formation (α, β) come from the same OLS used in Phase 3B
  (`ols_hedge` semantics: OLS with intercept of ln Y on ln X on the 504 formation sessions of the signal series). Pairs are visited in a random order and accepted greedily with ticker exclusivity until k are accepted (the Phase 3B pool rule without any statistic); if fewer than k exist, the shortfall is recorded.
  The real pairs themselves stay in the eligible set (the control asks what a random draw achieves, not what the leftovers achieve).
- **Draws and seeds.** R = 1,000 draws per universe (proposed). Master seed 42 (`project.seed`). Draw *j* for universe *u* uses `numpy.random.default_rng(numpy.random.SeedSequence([42, u_code, j]))` with u_code primary = 0, expanded = 1; windows are processed in chronological order, each consuming the stream sequentially; pair lists are sorted by ASCII `pair_id` before shuffling so results do not depend on file order. Seeds, eligible-set sizes and draws are written to the experiment registry.
- **C2, unfiltered FDR candidates.** All Phase 3A rows with `fdr_reject_selection = true` in the same windows, ordered by `p_adj_bonferroni2` then `pair_id`, greedy ticker-exclusive, cap 20, β > 0 only; (α, β) = stored Phase 3A `ols_alpha`, `ols_beta`. This isolates what the economic filters contribute.
- **Reading the results.** For each statistic (net P&L, mean trade return, win rate, max drawdown) report the real value, the control distribution (min, quartiles, max) and the real value's rank among the draws, **descriptively, with no p-values**. Limits: same windows and regimes, so draws are strongly dependent through the market; the real pool was selected by statistics unavailable to the controls; k is small.
- Optional extension (not proposed without approval): controls over all 30 windows with fixed k.
