# Phase 4 documentation: revision 4, revision 3 and revision 2 change logs

Backups: revision 1, 2 and 3 files are kept unchanged in `/tmp/claude-0/out/phase4_proposal_docs/`, `.../phase4_proposal_docs_rev2/` and `.../phase4_proposal_docs_rev3/` (the revision-3 and revision-2 change logs are reproduced below unchanged).
Scope of revision 4: documentation only, based strictly on the Revision 3 technical audit (findings F1–F10). No source, configuration, `phase4.yaml`, historical output, manifest, frozen file or earlier-revision backup changed; no pipeline or backtest was run; T1 was not started. **No decision was approved**: D01–D24 remain open, and D15d, D15e and D14d are recorded as **AWAITING USER APPROVAL**.
Files revised: `phase4_methodology_proposal.md`, `phase4_open_decisions.md`, `phase4_data_readiness.md`, `phase4_implementation_roadmap.md`, this file.

## Revision 4 change log

| Finding | Change | Where |
|---|---|---|
| F1 | First valid z is at τ₀ (59 formation + 1 trading values); τ₀+59 is the first z with no formation values; "start at τ₀+59" is only the non-proposed alternative (b) | methodology §B2; open decisions D07 |
| F2 | Warm-up acceptance tests added (z at τ₀, z at τ₀+59, no signal before τ₀, truncation test over first 60 sessions) | methodology §F.10; roadmap T2 |
| F3 | Metric-reliability table after resolved orphan events (volatility, Sharpe, Sortino, drawdown, Calmar, daily beta regressions, hedged returns, bootstrap, exposure statistics) with label text; realised trade P&L distinguished from interim valuation; D15d recommendation recorded, AWAITING USER APPROVAL | methodology §D5 (status table, reliability table), §E; open decisions D15, §3; roadmap T7 |
| F4, F5 | Proposed D15e (account-wide entry suspension while an orphan or stale mark exists; exits, dividends, borrow, retries continue; reason `entries_suspended_orphan`), AWAITING USER APPROVAL; the Revision 3 rule kept as the stated alternative | methodology §C2, §C4, §D5; open decisions D15, §3; data readiness §5; roadmap T4, T7 |
| F6 | Spin-off timing table: signal ex−2, fill ex−1, entry-fill blackout ex−5 … ex−1, ex-date entry fill allowed, either leg's ticker triggers, frozen Phase 2 schedule as source (17 rows read-only verified); acceptance tests added | methodology §C5, §F.10; data readiness §4; open decisions notes; roadmap T3 |
| F7 | D14d made leg-level (own entry and exit fill per leg), including orphan-period dividends and open legs in incomplete runs; entitlement and 5 bp reconciliation per leg; AWAITING USER APPROVAL | methodology §D4; open decisions D14; data readiness §4; roadmap T6 |
| F8 | Age-60 bound applies to the intended pair exit; an orphan leg may fill later; borrow and dividends use each leg's own actual exit fill | methodology §B3, §D3, §D4; open decisions D08; roadmap T3, T5 |
| F9 | An orphan must resolve before the K-th consecutive missing session (K = 3: before the third; at most 2 stale marks) | methodology §D5 (rules, case table, status table); open decisions D15b; roadmap T7 |
| F10 | `config/phase4.yaml` must not inherit active `experiments` or cost-scenario grids; validator test rejects them | methodology §F.9; open decisions notes; roadmap T1 |

Still undecided: every decision D01–D24 (D15d, D15e, D14d explicitly awaiting your approval). Deferred to Phase 6: unchanged from revision 3.

---

### Revision 3 scope notes (unchanged text)

Backups: revision 1 files are in `/tmp/claude-0/out/phase4_proposal_docs/`; revision 2 files (including the revision-2 change log reproduced below unchanged) are in `/tmp/claude-0/out/phase4_proposal_docs_rev2/`.
Scope of revision 3: documentation only. No source, configuration, `phase4.yaml`, historical output, manifest or frozen file changed; no pipeline or backtest was run; T1 was not started.
Files revised: `phase4_methodology_proposal.md`, `phase4_open_decisions.md`, `phase4_data_readiness.md`, `phase4_implementation_roadmap.md`, this file.

## Revision 3 change log (unchanged text)

| # | Request | Change | Where |
|---|---|---|---|
| A | D14 reconciliation limitation | Stated that the 5 bp check compares a ledger built from Yahoo Close/Dividends with Yahoo Adj Close: an internal consistency check, **not independent verification** of dividend amounts or units; shared vendor errors can pass; success does not prove entitlement or amount. Removed rev-2 wording that the check "would expose a unit error". Scope, tolerance and failure policy unchanged. Added D14d: separate reporting of dividend cash on closed trades spanning ex-dates of tickers with unverified status or insufficient evidence (IJR, XLK, XLY, XLU, EWU, CL, WMT, MA from the frozen table, read-only), never relabelled verified | methodology §D4; open decisions D14; data readiness §4; roadmap T6 |
| B | D15 orphan legs | Orphan = unhedged residual exposure; stale mark not executable; dividends, borrow and exposure reporting continue; never used for signals; K = 3 halts the run and does **not** resolve or liquidate; run-status table (`completed`, `completed_with_resolved_orphan_events`, `incomplete_unresolved_orphan`, `halted_incomplete`); unresolved orphan blocks final publication; diagnostics kept, marked incomplete; stale-marked P&L never presented as a completed result; panel has 0 missing cells so synthetic tests only | methodology §D5; D15a–d; roadmap T7 |
| C | D05 vs D13 consistency | Recommended path made unambiguous: **Option B, baseline-only Phase 4**: pre-registered 0.5 + 5.0 bp costs, 50 bp/yr borrow, ACT/365; no sweeps, grids or sensitivity runs; deferred to Phase 6. Rev-2 D13a (grid meaning), D13b (borrow sweep {0,50,100,300}) and the scenario/break-even text moved to Appendix P6.2 as future outline; Options A, C, D kept as documented alternatives; D05 option C no longer recommended | methodology header, §D1–D3, §E, §F.3, App. P6; open decisions §1, D05, D13; data readiness §3, §5 |
| D | D16 deferral | Controls (matched random pairs, unfiltered FDR candidates, 1,000 draws, seeds) removed from Phase 4: not run, no claim that filters beat random alternatives; specification preserved as Appendix P6.3; benchmark list no longer refers to controls; roadmap T9 (controls) removed | methodology §E1(6), §E2, §G, App. P6.3; open decisions D16; roadmap |
| E | D08 time stop | One convention: age 0 = entry fill session (not counted), age = session-number difference; exit **fill** at age ≤ 60, time-stop **signal at age 59**; 60 closes held; reason precedence; period flatten and spin-off exits supersede; worked table with numbered sessions (five cases); same rule in state machine, config proposal (`max_holding_days: 60` recorded as "fill age ≤ 60, signal age 59") and acceptance tests. The age-61-fill reading is no longer offered as an option | methodology §B3, §C3, §D1, §F.10; D08a; roadmap T1, T3 |
| F | Rounding wording | Removed "never P&L": `traded_close` only sets traded-share granularity, not marking or execution prices, but the rounded quantity changes position size and so P&L (at most one traded share per leg); estimated spin-off factors flagged per trade; limits use rounded quantities | methodology §C4, §D4; data readiness §4; D14a; roadmap T4, T6 |
| G | Borrow timing | ACT/365 and previous-close short market value kept; start (first charge at the session after the entry fill; nothing at or before the fill), stop (last charge at the exit fill; nothing after), Friday → Monday = 3 days on Friday's value, same rule for every short leg; worked example (Thu entry, Fri, Mon exit: 1.3699 + 4.1507 = 5.5205); no new rate | methodology §D3; roadmap T5 |
| — | Consistency sweep | Read all five files end to end; removed stale rev-2 statements (control sampling in acceptance tests, sweep/scenario wording, "about 61 sessions" holding horizon now 60, complexity estimate 800–1,100 lines / 70–100 tests); "Phase 4 results make no claim that the filters beat random alternatives" added to §0 and §G | all five files |

Note: D13a–c named in the revision-2 section below follow revision-2 numbering; in revision 3, D13 is the baseline-only costs/borrow decision (ACT/365) and the grid questions D13a/b are deferred to Phase 6.

Still undecided: every decision D01–D24. Deferred to Phase 6: sweeps, sensitivities, cost/borrow grids, control experiments. Requires your explicit approval: see `phase4_open_decisions.md` §3.

---

# Revision 2 change log (unchanged text)

Scope: documentation only. No source, configuration, historical output, manifest or frozen file changed; nothing was run. Revision 1 files are
kept unchanged in `/tmp/claude-0/out/phase4_proposal_docs/` and in `phase4_proposal_docs.patch`. Files revised: `phase4_methodology_proposal.md`,
`phase4_open_decisions.md`, `phase4_data_readiness.md`, `phase4_implementation_roadmap.md`; added: this file.

| # | Request | What was wrong or missing in revision 1 | What changed (where) |
|---|---|---|---|
| 1 | D12 continuous portfolio | Revision 1 implied window-by-window handling with a carry-over sentence | One continuous account per universe, daily event order, ownership/clock/capacity/ticker-conflict/limit rules for positions outliving a window, period flatten and equity continuity (methodology §C1–C6; D12a–c). Also shows the frozen pool cannot trigger cross-window conflicts (gaps 505, 505, 376 sessions vs ≤ 61-session holds), so the machinery is tested synthetically |
| 2 | D15 missing prices | Only a one-line rule | Case table: signal-time, entry-fill, exit-fill (independent legs, orphan legs, stale marks, K sessions), forced-exit and period-end fail-closed, unavailable future prices, insufficient history (§D5; D15a–c). Fact added: panel has 0 missing cells, so these paths are synthetic-only |
| 3 | D14 dividends/accounting | Entitlement, short liability, payment date, units, traded prices and the 5 bp scope were not specified | Entitlement rule (e < ex ≤ x, from `reconcile.py`), short dividends owed, ex-date booking because pay dates are absent, panel-unit quantities, traded-unit rounding with reliability flags, unverified-unit tickers, exact scope of the 5 bp audit (per leg, reinvested-ledger vs total return, post-run) and what it does not cover (§D4; D14a–c; data readiness §4) |
| 4 | D19 bootstrap | Presented a clustered bootstrap with "≈ 4 clusters" and no caveats | Limitations written out; per-universe counts (primary 3, expanded 4 active windows); 10 and 35 distinct resamples; non-exchangeable windows; selection ignored; mostly-zero daily series; proposed treatment: full tables, any bootstrap labelled "not a confidence interval" or omitted (§E3; D19). Flags the departure from Phase 1 §9 "confidence interval on the Sharpe ratio" |
| 5 | D05 vs config | Recommended "no tuning" without comparing it with the config text | Verbatim config and Phase 1 quotes, conflict table, Options A–D; revision-1 recommendation (D) withdrawn; B (or C) recommended; decision left to you (open decisions §1) |
| 6 | D07 z initialisation | "Warm-up from formation values" stated without a precise definition | Formal definition of s_u, z_t, the 60-value window including *t*, a worked table with the actual train-02 dates (last 59 formation sessions 2010-10-08 … 2010-12-31; τ₀ 2011-01-03; fully in-window at 2011-03-29), causality argument, in-sample-residual drawback, re-computation when parameters change (§B1–B2) |
| 7 | D09 timing | Window-end behaviour unspecified | First and last eligible signal dates, lapse of a signal whose next close is outside the window (train-02 example), exits not blocked by windows, stop-fill gap risk, period-end relation (§D1, §C5; D09b) |
| 8 | D10/D11 | Net exposure and the return denominators were only named | Explicit E_t, G_t, N_t, single-name formulas; pro-forma entry-gating checks; observation that single-name cap cannot bind; equity returns as headline, and capital-efficiency diagnostics (average gross, invested fraction, P&L per gross dollar-session R_G) defined and labelled non-headline (§C4, §C7; D10, D11) |
| 9 | D13 costs and borrow | Scenario meaning and borrow accrual unspecified | Slippage-only vs total-replacement readings (baseline 5.5 bp is on the grid only under the slippage-only reading); what changes and what stays fixed; scenarios as separate runs; borrow on previous-close short market value, calendar days, ACT/365 (ACT/360 and 252 discussed), no rebate (§D2–D3; D13a–c). The borrow sweep values are my proposal, flagged for approval |
| 10 | D16/D17 controls and benchmarks | Sketch only | Control eligibility, matching (same windows, k = pool size), β > 0 filter, formation estimation, greedy exclusivity, R = 1,000, master seed 42 with `SeedSequence([42, universe, draw])`, sorted inputs, train/validation only, no p-values; unfiltered-FDR control with Phase 3A α, β; benchmark and beta-regression formulas incl. ex-post and causal hedged returns and Newey-West as descriptive (§E1–E2; D16a–d, D17) |
| 11 | 504 vs 3,772 | Wording mixed universes and did not separate unique sessions from pair-sessions; "13%" fit only the expanded universe | Both numbers are unique sessions (windows do not overlap; counted 3,772 = 3,772 dates, 4,024 for all 32 windows); primary is 378 sessions (10.0%); pair-session observations 1,512 / 756 are not sample sizes. Also corrected "4 of 30 windows" to primary 3 / expanded 4 (union 4) wherever used (data readiness §1a; methodology §0, §E3) |
| 12 | Vintage independence | Stated without conditions | Qualified claim (same-vintage window only), counter-case (fixed-α spread across vintages), assumptions A1–A5, single-snapshot limitation, proposed rebuild test; the Phase 1 sentence is noted as written before empirical checks (data readiness §4a; methodology §F.7) |
| — | Other corrections found while revising | "46%" (59 of 126 sessions is 47%); "Pairs per window" statements unchanged; dividend-unit list (revision 1 omitted WMT from the `unverified` status list and said six tickers) | Fixed in the revised files; roadmap updated for the continuous account, missing-price paths, controls and the D05 outcome (T4–T9, T12) |

Unchanged on purpose: the pre-registered baseline values (none chosen by me), the frozen pool, primary/expanded separation, no test-period trades, no profitability claim, all decisions left open.
