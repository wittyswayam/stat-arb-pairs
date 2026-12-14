# Phase 4 open decisions (revision 4): approval required before implementation

Every row is a **proposal** awaiting your explicit approval; a recommendation is not an approval, and nothing in these documents says Phase 4 has been approved or started.
"Config" = `config/config.yaml` (unchanged; no `phase4.yaml` exists). Section references are to `docs/phase4_methodology_proposal.md` (revision 4).

## 1. D05 and D13: one consistent recommended path

**Recommended path (your stated preference, still subject to your approval):** **D05 Option B, baseline-only Phase 4.**
- Phase 4 uses the pre-registered baseline only: commission 0.5 bp and slippage 5.0 bp per side per leg (5.5 bp), borrow 50 bp per year, ACT/365 on the previous close's short market value (methodology §D2–D3).
- No parameter sweep, no cost or borrow grid, no sensitivity run and no control experiment is executed in Phase 4. Nothing is selected or optimised.
- Slippage and borrow sensitivity grids, signal and execution sensitivities, and the control experiments are **deferred to Phase 6** (outlined in Appendix P6 of the methodology, not scheduled).
- The original `config.yaml` is not changed; its `experiments` grids and `costs.scenarios_bps_per_side` simply stay unused until Phase 6.

**What the config and plan say (verbatim sources).**
- `config.yaml` header (pre-registration note): "Parameter sweeps live in the `experiments` section and are evaluated on the VALIDATION period only; the TEST period is touched once, for the final out-of-sample report."
- `config.yaml` above `experiments:`: "Experiment grids (Phase 6). Selection of any 'best' setting uses VALIDATION."
- `docs/phase1_research_design.md` §9: "Parameters are pre-registered in the config; sweeps are judged on validation only; Sharpe is never the sole selection criterion."
- `docs/phase1_research_design.md` §12: sweeps and experiments belong to plan-Phase 6, after the engine.

Option B is consistent with this text: the config places the grids in Phase 6 and restricts where selection may happen; B runs no sweep and selects nothing in Phase 4.

**Why validation cannot support tuning.** Validation holds **3 selected records in 1 window (1 primary, 2 expanded)**. Judging a sweep on that would pick among settings using at most a handful of trades in one regime and one half-year, so a "best" setting would be noise. Train windows are not untouched data for the research.

**Alternatives, documented but not recommended (none applied unless you choose it):**

| Option | Description | Config text | Comment |
|---|---|---|---|
| A | Run grids on validation, select the best, freeze, then touch test | literal compliance | negligible information (3 records); arbitrary selection; test has no trades anyway |
| **B** | **Baseline only; sweeps deferred to Phase 6** | **consistent (grids are Phase 6)** | **recommended** |
| C | Run the config grids on validation only, report as a stability table, select nothing | consistent on where sweeps run | contradicts "no sensitivity grids in Phase 4"; adds results from 1 window |
| D | Descriptive sensitivities on train + validation, no selection (my revision-1 proposal, withdrawn) | **departs** from "validation only" | in-sample, invites informal tuning |

## 2. Decision table

| ID | Decision | Options | Recommendation | Reason |
|---|---|---|---|---|
| D01 | Scope and naming | (a) Phase 4 = rules + engine + metrics; (b) keep plan split 4/5 | **(a)**, delivered as small tasks | your brief covers both; plan-Phases 6–7 remain separate |
| D02 | Tradable set | frozen Phase 3B pool; re-select | **frozen pool** | selection is approved and frozen |
| D03 | Windows without selected pairs (all 10 test windows) | (a) zero trades; (b) relax filters; (c) trade unfiltered FDR candidates | **(a)**; (b)/(c) only as separately pre-registered exploratory studies, never merged | no manufactured test trades |
| D04 | Primary vs expanded | separate; pooled | **separate, never pooled** | primary is a near-subset of expanded |
| D05 | Tuning vs config sweeps | options A–D in section 1 | **B: baseline-only Phase 4; all sweeps, sensitivities and controls deferred to Phase 6; nothing selected** | consistent with the config; validation has 3 records in 1 window |
| D06 | Spread and hedge ratio | static formation α, β; rolling OLS; Kalman | **static formation α, β** | same as Phase 3B / OOS |
| D07 | z-score definition and warm-up | rolling 60 incl. t, ddof 1, **last 59 formation spread values + first trading value** at τ₀ (methodology §B1–B2), so the **first valid z is at τ₀**; τ₀+59 is only the first z with no formation values (alternative (b), no signals before τ₀+59, is documented and **not proposed**); fixed formation μ, σ; 3 × half-life window | **rolling 60 with formation warm-up** | causal (shown in §B2); keeps all 126 sessions; accepted drawback: warm-up uses in-sample residuals. Alternatives are documentation only; no sensitivity is run in Phase 4 |
| D08 | Entry / exit / stop values and **one** time-stop convention | values: config (2.0 / 0.5 / 4.0, 5-session cooldown). **D08a (single convention, methodology §B3):** age 0 = entry fill session, entry session not counted; `max_holding = 60` ⇒ exit **fill** at age ≤ 60 (session *e*+60), time-stop **signal at age 59**; 60 closes held; period flatten supersedes; the age-60 bound applies to the intended pair exit (an orphan leg may fill later; borrow and dividends use the leg's own exit fill); no other reading is proposed | **config values; D08a as stated** | removes the two-reading ambiguity; the same rule is used in the state machine, the Phase 4 config proposal and the acceptance tests |
| D09 | Fill timing | **D09a:** next-session close for entries and exits (baseline); **D09b:** entry signal dates: first = window's first session; last = day before the window's last session and ≤ period_last − 2 (fill ≤ period_last − 1); a signal whose next close is outside the window lapses; exits never blocked by windows | **D09a close t+1; D09b as stated** | pre-registered; conservative; no retries. Next-open and lag-2 variants are Phase 6 |
| D10 | Neutrality and portfolio net | ratio-neutral per config (net = Σ signed MV / equity, summed over all legs; entry-gating cap 10%) vs dollar-neutral | **ratio-neutral per config; net/gross defined in §C4; caps gate entries only, exceedances reported** | consistent with the log spread; continuous enforcement would force exits the rules do not contain |
| D11 | Return denominator and capital efficiency | equity; deployed gross | **equity returns are the headline; R_G (P&L per gross dollar-session) and average gross are diagnostics only** (§C7) | idle capital must not be hidden, and R_G is not an achievable return |
| D12 | Portfolio structure | **D12a:** one continuous account per universe, equity carried across periods; or reset to 1,000,000 each period. **D12b:** positions outliving their window keep entry-time parameters, consume capacity and block tickers; new entries skipped on conflicts; windows are not isolated portfolios. **D12c:** period end: flatten at the last session's close, no entries with fill after period_last − 1 | **D12a continuous; D12b as §C3; D12c as §C5** | config (`current_equity`, `run_to_exit`, `flatten`); the frozen pool never triggers cross-window conflicts (gaps ≥ 376 sessions), so this is tested synthetically |
| D13 | Costs and borrow | **D13 (baseline):** commission 0.5 bp + slippage 5.0 bp per side per leg; borrow 50 bp/yr; **ACT/365** on previous-close short market value (accrual starts the session after the entry fill, last charge at the exit fill, actual calendar days, weekend example in §D3). **D13a/b (deferred to Phase 6):** meaning of the 0–20 bp grid and any borrow sweep | **baseline only in Phase 4; ACT/365; grids deferred** | agrees with D05 Option B; no new rate introduced |
| D14 | Dividends and accounting | **D14a:** integer shares in traded units (`traded_close` used only for granularity, never for marking or fills; estimated prices flagged; **rounded** quantities are what the limits are checked against) vs panel units. **D14b:** failure policy for the leg-level 5 bp reconciliation: flag + `reconciliation_failed`, no final publication until review, or warn only. **D14c:** dividends booked on the ex-date (no pay dates in data). **D14d (AWAITING USER APPROVAL):** required separate reporting of dividend cash, **leg-level** (each leg's own entry and exit fill), for legs spanning ex-dates of tickers with unverified dividend-unit status or insufficient evidence, including **orphan-period** dividends and **open legs in incomplete runs**; the 5 bp reconciliation also uses each leg's own dates | **D14a traded units; D14b flag and block final status; D14c ex-date; D14d leg-level as stated (AWAITING USER APPROVAL)** | config `traded_price: reconstructed`; the 5 bp check is an **internal consistency check on vendor-derived series, not independent verification**, so unverified dividends must stay visible; pay dates unavailable |
| D15 | Missing prices, orphan legs, publication | **D15a:** orphan-leg diagnostics retained: an orphan is an unhedged residual exposure, stale mark is not an executable price, dividends and borrow continue (leg's own exit fill), exposure reported, **never used for signals**. **D15b:** K = 3 consecutive missing sessions halts the run; an orphan must be resolved **before the K-th (third) consecutive missing session**, i.e. after at most 2 stale marks; reaching K does **not** resolve or liquidate anything. **D15c:** forced-exit or period-end flatten impossible → hard stop. **D15d (AWAITING USER APPROVAL):** run status and publication: `completed`; `completed_with_resolved_orphan_events`: audit recommendation **no headline final publication** (alternative: final with path-dependent metrics suppressed); **an unresolved orphan or any hard stop ⇒ `incomplete_*`, no successful final publication, diagnostics kept and marked incomplete**; metric reliability table in methodology §D5. **D15e (AWAITING USER APPROVAL):** suspend **all new entries, account-wide**, while any orphan or stale mark exists; exits, dividends, borrow and retries continue; skipped entries logged `entries_suspended_orphan` | **D15a–c as methodology §D5; D15d and D15e as recommended above, AWAITING USER APPROVAL** | never fill silently; never assume both legs close together; stale values distort equity, sizing and limit checks (audit F3–F5); current data have 0 missing cells so these are synthetic-test cases only |
| D16 | Control experiments | matched random same-group pairs; unfiltered FDR candidates | **Deferred to Phase 6.** Not run in Phase 4: no 1,000 draws, no claim that the economic filters beat random alternatives. Specification preserved as a future outline (methodology Appendix P6.3) | agrees with the baseline-only scope |
| D17 | Benchmarks | SPY, equal-weight universe buy-and-hold, cash (config); beta regression (full span and invested sessions); ex-post and causal beta-hedged returns | **config set + §E1 calculations** | a long/short book is not comparable to SPY alone |
| D18 | Metric reporting guards | always show; suppress | **always show with counts; Sharpe/Sortino marked "not meaningful" below 30 trades or 10 independent clusters** | avoid misleading annualised numbers |
| D19 | Uncertainty | stationary bootstrap (config); window-cluster resample; omit | **full per-window / per-trade tables; any bootstrap only as labelled "resampling dispersion, not a confidence interval" (or omit)** — see §E3: 3–4 clusters, 10 or 35 distinct resamples, non-exchangeable windows, selection ignored | departs from "confidence interval on the Sharpe ratio" in Phase 1 §9 and the config bootstrap block; needs your approval |
| D20 | Risk-free rate | 0 (config); external series | **0**, flagged | no rate series in the project |
| D21 | Registry and test-touch rule | none; registry | **registry of every run; test period evaluated once after freezing the config** | multiple-testing disclosure |
| D22 | Dependencies | none; add a library | **none** (numpy/pandas/scipy; Newey-West and any resampling by hand) | fewer moving parts |
| D23 | Configuration and outputs | edit `config.yaml`; new file | **new `config/phase4.yaml` (hash-frozen), `results/phase4/` only** | approved config and historical results stay untouched |
| D24 | Evidence language | define in advance | **results are "descriptive"; no profitability claim whatever the sign; counts of trades, windows and clusters beside every number** | tiny dependent sample; no test trades |

Notes on the table: spin-off timing (methodology §C5) follows the frozen Phase 2 schedule: exit signal ex−2, fill ex−1, entry-fill blackout ex−5 … ex−1, ex-date entry fill allowed, either leg's ticker triggers; it restates existing frozen rules and is not a new decision. `config/phase4.yaml` must not carry active `experiments` or cost-scenario grids (methodology §F.9).  D17 benchmarks stay in Phase 4 (SPY, equal-weight, cash, beta regression, hedged returns) because they are comparisons, not parameter sweeps; D17 no longer includes control distributions. D21 (registry) records every run; Phase 4 has one baseline run per universe.

## 3. Decisions still requiring your approval

Nothing has been approved. All of D01–D24 and their sub-items need a decision. Those that most change what is run or reported:

1. **D05** (Option B recommended; A, C, D documented) and its consequence for **D13** (baseline only, ACT/365) and **D16** (controls deferred to Phase 6).
2. **D03** (no test-period trades).
3. **D08a** (the single time-stop convention) and **D09b** (entry-signal window ends).
4. **D12a–c** (continuous account, carry-over rules, period-end flatten).
5. **D14a–d** (traded-unit rounding, 5 bp failure policy, ex-date booking, unverified-dividend reporting).
6. **D15a–e** (orphan-leg rules, K = 3 halt and resolution before the third missing session, fail-closed cases, run-status and publication rules, account-wide entry suspension). **D15d, D15e and D14d are explicitly AWAITING USER APPROVAL** (table below).
7. **D19** (bootstrap labelling or omission).
8. **D07** (z warm-up), **D10, D11** (net/gross definitions, headline return), **D17** (benchmarks).

**Items added by the Revision 3 audit: recommendations only, none approved.**

| Item | Question | Audit recommendation | Status |
|---|---|---|---|
| D15d | May a resolved-orphan run qualify for final publication? | No headline final publication; class kept for synthetic tests; any real run reaching it is non-final and reviewed by you. Alternative: final with path-dependent metrics suppressed | **AWAITING USER APPROVAL** |
| D15e | Suspend new entries account-wide while any orphan or stale mark exists? | Yes; exits, dividends, borrow and retries continue; log `entries_suspended_orphan` | **AWAITING USER APPROVAL** |
| D14d | Must dividend reporting be leg-level and include orphan periods and open legs in incomplete runs? | Yes | **AWAITING USER APPROVAL** |

**Deferred to Phase 6 (not approved, not scheduled):** parameter, cost and borrow sweeps and the meaning of the cost grid (D13a/b), signal and execution sensitivities, break-even cost, and control experiments (D16).

Implementation (roadmap task T1) starts only after your explicit approval.
