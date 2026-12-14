# Phase 4 implementation roadmap (revision 4)

**Nothing here is approved or started.** Task T1 begins only after you approve the open decisions (`docs/phase4_open_decisions.md`).
Items **D15d, D15e and D14d are AWAITING USER APPROVAL**: where a task below mentions them, it applies only if you approve them.
Phase 4 is **baseline-only** (D05 Option B, recommended): no sweeps, sensitivity runs or control experiments. Those are listed at the end as deferred to Phase 6 and are **not** Phase 4 tasks.

Every task: new files only (`src/statarb/strategy|backtest|evaluation`, `tests/`, `config/phase4.yaml` after approval, `results/phase4/`), no change to existing source or historical files, full test suite green, one short report per task.

| Task | Content | Tests (before any real data) | Size |
|---|---|---|---|
| T1 | `config/phase4.yaml` (approved decisions recorded, hash-frozen; baseline costs 0.5 + 5.0 bp, borrow 50 bp ACT/365; `signal.max_holding_days: 60` recorded as "exit-fill age ≤ 60, signal age 59"), loader and validator, experiment registry, provenance gates (pool hash, `formation_end < trading_start`) | schema, hash stability, tamper detection; **`phase4.yaml` carries no active `experiments` or `costs.scenarios_bps_per_side` grid (absent or disabled) and a validator test rejects any such config, including a verbatim copy of `config.yaml` (F10)**; records D15d, D15e and D14d only as decided by you | S |
| T2 | Spread and z-score module (rolling 60, warm-up from the last 59 formation values, recomputation when parameters change) | hand examples incl. the τ₀…τ₀+59 table; **z at τ₀ from 59 formation + 1 trading values, z at τ₀+59 with 0 formation values, no signal before τ₀**; truncation (no-look-ahead) property test over the first 60 sessions | S |
| T3 | Signal state machine (entry, exit, stop, **time stop per methodology §B3**, cooldown, window-end lapse, period flatten, invalid-data rules, reason precedence) | hand-computed sequences for every branch; **boundary tests at ages 58/59/60/61 and the five worked-example cases of §B3; an orphan leg filled after age 60 is not a B3 breach; spin-off timing per §C5 (signal ex−2, fill ex−1, nothing open on the ex-date, no entry fill ex−5 … ex−1, ex-date entry fill allowed, either leg's ticker triggers, `forced_spinoff` precedence, a signal at ex−1 fails)** | S–M |
| T4 | Continuous account and limits (equity, gross, net, single-name, slots, carry-over, ticker conflict, entry-gating pro-forma checks on **rounded** quantities, skip reasons; **if D15e is approved, account-wide entry suspension while an orphan or stale mark exists**, reason `entries_suspended_orphan`) | each limit rejects as specified; synthetic multi-window overlaps; carry-over across a window boundary | M |
| T5 | Execution, baseline costs and borrow (t+1 close fills, per-leg commission/slippage lines, ACT/365 accrual with the stated start and stop rules) | cost arithmetic by hand; **weekend borrow example reproduced exactly (1.3699 + 4.1507)**; no charge before entry or after exit; **borrow stops at each leg's own actual exit fill (an orphan leg keeps accruing until then)** | S |
| T6 | Cash ledger: dividend entitlement and short liabilities, reconstructed traded closes (granularity only) and whole-share rounding with estimated-price flags, splits, spin-off flatten/blackout, leg-level 5 bp reconciliation audit, ****leg-level** separate reporting of dividends on unverified-unit tickers (D14d, if approved), using each leg's own entry and exit fill, including orphan-period dividends and open legs of incomplete runs** | exact accounting identity; ledger vs total return within 5 bp on synthetic panels with splits, dividends, spin-offs; entitlement edge dates; flagged-trade and flagged-leg report; entitlement and the 5 bp reconciliation per leg with the leg's own dates | M |
| T7 | Missing-price and orphan-leg paths (stale marks, K = 3 halt, fail-closed flatten, **run statuses and publication blocking**) and the engine loop per universe (zero-pool path, staged publication) | every case in methodology §D5; an unresolved orphan must block `completed`; **resolution before the K-th (third) consecutive missing session, the third halts**; **metric-reliability table after resolved orphan events (vol, Sharpe, Sortino, drawdown, Calmar, daily beta regressions, hedged returns, bootstrap and exposure statistics suppressed or labelled)**; **if D15e is approved, entries suspended and exits, dividends, borrow and retries continued**; diagnostics marked incomplete; determinism; zero-trade run; synthetic end to end | M |
| T8 | Metrics and benchmarks (SPY, equal-weight, cash, beta regression, ex-post and causal hedged returns), capital-efficiency diagnostics, per-window and per-trade tables, labelled resampling dispersion only if approved (D19) | known-answer metrics; Newey-West against a numpy reference | M |
| T9 | Dry run on **synthetic** data end to end; review with you | | S |
| T10 | First real run: one baseline run per universe (primary, expanded), train and validation roles; registry entry; report with limitations | regression on the frozen config hash | S |
| T11 | Test-period evaluation (single touch; expected zero trades) and final Phase 4 report | | S |

Order is strict. T10 is not started until T1–T9 pass and you approve the config hash.

## Deferred to Phase 6 (not scheduled, not approved, not Phase 4 tasks)

- Parameter sweeps and sensitivity analyses (config `experiments` grids, hedge method, selection rule, z-window, deselected-position policy).
- Slippage and borrow sensitivity grids, the meaning of `costs.scenarios_bps_per_side`, zero-cost re-runs, break-even cost.
- Next-session-open and lag-2 execution variants.
- Control experiments: matched random same-group pairs and unfiltered FDR candidates (specification outline in methodology Appendix P6.3).
- Any selection protocol for a "best" setting (D05 Options A, C, D).
