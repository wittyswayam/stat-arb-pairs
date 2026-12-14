# Phase 4 implementation decision register

Source of truth: Revision 4 (`docs/phase4_open_decisions.md`, `docs/phase4_methodology_proposal.md`). Approval: your message of 2026-12-12 approving all D01–D24 as recommended in Revision 4, including D14d, D15d and D15e. Nothing was reinterpreted. Test files: `tests/test_phase4_config.py` (cfg), `test_phase4_zscore.py` (z), `test_phase4_engine.py` (eng), `test_phase4_metrics.py` (met), `test_phase4_integration.py` (int).

| ID | Approved choice | Source | Implementation consequence | Tests |
|---|---|---|---|---|
| D01 | Phase 4 = rules + engine + metrics, small tasks T1–T10 | open decisions D01 | modules `strategy/`, `backtest/`, `evaluation/`; scripts/run_phase4.py | all |
| D02 | Trade the frozen Phase 3B pool only | D02, §A1 | `load_inputs` reads `candidate_pool.csv`, checks its hash against the Phase 3B manifest | int |
| D03 | Windows without pairs: zero trades; no relaxation | D03, §A4 | empty-pool windows produce no orders; test period has no pool | eng zero-trade, int |
| D04 | Primary and expanded separate, never pooled | D04, §A5 | one account and one output directory per universe | int |
| D05 | Option B: baseline-only, nothing tuned or selected | D05, §1 | `phase4.yaml` validator rejects grids, `experiments`, scenarios; single run per universe | cfg |
| D06 | Static formation alpha, beta | D06 | alpha/beta = `ols_alpha_3a`/`ols_beta_3a` from `economic_filters.csv` | int |
| D07 | Rolling 60 incl. t, ddof 1, warm-up from last 59 formation values; first valid z at tau0; tau0+59 first all-trading window | D07, §B1–B2 | `strategy/zscore.py` | z (all) |
| D08 | Config values; D08a: age 0 = entry fill, signal at age 59, fill at age 60, cooldown from stop exit fill | D08, §B3 | `strategy/rules.py`, engine order generation | eng time-stop, cooldown |
| D09 | D09a next-session close; D09b entry-signal window ends, lapses | D09, §D1 | `rules.entry_signal_allowed` | eng window/flatten |
| D10 | Ratio-neutral; net/gross per §C4; caps gate entries only, on rounded quantities | D10, §C4 | `_size_entry` | eng limits |
| D11 | Equity returns headline; R_G, average gross diagnostics only | D11, §C7 | `compute_metrics` diagnostics block | int |
| D12 | Continuous account; carry-over, ticker conflict; period flatten | D12, §C1–C5 | `run_account`, period specs | eng, int |
| D13 | Baseline costs 0.5 + 5.0 bp, borrow 50 bp, ACT/365 on previous-close short MV; grids deferred | D13, §D2–D3 | `backtest/costs.py` | eng borrow, cfg |
| D14 | D14a traded-unit rounding; D14b flag and block final on 5 bp breach; D14c ex-date booking; D14d leg-level flagged-dividend reporting incl. orphan periods and open legs | D14, §D4 | `reporting.py`; status `reconciliation_failed` | eng dividends, int |
| D15 | D15a–c orphan rules, K = 3; D15d resolved-orphan runs not headline final, metric reliability; D15e account-wide entry suspension (`entries_suspended_orphan`) | D15, §D5 | engine orphan/stale logic; `metrics.reliability`; non-final output directory | eng orphan, met, int |
| D16 | Controls deferred to Phase 6 | D16 | none implemented; guard test | met |
| D17 | Benchmarks SPY, equal-weight, cash; beta regression (all and invested sessions); ex-post and causal hedged returns | D17, §E1 | `evaluation/metrics.py` | met |
| D18 | Always show with counts; "not meaningful" below 30 trades / 10 clusters | D18 | `meaningful` flag in metrics.json | met, int |
| D19 | Full per-window / per-trade tables; no bootstrap (omitted) | D19, §E3 | `by_window.csv`, `by_pair.csv`, `trades.csv`; config rejects bootstrap | cfg, met |
| D20 | Risk-free 0 | D20 | config value | met |
| D21 | Registry of every run; test period evaluated once | D21 | `results/phase4_registry.jsonl`; one run per universe | int |
| D22 | No new dependencies | D22 | numpy/pandas only; Newey-West by hand | met |
| D23 | New `config/phase4.yaml` (hash-frozen), outputs only in `results/phase4*` | D23 | frozen hash file `config/phase4.yaml.sha256` checked at run start | cfg, int |
| D24 | Descriptive language, no profitability claim | D24 | `EVALUATION_NOTE` in every output | int |

## Implementation notes on points Revision 4 leaves to literal reading (no rule invented)

- Entry condition is literally |z| >= 2.0 (no upper bound); a pair entering at |z| >= 4 would be stopped at the next close. No real trade did.
- Cooldown: 5 sessions after the stop's exit fill block entry signals on x+1 … x+5; first allowed signal at x+6.
- An entry order generated before an orphan appeared is cancelled at its fill if an orphan or stale mark exists at that fill (`entries_suspended_orphan`, stage `fill`), consistent with D15e.
- Non-orphan stale marks (a held leg without a price) also classify a run as `completed_with_resolved_orphan_events` and suspend entries, as D15e names "orphan or stale mark".
- Test-only engine hooks: `EngineInputs.z_override` and `halt_after_idx` (both `None` in production runs).
- Run version is identified by the code archive hash (no git repository exists in this project).

## Audit corrections (post-implementation audit, applied 2026-12-13 in a separate working copy)

Source: `PHASE4_POST_IMPLEMENTATION_AUDIT.md` (MJ-1, MJ-2, MJ-3) and the user's ruling on m1. No D01-D24 decision changed except the explicit m1 ruling.

| Item | Change | Where | Tests |
|---|---|---|---|
| m1 (ruling) | The K-th (third) consecutive missing session halts the run at the start of that session, **before** a third stale mark exists: at most two stale-mark events and two stale-flagged ledger rows; no ledger row for the halting session; a valid close on the third session is processed normally. Refines D15b; nothing else in D15 changes. | `engine.py` step 0 (the old post-hoc `worst >= K` check was removed) | `test_m1_*` (4), `test_k3_*`, `test_orphan_resolved_on_third_session_*` |
| MJ-1 | Fields of metric families classified `suppressed` are omitted from `metrics.json` (listed under `omitted_metric_fields`); classification: with stale-marked valuation the path-dependent families are `suppressed` and the other families `valid` (completed) or `diagnostic_only` (incomplete); an incomplete run without stale marks is entirely `diagnostic_only`. Clean runs are unchanged byte for byte. | `metrics.py` (`FAMILY_FIELDS`, `reliability`, `apply_reliability`), `phase4_run.py` | `test_apply_reliability_*`, `assert_suppressed_fields_absent` in the integration tests |
| MJ-2 | Strict allow-list (exact sections/keys), every result-affecting value pinned, mandatory base config (and its recorded Phase 3B hash), approved-file hash anchored in source (`APPROVED_PHASE4_CONFIG_SHA256`), duplicate YAML keys rejected, effective evaluation parameters recorded in each run manifest. Values of `config/phase4.yaml` unchanged. | `phase4_config.py`, `phase4_run.py` | adversarial tests in `test_phase4_config.py` and `test_phase4_integration.py` |
| MJ-3 | `results/phase4_registry.jsonl` was appended (records 1-2 byte-identical): an `unregistered_execution_round` record and a `registry_correction` record; narrative in `results/phase4_execution_history.md`. New records carry `execution_round`, `execution_rounds_total_including_this`, `unregistered_prior_rounds` and `configurations_examined` = distinct configuration hashes. | `phase4_run.registry_context`, results files | `test_registry_*`, `test_registry_correction_is_append_only_*` |

Implementation note on m1: because the halting session is not processed, cash events of that session (dividends, fills of other legs, borrow) are not booked; leg and dividend reporting for open legs therefore runs through the last processed session, as D14d already specifies.

## Closure-readiness pass (applied 2026-12-13 in a second separate working copy)

No D01-D24 decision, parameter or methodology changed. Only D21 operational protection was strengthened and tests were added.

| Item | Change | Where | Tests |
|---|---|---|---|
| D21 run-history / rerun protection | The registry, not the existence of an output directory, decides whether a universe was already run. A run is refused (`RerunRefused`) when the universe has a registered execution, when the `run_id` is already registered for it, or when the registry is malformed, truncated or its four historical records were altered (anchored by per-line SHA-256 in source). An existing output directory still raises `FileExistsError`. A deliberate new execution needs a new `run_id` plus a recorded authorization (`--rerun-authorization`) naming exactly the registered runs it supersedes, a reason and an author; it is published under `results/phase4_rerun/<run_id>/<universe>` (never over the original path) and a `rerun_authorization` record is appended before the execution record. The registry stays append-only; no historical record was touched. | `phase4_run.py` (`read_registry`, `check_rerun_guard`, `run_universe`), `scripts/run_phase4.py` | `tests/test_phase4_rerun_guard.py` |
| N4 exposure family | Direct integration test on the published `metrics.json` (resolved-orphan and incomplete runs): none of the eight exposure fields is present, while a clean control run publishes all eight. | `tests/test_phase4_integration.py` | verified to fail under a valid mutant that disables exposure-family removal |
| Remaining test gaps | Behavioural tests for round-down sizing, sizing from current equity, equality boundaries (entry, target, stop, min notional, gross, single-name, net), 10-slot limit, X-ticker-only blackout, MA-type dividend flagging, R_G, turnover, beta on invested sessions. No implementation defect was found by them. | `tests/test_phase4_closure_gaps.py` | 33 tests |

Known limit of D21: if BOTH the registry file and the output directories are deleted, no in-tree record remains and the guard cannot detect it; the historical records are protected by the in-source line hashes only while the registry file exists with its first record intact.

## Final D21 hardening pass (applied 2026-12-13 in a third separate working copy)

No D01-D24 decision, parameter or methodology changed; this is operational protection of the registry only.

| Item | Change | Where | Tests |
|---|---|---|---|
| Historical-record integrity | Whether a registry is the project's production history is no longer decided by the first record's own fields. Any ONE independent signal triggers verification of the four historical line hashes: any historical line still matching its in-source anchor, or (at `<root>/results`) the frozen Phase 3B candidate pool, or either published baseline manifest. A production registry that is missing, empty, truncated or altered is refused. Synthetic roots match no signal and behave as before. | `phase4_run.py` (`HistoryAnchor`, `PRODUCTION_ANCHOR`, `verify_registry_history`) | `tests/test_phase4_d21_hardening.py` |
| Reserve / publish / complete protocol | (1) under an exclusive registry lock the guard is re-checked and an `execution_reserved` record (plus any `rerun_authorization`) is appended and fsynced; (2) the run is computed and staged; (3) under the lock the reservation is verified open, the stage is renamed into place and the `execution` completion record is appended. Handled failures append `execution_failed`. A killed process leaves an open reservation, which counts as registered, so no rerun is possible even if the output directory is deleted. `scripts/run_phase4.py --recover` (append-only) turns open reservations into `execution` (verified published output, `recovered_completion: true`) or `execution_abandoned`, and terminates a torn trailing record with a hash-bound `registry_torn_write_marker`. A recovered or failed universe still needs a rerun authorization. | `phase4_run.py` | same file |
| Concurrency | `fcntl.flock` on `results/phase4_registry.lock` serialises reservation, publication and recovery across processes; the lock is released by the OS if its holder dies. | `registry_lock` | race tests with 5 and 4 processes |

Limits: the in-source anchors identify the production project only while at least one independent signal survives (a coordinated rewrite of the registry, the frozen pool and both published manifests would not be detected); `--out-root` selects a separate registry namespace by design (dry runs), whose history is not anchored; flock is advisory and assumes a local filesystem; recovery cannot confirm that a reservation owned by another host is dead without `--force-recover`.
