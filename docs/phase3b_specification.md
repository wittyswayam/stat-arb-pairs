# Phase 3B: economic selection (specification, revision 6, final for review)

Status: APPROVED by the user (revision 6); implemented as described in the 'Implementation notes' section at the end.
Phase 3B consumes Phase 3A outputs read-only. It adds no signals, z-scores, positions, costs, execution or
backtesting, and does not change the Engle-Granger, BH, I(1), Johansen or spin-off rules.
No config key is added or changed; algorithmic clarifications are named code constants (section 9).
The implementation uses ONLY the inputs documented in section 1; it has no other file or archive dependency.

## 0. Audit provenance (documentation only; never read by code)
The Phase 3A results were supplied as 9b5dcb4d-phase3a-results.zip, SHA-256
b92dcf6771f1fa2dd29046034582f46a2f373c02cc0dad2191c2005f017dda77. The archive is a transport container, NOT an input.
The extracted phase3a/run_manifest.json of the audited run has SHA-256
dfaa63c78ff1f2133ca8352f374f55ec9e76765ee00d110226c76e7fa789ebea (processing fingerprint 434a9d7d...b65b342,
frozen-methodology hash 0f7a4af1...36c0, config hash c7b9518f...8c27).

## 1. Inputs (all hashed as raw BYTES)
Phase 3A directory (results/phase3a/): run_manifest.json plus the 12 files in its output_sha256. Audited content:
53 FDR candidates (23 primary, 30 expanded).
- fdr_results.csv: universe, window_id, period, group, pair_id, ticker_y, ticker_x, bh_denominator,
  spinoff_excluded, i1_status_pair, eg_p_adjusted, p_reason, q_selection, fdr_reject_selection.
- engle_granger_results.csv: p_adj_bonferroni2, status.
- spread_diagnostics.csv: ols_status, ols_alpha, ols_beta.
- pair_screening.csv: n_obs, n_filled_y, n_filled_x, data_status.
- window_manifest.csv: available, formation_start/_end, trading_start/_end, n_trading_days.
Processed: processed_manifest.json and every file it lists (incl. prices_signal_adj_close.csv, filled_mask.csv).
Other: config/config.yaml (hash must equal run_manifest.json config_file_sha256), config/frozen_methodology.json and
src/statarb/data/dividend_units.py (hash must equal the frozen record).
Phase 3A directory checks (what the manifests record, never a zip): run_status == "completed";
reconciliation_all_match == true; every file in output_sha256 hashes to its recorded value; the observed SHA-256 of
run_manifest.json is recorded (input_manifest_sha256). Enforcing a specific value is optional via the documented flag
--expect-phase3a-manifest-sha256 (mismatch = hard stop); by default the value is recorded, not enforced.
Join key everywhere: (universe, window_id, pair_id). A duplicate or missing key is a hard stop.
Candidate set: fdr_reject_selection == True. Candidate counts are recomputed from fdr_results.csv and reported next to
the audited 23 / 30; a mismatch is a hard stop. For every candidate eg_p_adjusted must equal p_adj_bonferroni2
(rtol 1e-12).

## 2. Per-pair definitions (formation window only; orientation Y = alphabetically first ticker of pair_id "Y|X")
S1 Observations: 504 valid formation observations; 252 in each half (sessions 1-252 and 253-504). Phase 2
   forward-filled prices are valid and their counts are reported; no further filling, interpolation or dropping.
S2 Coefficient check: refit static OLS with intercept on the same 504 log signal prices; compare with ols_alpha and
   ols_beta using rtol=1e-8, atol=1e-10. Any mismatch is a HARD STOP of the whole run; refitted values are never used.
S3 Spread s_t = log Y_t - ols_alpha - ols_beta * log X_t (Phase 3A parameters).
S4 Half-life: ds_t = a + b*s_(t-1) + e over 503 observations (intercept included); valid only if -1 < b < 0;
   hl_sessions = -ln(2)/ln(1+b) in TRADING SESSIONS (daily bars; no calendar-day conversion); pass iff
   3 <= hl_sessions <= 60 (inclusive). Config keys half_life_min_days / half_life_max_days keep their names and are
   read as sessions. No significance requirement.
S5 Zero crossings >= 12: sign sequence with exact zeros as zero; consecutive zeros form one run; leading and trailing
   zero runs are ignored; one crossing is counted when the nonzero signs on either side differ. A zero touch followed by
   the same sign is not a crossing.
S6 Hedge ratio: ols_beta > 0 (hard filter).
S7 Drift <= 0.30: independent static OLS with intercept on sessions 1-252 and 253-504;
   drift = abs(beta_half2 / beta_half1 - 1); beta_half1 <= 0 or abs(beta_half1) <= 1e-8 makes drift invalid
   (reason recorded, filter fails). Both half betas are always recorded. No reversed-orientation drift.
S8 Every criterion is evaluated for every candidate (no short-circuiting). eligible = S1..S7 all pass.

## 3. Funnel and failure reporting
3.1 ALL funnel and failure counts are PAIR-WINDOW OBSERVATIONS (one row of economic_filters.csv = one count), never
    distinct pair identities; every such file carries count_unit = "pair_window_observation".
3.2 Sequential funnel (a stage counts pairs passing that stage AND all earlier stages):
    FDR candidates -> observation-valid -> coefficient-check passed -> half-life passed -> zero-crossing passed
    -> positive-beta passed -> drift passed -> eligible -> selected.
    The coefficient-check stage always equals the previous stage (a failure aborts the run); "eligible" equals the
    drift-passed count; "selected" follows the ticker rule and the cap.
3.3 Individual failure counts are NON-MUTUALLY-EXCLUSIVE and labelled so.

## 4. Pool construction (per universe and window, independently)
Order eligible pairs by p_adj_bonferroni2 ascending, then pair_id ascending (ASCII, case-sensitive). Greedy pass:
accept a pair only if neither ticker is used by an accepted pair; stop at 20 (selection.max_pairs). Output an ordered
pool (pool_rank 1..n). Zero-pair windows hold cash and their share is reported. Simultaneous-position limits and
entry priority belong to Phase 4.

## 5. Primary-versus-expanded comparison (descriptive; the universes are never pooled)
- A = primary set, B = expanded set. overlap = |A ∩ B|; primary_only = |A \ B|; expanded_only = |B \ A|;
  n_union = |A ∪ B|; jaccard = overlap / n_union. If n_union = 0 the Jaccard is UNDEFINED: blank, with
  jaccard_defined = false (never reported as 0 or 1).
- Pair-window measure: elements are (window_id, pair_id) tuples. Distinct-pair measure: elements are pair_id values; a
  pair_id counts once per scope even if it appears in several windows. The two measures are written in separate files or
  separate rows (unit column) and never combined.
- Scopes: individual windows (pair-window measure only), train, validation, test, and all_periods. all_periods
  combines periods, not universes.
- Differences are always expanded minus primary. Beta and drift comparisons use only pair-windows that are candidates in
  both universes; they come from the same computation and must be IDENTICAL (exact equality, NaN equals NaN); any
  difference stops the run.

## 6. IVV|SPY (retained in the main selection; descriptive only)
IVV|SPY stays in the main selection under the existing methodology; no exclusion rule is added. Reports:
6.1 Contribution of pair_id == "IVV|SPY" to candidate counts, eligible counts and pools.
6.2 Sensitivity: after the main pool files are written, remove ONLY the exact pair "IVV|SPY" from each universe and
    window's eligible set and rerun the same ranking, ticker-exclusivity rule and cap. Removal can free the IVV and SPY
    ticker slots, so a pool can change by more than that one pair; this is shown, not suppressed. Nothing feeds back
    into the main selection. A primary-versus-expanded comparison with and without IVV|SPY is reported with the full
    set-comparison columns.

## 7. Out-of-sample persistence (separate command, report-only)
7.1 Separate command (run_phase3b_oos.py), run only after the selection command (run_phase3b.py) has finished. The
    selection command writes candidate_pool.csv and records its SHA-256 (candidate_pool_sha256) in its run_manifest.json.
7.2 The OOS command verifies the pool hash against that manifest and the file before running; on a mismatch it stops.
    It writes only to results/phase3b_oos/ and never modifies candidate_pool.csv, the selection run_manifest.json or any
    selection output (verified by hashing before and after).
7.3 Population: pool pairs only. Spread over the 126-session trading window using the formation ols_alpha and ols_beta
    (no refit). ADF (regression c, autolag aic) and KPSS (regression c, nlags auto), descriptive only.
7.4 Availability is evaluated per (universe, window_id) over the 30 available windows, using n_trading_days from
    Phase 3A window_manifest.csv, and is recorded in oos_window_availability.csv separately from pair-level results.
    No window is shortened, truncated or subsampled.
    - n_trading_days > 126 for ANY available window: HARD STOP before any OOS output is written (no truncation, no
      selection of observations). (Audited data: 28 windows = 126, train-15 = 123, test-09 = 121, none above 126.)
    - If the number of panel sessions in a window's trading span differs from n_trading_days: HARD STOP.
    - n_pool_pairs = 0 -> window_status "no_selected_candidates" (takes precedence over the session count, e.g. train-15
      with 123 sessions); no pair-level rows are created.
    - n_pool_pairs > 0 and n_trading_days < 126 -> "unavailable_insufficient_trading_observations"; pair-level rows are
      written with status "unavailable" and reason "<n> trading observations < 126" (e.g. test-09, 121 sessions).
    - n_pool_pairs > 0 and n_trading_days == 126 (exactly 126) -> "available"; pair-level results require all 126
      observations finite and positive; a pair-level shortfall is recorded in that row's status and reason, not in the
      window status, and is not a hard stop.
7.5 It never affects eligibility, ranking or selection.

## 8. Integrity and hashing
8.1 Selection command: hashed before AND after (must be identical; both recorded): Phase 3A run_manifest.json and its 12
    listed outputs; processed_manifest.json and every file it lists; config.yaml; frozen_methodology.json;
    dividend_units.py. The Phase 3A manifest's own observed hash is recorded as input_manifest_sha256. Outputs: every file
    written to results/phase3b/ except run_manifest.json is listed with its SHA-256 in run_manifest.json -> output_sha256.
8.2 OOS command: hashed before AND after: every file in results/phase3b/ (all output_sha256 files plus the selection
    run_manifest.json, whose hash is recorded as selection_manifest_sha256) and the inputs it reads (Phase 3A
    window_manifest.csv and spread_diagnostics.csv, processed_manifest.json, prices_signal_adj_close.csv). Outputs:
    oos_window_availability.csv and oos_persistence.csv are listed in oos_run_manifest.json -> output_sha256.
8.3 A manifest never lists its own hash. Nothing reads validation or test outcomes to choose anything. No zip or other
    archive is read by either command.

## 9. Named code constants (config unchanged)
RTOL=1e-8, ATOL=1e-10, MIN_FORMATION_OBS=504, MIN_HALF_OBS=252, HL_REGRESSION_OBS=503, BETA_NEAR_ZERO=1e-8,
OOS_REQUIRED_OBS=126. Thresholds 3, 60, 12, 0.30 and 20 are read from config.

## 10. Output schemas
Column order as listed. Counts are integers, flags booleans, floats full precision, blank = undefined.

### 10.1 Selection run (results/phase3b/)
economic_filters.csv - one row per FDR candidate (universe, window_id, pair_id):
  universe, window_id, period, group, pair_id, ticker_y, ticker_x, p_adj_bonferroni2, q_selection, i1_status_pair,
  n_filled_y, n_filled_x, n_formation_obs, n_half1_obs, n_half2_obs, obs_pass, ols_alpha_3a, ols_beta_3a, alpha_refit,
  beta_refit, alpha_abs_diff, beta_abs_diff, coef_check_pass, hl_b, hl_intercept, hl_sessions, hl_status, hl_pass,
  zero_crossings, n_zero_runs, zc_pass, beta_full, beta_pos_pass, beta_half1, beta_half2, drift, drift_status,
  drift_reason, drift_pass, eligible, fail_reasons
funnel_by_window.csv - one row per (universe, window_id), the 30 available windows:
  count_unit, universe, window_id, period, n_fdr_candidates, n_obs_valid, n_coef_pass, n_hl_pass, n_zc_pass,
  n_beta_pos_pass, n_drift_pass, n_eligible, n_selected
funnel_by_period.csv - one row per (universe, scope in train|validation|test|all_periods):
  count_unit, universe, scope, n_windows, n_fdr_candidates, n_obs_valid, n_coef_pass, n_hl_pass, n_zc_pass,
  n_beta_pos_pass, n_drift_pass, n_eligible, n_selected
filter_failure_counts_by_window.csv - one row per (universe, window_id):
  count_unit, universe, window_id, period, n_obs_fail, n_hl_fail, n_zc_fail, n_beta_fail, n_drift_fail, overlap_note
  (overlap_note = non_mutually_exclusive)
filter_failure_counts_by_period.csv - one row per (universe, scope):
  count_unit, universe, scope, n_windows, n_obs_fail, n_hl_fail, n_zc_fail, n_beta_fail, n_drift_fail, overlap_note
pair_selection_log.csv - one row per eligible pair-window (universe, window_id, pair_id):
  universe, window_id, pair_id, eligible_rank, disposition (selected | skipped_ticker_used_by:<pair_id> | skipped_cap)
candidate_pool.csv - one row per selected pair-window, sorted by universe, window_id, pool_rank:
  universe, window_id, period, pool_rank, pair_id, ticker_y, ticker_x, group, p_adj_bonferroni2, q_selection,
  hl_sessions, zero_crossings, beta_full, beta_half1, beta_half2, drift
pool_summary.csv - one row per (universe, window_id), all 30 windows:
  universe, window_id, period, n_pool, zero_selection, n_ticker_skipped, n_cap_skipped

### 10.2 Comparison files (definitions in section 5)
pool_comparison_obs_by_window.csv - one row per window_id (30 windows, empty pools included); elements are the
  (window_id, pair_id) pool members of that window:
  window_id, period, n_primary, n_expanded, n_union, overlap, primary_only, expanded_only, jaccard, jaccard_defined
pool_comparison_obs_by_period.csv - one row per scope (train, validation, test, all_periods); elements are
  (window_id, pair_id) tuples over the scope's windows:
  scope, n_windows, n_windows_primary_nonempty, n_windows_expanded_nonempty, n_primary, n_expanded, n_union, overlap,
  primary_only, expanded_only, jaccard, jaccard_defined
pool_comparison_distinct_by_period.csv - one row per scope (train, validation, test, all_periods); elements are
  pair_id values in the pool of any window of the scope (a pair counts once per scope):
  scope, n_primary_pairs, n_expanded_pairs, n_union_pairs, overlap_pairs, primary_only_pairs, expanded_only_pairs,
  jaccard, jaccard_defined, primary_only_list, expanded_only_list (sorted, semicolon-joined)
pool_comparison_pairs.csv - one row per (window_id, pair_id) that is an FDR candidate in at least one universe
  (eligible or not); differences = expanded minus primary, blank unless a candidate in both, and exactly zero when present:
  window_id, period, pair_id, group, candidate_primary, candidate_expanded, eligible_primary, eligible_expanded,
  in_pool_primary, in_pool_expanded, beta_full_primary, beta_full_expanded, beta_full_diff, beta_half1_primary,
  beta_half1_expanded, beta_half1_diff, beta_half2_primary, beta_half2_expanded, beta_half2_diff, drift_primary,
  drift_expanded, drift_diff
candidate_stage_comparison.csv - elements from fdr_results.csv with fdr_reject_selection == True (before any economic
  filter). unit = pair_window_observation: one row per window_id plus one row per period scope (30 + 4 rows);
  unit = distinct_pair: one row per period scope only (4 rows). The two kinds are never merged:
  unit, scope_type (window | period), scope, n_primary, n_expanded, n_union, overlap, primary_only, expanded_only,
  jaccard, jaccard_defined

### 10.3 IVV|SPY reports (descriptive)
ivv_spy_contribution.csv - one row per (universe, scope_type, scope), scope = window_id, a period or all_periods:
  universe, scope_type, scope, period, n_fdr_candidates, n_fdr_candidates_ivv_spy, n_eligible, n_eligible_ivv_spy,
  n_pool, n_pool_ivv_spy, share_candidates_ivv_spy, share_pool_ivv_spy (blank when the denominator is 0)
sensitivity_ivv_spy_pools.csv - one row per (universe, window_id):
  universe, window_id, period, n_pool_main, n_pool_without_ivv_spy, pool_main, pool_without_ivv_spy (ordered,
  semicolon-joined pair_ids), pairs_added_when_removed, changed, zero_selection_main, zero_selection_without_ivv_spy
sensitivity_ivv_spy_comparison.csv - same row kinds as candidate_stage_comparison.csv (pair_window_observation:
  30 window rows + 4 period rows; distinct_pair: 4 period rows); "main" = pools including IVV|SPY, "without" = pools
  after the section 6.2 rerun; set definitions as in section 5:
  unit, scope_type, scope,
  n_primary_main, n_expanded_main, n_union_main, overlap_main, primary_only_main, expanded_only_main, jaccard_main,
  jaccard_defined_main,
  n_primary_without, n_expanded_without, n_union_without, overlap_without, primary_only_without, expanded_only_without,
  jaccard_without, jaccard_defined_without

### 10.4 Manifest (selection)
run_manifest.json: Phase 3A directory checks (run_status, reconciliation_all_match, per-file hash results), input hashes
  before and after (bytes), inputs_unchanged, input_manifest_sha256, constants, library versions, run status,
  candidate_pool_sha256, output_sha256 (every output except the manifest itself).

### 10.5 OOS command (results/phase3b_oos/)
oos_window_availability.csv - one row per (universe, window_id), the 30 available windows:
  universe, window_id, period, n_trading_days, n_pool_pairs, window_status
  (no_selected_candidates | unavailable_insufficient_trading_observations | available)
oos_persistence.csv - one row per pool pair-window in windows with n_pool_pairs > 0:
  universe, window_id, period, pool_rank, pair_id, n_trading_days_window, n_expected, n_obs, status, reason, adf_stat,
  adf_p, adf_lags, adf_nobs, adf_crit_5, kpss_stat, kpss_p, kpss_lags, kpss_crit_5, warnings
oos_run_manifest.json: own inputs, verified candidate_pool_sha256, selection_manifest_sha256, window-level availability
  counts, selection files hashed before and after with selection_files_unchanged, output_sha256 (the two CSVs, not itself).

---

# Implementation notes (added with the implementation; not part of the approved revision 6 text)

Code map: `selection/phase3b.py` (selection), `selection/phase3b_oos.py` (OOS), `selection/phase3b_io.py` (hashing, Phase 3A directory
checks, loading), `selection/economic_filters.py` (S1-S8), `selection/pool.py`, `selection/phase3b_compare.py`,
`selection/phase3b_constants.py` (section 9 constants), `stats/halflife.py`, `stats/spread_metrics.py`,
`scripts/run_phase3b.py`, `scripts/run_phase3b_oos.py`.

## Commands
    python scripts/run_phase3b.py [--outdir DIR] [--expect-phase3a-manifest-sha256 HEX] [--overwrite]
    python scripts/run_phase3b_oos.py [--selection-dir DIR] [--oos-outdir DIR] [--overwrite]
The selection command needs no statsmodels. The OOS command needs statsmodels (ADF/KPSS) and stops with exit code 2 without it.
Exit codes: 0 completed, 1 config error, 2 statsmodels missing (OOS), 4 hard stop.

## Intentional implementation choices (not dictated by revision 6)
1. Overwrite protection: each command refuses to write into a directory that already holds its outputs unless `--overwrite` is given.
   The selection outdir may not be the Phase 3A, processed or OOS directory; the OOS outdir may not be the selection, Phase 3A or processed directory.
2. OOS also requires that the selection manifest's `input_manifest_sha256` equals the SHA-256 of the Phase 3A `run_manifest.json` present now.
3. Pool loop checks the cap before the ticker rule; a ticker skip names the best-ranked accepted pair holding a blocked ticker.
4. `candidate_pool.csv` is written sorted by universe, window_id, pool_rank as plain ascending sorts (so "expanded" precedes "primary" and
   window ids sort lexicographically). Other files use universe order primary, expanded and window-manifest order.
5. S1 failure (see "S1 interpretation" below): S2, S4, S5 and S7 are NOT EVALUATED; they are not failures of those filters.
6. Refit uses `cointegration.ols_hedge`, the function Phase 3A used; values are bit-identical when inputs are.
7. Pair-level OOS shortfall (non-finite or non-positive trading-window price) -> row status `unavailable` (as revision 6 7.4 requires), reason
   "<n> valid trading observations < 126 (non-finite or non-positive price in the trading window)", `n_obs` = number of good observations,
   ADF/KPSS columns blank; the window status stays `available` and the run does not stop. ADF/KPSS failures -> status `test_failed` with reason; otherwise status `ok`. Window statuses as in 7.4.
8. Selection manifest: `phase3a_directory_checks` includes `output_hash_results` (per-file true/false), `manifest_sha256_enforced`, and
   `expected_manifest_sha256`. `run_timestamp_utc`, Python and platform strings are recorded and are the only non-deterministic manifest fields;
   all CSV outputs are deterministic and byte-identical on rerun (tested).
9. In `economic_filters.csv`, `drift_status` is `ok`, `invalid_beta_half1`, `invalid_beta_half2` or (S1 failure) `not_evaluated_obs_invalid`; `fail_reasons` is a semicolon-joined list.
10. Share columns in `ivv_spy_contribution.csv` are blank when the denominator is zero.

## S1 interpretation: "not evaluated" versus "failed" (revision 6 section 2, S8)
S8 requires every criterion to be evaluated for every candidate without short-circuiting. S2 (refit), S4 (half-life), S5 (zero crossings) and S7
(split-half drift) are defined on the full 504 valid formation observations (252 per half). When S1 fails, those quantities are undefined, and
computing them on a reduced sample would be a different methodology, so no approved threshold or definition is altered. The code therefore:
- evaluates every criterion that CAN be evaluated: S1 itself, and S6 (it needs only the Phase 3A `ols_beta`), whose result and
  `beta_nonpositive` reason are recorded even when S1 fails (`fail_reasons` = `obs` or `obs;beta_nonpositive`);
- marks S2/S4/S5/S7 as not evaluated: values blank (`alpha_refit`, `beta_refit`, `alpha_abs_diff`, `beta_abs_diff`, `hl_*`, `zero_crossings`,
  `n_zero_runs`, `beta_half1/2`, `drift` are empty, never a sentinel such as -1), `hl_status` and `drift_status` = `not_evaluated_obs_invalid`
  (`drift_reason` explains it). The boolean flags `coef_check_pass`, `hl_pass`, `zc_pass`, `drift_pass` are `false` ("did not pass"), so the
  sequential funnel stays monotone; the status columns (and a blank `zero_crossings`) identify these rows as not evaluated rather than failed;
- keeps the candidate ineligible, with `fail_reasons` starting `obs`;
- counts failures only where the filter was evaluated: `n_hl_fail`, `n_zc_fail` and `n_drift_fail` exclude S1-failed candidates, while `n_obs_fail`
  counts them, and `n_beta_fail` counts every candidate (S6 is always evaluable). Hence `n_fdr_candidates = n_obs_valid + n_obs_fail` in every
  row, and S1-failed candidates are not double-counted as half-life, crossing or drift failures. As already specified, individual failure counts
  remain non-mutually-exclusive (a candidate can fail several evaluated filters), and the funnel counts remain sequential pass counts.
- A refit mismatch (S2) remains a hard stop and is checked only where S1 passed, because only then is the refit defined.
Because `zero_crossings` can be blank, that column is float in a file that contains any not-evaluated row; it is integer-valued when present.

## OOS input snapshot verification
Before any OOS output is created the command verifies: the selection manifest has `inputs_unchanged == true`; its `inputs_sha256_before` equals
`inputs_sha256_after` (non-empty); and the CURRENT `io.hash_inputs(paths)` (Phase 3A manifest and outputs, processed manifest and every file it
lists, config, frozen methodology file, classifier) equals `inputs_sha256_before`. Any difference is a hard stop naming the differing inputs. The OOS
manifest records `selection_input_snapshot_verified` and `n_selection_inputs_verified`. This sits after the pool-hash and selection-output-hash checks.

## Schema verification
`tests/test_phase3b_pipeline.py` contains the section 10 column lists copied verbatim from revision 6 and asserts exact name and order for
every selection CSV including `economic_filters.csv`, and both OOS CSVs.
It also checks integer count columns, boolean flags, `count_unit = pair_window_observation`, row counts, period-scope sums, and non-exclusive failure counts.

## What this document and the tests do NOT cover
- Real statsmodels behaviour: ADF/KPSS in the OOS tests are stand-ins (`tests/fake_statsmodels.py`); real-statsmodels tests (9) are skipped where
  statsmodels is not installed and have only been run by the user on Windows (Python 3.12.10, statsmodels 0.15.0).
- No production data was processed; real Phase 3A results were not available to the tests. Test data are synthetic and labelled so.
- Section 0 provenance values (archive hash, manifest hash) are documentation only; the code never reads them. Hash values for the audited run are
  enforced only if `--expect-phase3a-manifest-sha256` is passed.
- Dtypes of `economic_filters.csv` float columns and of the OOS CSVs are only partly asserted (flags, key counts); names and order are fully asserted.
- Verbatim copies in the tests were transcribed from the revision 6 text by the same author as the code; they are not an independent review.
- Windows-specific behaviour (line endings, paths) of the new commands is untested; CSVs are written with "\n" line terminators.
- No Phase 4 functionality exists.
