# Validation report (v4: statistical validation and research-readiness review)

Scope: validation and documentation only. No backtest, no production pipeline run, no historical output regenerated, no
statistical threshold, filter, window, universe or classifier changed. The only code-tree addition is a test module
(`tests/test_independent_validation.py`); no source file under `src/`, `config/`, `data/` or `results/` was modified.

## 1. Environment and test results

| Item | Value |
|---|---|
| Interpreter | Python 3.13.18 (isolated venv, `--system-site-packages`) |
| Libraries | numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, **statsmodels 0.15.0**, patsy 1.0.3, pytest 9.1.1 |
| Historical run (manifest) | Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0 (statsmodels version identical) |
| Install note | `pip install "statsmodels>=0.14.1"` into the venv worked; only statsmodels and its dependencies were newly installed |

| Command (`PYTHONDONTWRITEBYTECODE=1 <venv python> -m pytest -q -rs -W default -p no:cacheprovider ...`) | Result |
|---|---|
| `tests/test_phase3a_statsmodels.py` (the 9 real-statsmodels tests) | **9 passed**, 0 skipped, 0 warnings |
| `tests/test_independent_validation.py` (new) | **80 passed** |
| whole suite, statsmodels installed | **581 passed**, 0 skipped, 0 failed, 0 warnings |
| whole suite, plain environment without statsmodels | 559 passed, **22 skipped** (9 + 13 need statsmodels), 0 failed |

The 22 skips in the plain environment are skips, not passes; they pass only where statsmodels is installed. Orchestration and
pipeline tests (`test_phase3a_orchestration_mock.py`, `test_phase3a_parsing_mock.py`, parts of `test_phase3b_pipeline.py`) use
stand-in statistics by design and test plumbing only; they are not statistical evidence.

## 2. Verification categories

### (a) Independently recomputed and verified (new tests, different code path from production)

| Calculation | Independent route | Result |
|---|---|---|
| Benjamini-Hochberg q-values | `scipy.stats.false_discovery_control`; denominator m via padding with p = 1 | agree to 1e-15 |
| Pair p = min(1, 2 min p) | closed form | exact |
| OLS alpha, beta, spread, R^2, residual std | `np.linalg.lstsq` | agree to 1e-10 |
| Orientation asymmetry | beta(y\|x)·beta(x\|y) = R^2 identity | holds (documents limitation) |
| AR(1) half-life (503 obs, b, intercept, hl) | `lstsq` + closed form; AR(1) truth within finite-sample tolerance | agree to 1e-10 |
| Half-life bounds 3..60 inclusive; invalid b; obs-count guard | boundary cases | as specified |
| Zero crossings and zero runs | sign changes among non-zero signs; 11 hand cases + 20 random integer series with exact zeros | exact |
| Split-half betas | `lstsq` on each 252-session half | agree to 1e-10 |
| Drift = abs(b2/b1 − 1); invalid b1 | hand values | exact |
| Greedy ticker-exclusive pool, cap, tie order | independent greedy loop on 10 random fixtures with p ties | identical |
| Formation/trading window boundaries, 504 formation, 126 blocks, causality, availability | index arithmetic on a synthetic calendar | identical |
| Engle-Granger statistic, both orientations | hand ADF on OLS residuals, AIC lag selection | agree to 1e-9 (real `coint`) |
| ADF statistic and AIC lag | hand regression | agree to 1e-9 (real `adfuller`) |
| KPSS statistic (nlags 0, 5, 12) | hand Bartlett long-run variance | agree to 1e-10 (real `kpss`) |
| Johansen eigenvalues, trace, max-eigenvalue, normalised beta (det_order 0, k_ar_diff 1) | hand reduced-rank computation | agree to 1e-8 (real `coint_johansen`) |

### (b) Code-reviewed, covered by existing tests, but not independently recomputed

- MacKinnon p-values and critical values (EG, ADF), KPSS p-value look-up, Johansen critical values: statsmodels tables; only the
  wrapper code and parsing were reviewed. Not reproduced.
- I(1) screening and failed-test handling, BH denominator (111 / 175), p = 1.0 for excluded / unavailable pairs, `q_selection`
  vs `q_ungated_descriptive` separation, primary/expanded separation, spin-off eligibility: code read against the spec and
  exercised by existing tests (some with stand-ins); no separate recomputation from raw data.
- Phase 3B OLS re-fit tolerance check (RTOL 1e-8 / ATOL 1e-10), OOS fixed-parameter evaluation (formation alpha/beta, no refit,
  126-session cap): code reviewed against spec rev 6; covered by existing pipeline tests.
- Integrity and repair mechanisms (below): reviewed and covered by the existing tests listed there.

### (c) Not verified

- Historical numerical results (selection tables, OOS p-values) were **not recomputed** here; no production pipeline was run.
- Raw data quality, Yahoo adjusted-price correctness, corporate-action classification beyond what existing tests cover.
- Concurrent runs, Windows-specific publication behaviour (the fallback path is tested by simulation on Linux only).
- Any profitability or trading behaviour: no evidence exists.

## 3. Integrity and repair mechanisms (reviewed; verified by existing tests, all passing)

| Mechanism | Evidence |
|---|---|
| Missing / malformed / mismatching provenance fails closed; missing file fails even with no record | `test_upstream_provenance.py` (`test_check_*`, `test_*_stops_*`, `test_*_fails_closed_*`) |
| Legacy compatibility: absent `supplementary_inputs` = legacy (hashes labelled "observed now"); present-but-null/non-object = error | `test_supplementary_block_distinguishes_absent_null_and_malformed`, `test_legacy_manifests_*` |
| Input change or deletion during execution refuses publication | `test_*_input_change_during_*`, `test_*_input_deleted_during_staging_*` |
| Staged verification (manifest vs hashes, corrupted/extra staged file refused) | `test_staged_*`, `test_unexpected_extra_staged_file_is_refused` |
| Atomic publication (`renameat2` exchange), fallback, failure restore, post-publication rollback | `test_exchange_*`, `test_post_publication_verification_failure_rolls_back`, `test_keyboard_interrupt_*` |
| Interrupted-publication recovery | `test_kill_right_after_atomic_exchange_*`, `test_kill_between_the_two_renames_*`, `test_recover_interrupted_*` |
| R1 default, R2 opt-in separation; frozen classifier unchanged | `test_r2_audit_trail.py`, `test_frozen_methodology.py`, `test_dividend_units.py` |

Known limits: no concurrent-run lock; the fallback two-rename path has a short window (detectable and recoverable); a skipped or
simulated filesystem failure is not a real crash test.

## 4. Defects found

None reproducible. One caveat: during my own experiments a hand Johansen implementation first disagreed with statsmodels at ~1e-5;
the cause was my omission of the unrestricted constant in the short-run regressors (det_order=0), not a production defect. With it
included, agreement is exact (above).

## 5. Documentation corrections

- `docs/phase3a_screening.md` and `docs/phase1_research_design.md` said the statsmodels tests had not been run; they now state the
  v4 result.
- New `docs/research_limitations.md` (implementation vs methodological limitations); README testing/limitations sections updated.
- `REPAIR_REPORT.md` section 14 added; `reports/phase3b_research_report.md` limitations section gets a pointer only. The historical
  numerical content is unchanged.

## 6. Authorship and claims

This project is directed by the researcher; the validation and documentation work was assisted by Claude. Nothing here claims that
the researcher personally wrote every line. No claim of profitability is made.
