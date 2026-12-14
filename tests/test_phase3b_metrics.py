"""Phase 3B pure metric tests. All data here is SYNTHETIC."""
import math

import numpy as np
import pytest

from statarb.selection import economic_filters as ef
from statarb.selection import phase3b_constants as K
from statarb.selection.phase3b_io import CoefficientMismatchError
from statarb.stats import halflife as hl
from statarb.stats import spread_metrics as sm

FILT = {"half_life_min_days": 3, "half_life_max_days": 60, "min_zero_crossings": 12, "max_hedge_ratio_drift": 0.30, "require_positive_hedge_ratio": True}


def test_half_life_exact_ar_example():
    s = [0.0]
    for _ in range(40):
        s.append(0.9 * s[-1] + 1.0)  # ds = 1 - 0.1*s  -> b = -0.1
    r = hl.half_life_ar1(np.array(s))
    assert r["status"] == "ok" and r["b"] == pytest.approx(-0.1, abs=1e-9) and r["intercept"] == pytest.approx(1.0, abs=1e-8)
    assert r["hl_sessions"] == pytest.approx(-math.log(2) / math.log(0.9))


@pytest.mark.parametrize("series", [np.arange(50.0), np.cumsum(np.ones(50)) ** 2, np.tile([1.0, -1.0], 25) * np.arange(1, 51)])
def test_half_life_invalid_b(series):
    r = hl.half_life_ar1(series)
    assert r["status"] in ("invalid_b", "constant") and not np.isfinite(r["hl_sessions"])


def test_half_life_constant_and_expected_obs():
    assert hl.half_life_ar1(np.ones(30))["status"] == "constant"
    rng = np.random.default_rng(0)
    assert hl.half_life_ar1(rng.normal(size=100), expected_obs=503)["status"] == "insufficient_observations"


def test_within_bounds_inclusive():
    assert hl.within_bounds(3.0, 3, 60) and hl.within_bounds(60.0, 3, 60)
    assert not hl.within_bounds(2.999, 3, 60) and not hl.within_bounds(60.001, 3, 60) and not hl.within_bounds(float("nan"), 3, 60)


@pytest.mark.parametrize("seq,want", [([1, -1, 1, -1], (3, 0)), ([1, 0, 1, -1], (1, 1)), ([1, 0, -1], (1, 1)), ([1, 0, 0, 0, -1], (1, 1)),
                                       ([0, 0, 1, -1, 0], (1, 2)), ([0, 0, 0], (0, 1)), ([1, 1, 1], (0, 0)), ([1, 0, 1, 0, 1], (0, 2))])
def test_zero_crossings(seq, want):
    assert sm.count_zero_crossings(np.array(seq, float)) == want


def test_drift_cases():
    assert sm.hedge_ratio_drift(1.0, 1.3, 1e-8)[0] == pytest.approx(0.3)
    assert sm.hedge_ratio_drift(1.0, 0.7, 1e-8)[0] == pytest.approx(0.3)
    for b1 in (0.0, -1.0, 1e-8):
        d, st, _ = sm.hedge_ratio_drift(b1, 1.0, 1e-8)
        assert st == "invalid_beta_half1" and np.isnan(d)
    assert sm.hedge_ratio_drift(1.1e-8, 1.0, 1e-8)[1] == "ok"
    assert sm.hedge_ratio_drift(1.0, float("nan"), 1e-8)[1] == "invalid_beta_half2"


def _pair(seed=1, phi=0.85, beta=0.8, n=504):
    rng = np.random.default_rng(seed)
    lx = np.cumsum(rng.normal(0, 0.01, n)) + 4.0
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, 0.01)
    return beta * lx + 0.3 + s, lx


def _ab(ly, lx):
    from statarb.stats import cointegration as cg
    r = cg.ols_hedge(ly, lx)
    return r["alpha"], r["beta"]


def test_evaluate_candidate_eligible_and_no_short_circuit():
    ly, lx = _pair()
    a, b = _ab(ly, lx)
    r = ef.evaluate_candidate(ly, lx, a, b, FILT)
    assert r["obs_pass"] and r["coef_check_pass"] and r["hl_pass"] and r["zc_pass"] and r["beta_pos_pass"] and r["drift_pass"] and r["eligible"]
    assert 3 <= r["hl_sessions"] <= 60 and r["zero_crossings"] >= 12
    # fails positive beta AND everything else is still evaluated
    ly2, lx2 = -ly, lx
    a2, b2 = _ab(ly2, lx2)
    r2 = ef.evaluate_candidate(ly2, lx2, a2, b2, FILT)
    assert not r2["beta_pos_pass"] and not r2["eligible"] and np.isfinite(r2["drift"] if r2["drift_status"] == "ok" else 0.0)
    assert r2["zero_crossings"] >= 0 and "hl_sessions" in r2


def test_coefficient_tolerance_edges():
    ly, lx = _pair()
    a, b = _ab(ly, lx)
    ef.evaluate_candidate(ly, lx, a * (1 + 5e-9), b * (1 + 5e-9), FILT)           # inside rtol 1e-8
    with pytest.raises(CoefficientMismatchError):
        ef.evaluate_candidate(ly, lx, a, b * (1 + 1e-6), FILT)
    with pytest.raises(CoefficientMismatchError):
        ef.evaluate_candidate(ly, lx, a + 1e-6, b, FILT)


def test_s1_failure_not_evaluated_is_distinct_from_failure():
    ly, lx = _pair()
    a, b = _ab(ly, lx)
    ly[100] = np.nan
    r = ef.evaluate_candidate(ly, lx, a, b, FILT)
    assert not r["obs_pass"] and not r["eligible"] and r["fail_reasons"] == "obs"
    ne = K.NOT_EVALUATED
    assert r["hl_status"] == ne and r["drift_status"] == ne
    for k in ("hl_b", "hl_intercept", "hl_sessions", "zero_crossings", "n_zero_runs", "alpha_refit", "beta_refit", "beta_half1", "beta_half2", "drift"):
        assert np.isnan(r[k]), k
    assert r["beta_pos_pass"] is True and r["beta_full"] == a * 0 + b      # S6 needs only the Phase 3A beta: evaluated
    # S6 still evaluated when S1 fails
    r2 = ef.evaluate_candidate(ly, lx, a, -abs(b), FILT)
    assert r2["beta_pos_pass"] is False and r2["fail_reasons"] == "obs;beta_nonpositive"
    # a genuinely evaluated failure is NOT marked not-evaluated
    s = np.arange(504.0)
    ly3, lx3 = 0.8 * lx + s * 0.0 + np.linspace(0, 5, 504), lx
    a3, b3 = _ab(ly3, lx3)
    r3 = ef.evaluate_candidate(ly3, lx3, a3, b3, FILT)
    assert r3["obs_pass"] and r3["hl_status"] != ne and r3["drift_status"] != ne and np.isfinite(r3["zero_crossings"])


def test_constants():
    assert (K.RTOL, K.ATOL, K.MIN_FORMATION_OBS, K.MIN_HALF_OBS, K.HL_REGRESSION_OBS, K.OOS_REQUIRED_OBS) == (1e-8, 1e-10, 504, 252, 503, 126)
