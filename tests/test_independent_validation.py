"""INDEPENDENT recomputation of the statistical calculations (validation review, v4).

Every test computes the quantity by a route that does NOT call the production function under test: plain numpy
linear algebra (``np.linalg.lstsq``), scipy (``scipy.stats.false_discovery_control``), or a hand-written textbook
formula, and compares the two. All data are small seeded synthetic fixtures; nothing here reads project data and
nothing here says anything about the research results or about profitability.

Tests marked ``requires_statsmodels`` compare a hand-coded statistic with the REAL statsmodels statistic (no stand-ins).
They are skipped when statsmodels is not installed; a skip is NOT a pass. The MacKinnon / KPSS / Johansen p-values and
critical values are statsmodels look-up tables and are deliberately NOT recomputed here (see docs/validation_report.md).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from statarb.selection import pool as pool_mod
from statarb.selection import windows as win
from statarb.stats import cointegration as cg
from statarb.stats import halflife as hl
from statarb.stats import multiple_testing as mt
from statarb.stats import spread_metrics as sm


# ----------------------------------------------------------------------------------------------- helpers
def _lstsq(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def _ols_ref(y, x):
    b, _ = _lstsq(y, np.column_stack([np.ones(len(x)), x]))
    return float(b[0]), float(b[1])


def _pair(seed, n=504, beta=0.8):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.01, n)) + 4.0
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.9 * e[t - 1] + rng.normal(0, 0.004)
    return 0.3 + beta * x + e, x


# ------------------------------------------------------------------------- BH / FDR (scipy reference)
@pytest.mark.parametrize("seed", range(5))
def test_bh_matches_scipy_false_discovery_control(seed):
    p = np.random.default_rng(seed).uniform(size=57) ** 2
    assert np.allclose(mt.bh_qvalues(p), sps.false_discovery_control(p, method="bh"), rtol=0, atol=1e-15)


def test_bh_denominator_m_equals_padding_with_ones():
    """Production m-denominator == scipy BH on the p-values padded with (m - n) hypotheses of p = 1."""
    p = np.array([0.001, 0.004, 0.02, 0.03, 0.2, 0.5, 0.9])
    m = 111
    ref = sps.false_discovery_control(np.concatenate([p, np.ones(m - len(p))]), method="bh")[: len(p)]
    assert np.allclose(mt.bh_qvalues(p, m=m), ref, rtol=0, atol=1e-15)
    # the denominator matters: the same p-values with m = n give strictly smaller q-values
    assert (mt.bh_qvalues(p) < mt.bh_qvalues(p, m=m)).all()


def test_bh_hand_example_and_nan_treated_as_one():
    # textbook: p=(.01,.02,.03,.04,.05), m=5 -> q_i = min_j>=i p_j*5/j = .05 for all
    assert np.allclose(mt.bh_qvalues([0.01, 0.02, 0.03, 0.04, 0.05]), 0.05)
    q = mt.bh_qvalues([0.01, np.nan, 0.02])
    assert q[1] == 1.0 and np.allclose(q, sps.false_discovery_control([0.01, 1.0, 0.02]))


def test_bonferroni_two_hand_values():
    assert mt.bonferroni_two(0.01, 0.03) == pytest.approx(0.02)
    assert mt.bonferroni_two(0.7, 0.9) == 1.0


# ----------------------------------------------------------------------------- OLS / spread / alpha-beta
@pytest.mark.parametrize("seed", range(5))
def test_ols_hedge_matches_lstsq_and_spread_definition(seed):
    y, x = _pair(seed)
    a, b = _ols_ref(y, x)
    r = cg.ols_hedge(y, x)
    assert r["alpha"] == pytest.approx(a, rel=1e-10, abs=1e-12)
    assert r["beta"] == pytest.approx(b, rel=1e-10)
    assert np.allclose(r["spread"], y - a - b * x, atol=1e-12)
    # OLS residuals with an intercept sum to zero and are orthogonal to x
    assert abs(r["spread"].sum()) < 1e-9 and abs(r["spread"] @ (x - x.mean())) < 1e-9
    ss_res = float(((y - a - b * x) ** 2).sum())
    assert r["r_squared"] == pytest.approx(1 - ss_res / float(((y - y.mean()) ** 2).sum()), rel=1e-10)
    assert r["resid_std"] == pytest.approx(math.sqrt(ss_res / (len(y) - 2)), rel=1e-10)


def test_ols_orientation_is_not_symmetric():
    """Documents (does not fix) the alphabetical-orientation limitation: beta_{y|x} != 1 / beta_{x|y} unless R^2 = 1."""
    y, x = _pair(3)
    b_yx, b_xy = cg.ols_hedge(y, x)["beta"], cg.ols_hedge(x, y)["beta"]
    r2 = cg.ols_hedge(y, x)["r_squared"]
    assert b_yx * b_xy == pytest.approx(r2, rel=1e-9)        # product of the two slopes is R^2, not 1
    assert abs(b_yx - 1 / b_xy) > 1e-6


# --------------------------------------------------------------------------- AR(1) half-life (lstsq)
@pytest.mark.parametrize("phi", [0.5, 0.8, 0.95, 0.99])
def test_half_life_matches_lstsq_and_closed_form(phi):
    rng = np.random.default_rng(int(phi * 1000))
    s = np.zeros(504)
    for t in range(1, 504):
        s[t] = phi * s[t - 1] + rng.normal()
    ds, lag = np.diff(s), s[:-1]
    coef, _ = _lstsq(ds, np.column_stack([np.ones(len(lag)), lag]))       # ds_t = a + b s_{t-1}
    a_ref, b_ref = float(coef[0]), float(coef[1])
    r = hl.half_life_ar1(s, expected_obs=503)
    assert r["n_obs"] == 503
    assert r["b"] == pytest.approx(b_ref, rel=1e-10) and r["intercept"] == pytest.approx(a_ref, abs=1e-10)
    assert -1 < b_ref < 0
    assert r["hl_sessions"] == pytest.approx(-math.log(2) / math.log(1 + b_ref), rel=1e-12)
    # consistency with the AR(1) truth: half-life of phi^k = 0.5 (loose: finite-sample bias of the OLS estimate)
    assert r["hl_sessions"] == pytest.approx(math.log(0.5) / math.log(phi), rel=0.5)


def test_half_life_invalid_b_and_bounds_inclusive():
    rw = np.cumsum(np.random.default_rng(0).normal(size=503))
    out = hl.half_life_ar1(rw + 0.0)
    if not (-1 < out["b"] < 0):
        assert out["status"] == "invalid_b" and math.isnan(out["hl_sessions"])
    assert hl.within_bounds(3.0, 3, 60) and hl.within_bounds(60.0, 3, 60)
    assert not hl.within_bounds(2.999999, 3, 60) and not hl.within_bounds(60.000001, 3, 60)
    assert not hl.within_bounds(float("nan"), 3, 60)
    # observation-count guard: 504 spread values -> 503 regression obs; 503 values -> 502 => rejected
    assert hl.half_life_ar1(np.random.default_rng(1).normal(size=503), expected_obs=503)["status"] == "insufficient_observations"


# --------------------------------------------------- zero crossings: independent run-length definition
def _crossings_ref(v):
    """Sign changes in the sequence of NONZERO signs (zeros are skipped, so a zero touch + same sign is no crossing)."""
    nz = [int(np.sign(t)) for t in v if t != 0]
    return sum(1 for a, b in zip(nz, nz[1:]) if a != b)


def _zero_runs_ref(v):
    z = (np.asarray(v) == 0).astype(int)
    return int(((np.diff(np.concatenate([[0], z])) == 1)).sum())


@pytest.mark.parametrize("v,exp", [
    ([1, -1, 1, -1], 3), ([1, 1, 1], 0), ([1, 0, 1], 0), ([1, 0, -1], 1), ([1, 0, 0, -1], 1),
    ([0, 0, 1, -1], 1), ([1, -1, 0, 0], 1), ([0, 1, 0, 1, 0], 0), ([-1, 0, 0, 0, 1, 0, -1], 2), ([], 0), ([0, 0], 0)])
def test_zero_crossings_hand_cases(v, exp):
    got, runs = sm.count_zero_crossings(np.array(v, float))
    assert got == exp == _crossings_ref(v)
    assert runs == _zero_runs_ref(v)


@pytest.mark.parametrize("seed", range(20))
def test_zero_crossings_random_integer_series_with_exact_zeros(seed):
    v = np.random.default_rng(seed).integers(-2, 3, size=504)          # exact zeros appear ~20% of the time
    got, runs = sm.count_zero_crossings(v.astype(float))
    assert got == _crossings_ref(v) and runs == _zero_runs_ref(v)


def test_zero_crossings_threshold_is_weak_for_noise_but_documented():
    """Limitation evidence: white noise crosses ~n/2 times, so the >=12 rule is satisfied by almost any series."""
    c, _ = sm.count_zero_crossings(np.random.default_rng(0).normal(size=504))
    assert c > 150


# ----------------------------------------------------------------------- split-half beta and drift
@pytest.mark.parametrize("seed", range(4))
def test_split_half_betas_match_lstsq_on_the_two_halves(seed):
    y, x = _pair(seed)
    r = sm.split_half_betas(y, x, 252)
    assert r["beta_half1"] == pytest.approx(_ols_ref(y[:252], x[:252])[1], rel=1e-10)
    assert r["beta_half2"] == pytest.approx(_ols_ref(y[252:504], x[252:504])[1], rel=1e-10)


def test_hedge_ratio_drift_hand_values_and_invalid_cases():
    d, st, _ = sm.hedge_ratio_drift(1.0, 1.3, 1e-8)
    assert st == "ok" and d == pytest.approx(0.3)
    assert sm.hedge_ratio_drift(1.0, 0.7, 1e-8)[0] == pytest.approx(0.3)
    for b1 in (0.0, -0.5, 1e-9, float("nan")):
        d, st, _ = sm.hedge_ratio_drift(b1, 1.0, 1e-8)
        assert math.isnan(d) and st.startswith("invalid_beta_half1")


# ------------------------------------------------------------------ pool: independent greedy selection
def _pool_ref(rows, cap):
    rows = sorted(rows, key=lambda r: (r[3], r[0]))
    taken, used = [], set()
    for pid, y, x, _ in rows:
        if len(taken) < cap and y not in used and x not in used:
            taken.append(pid)
            used.update((y, x))
    return taken


@pytest.mark.parametrize("seed", range(10))
def test_pool_matches_independent_greedy(seed):
    rng = np.random.default_rng(seed)
    tickers = [f"T{i:02d}" for i in range(14)]
    rows = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            rows.append((f"{tickers[i]}|{tickers[j]}", tickers[i], tickers[j], round(float(rng.uniform()), 2)))  # rounding -> p ties
    df = pd.DataFrame(rows, columns=["pair_id", "ticker_y", "ticker_x", "p_adj_bonferroni2"])
    pool, _ = pool_mod.build_pool(df, 5, 1)
    assert list(pool["pair_id"]) == _pool_ref(rows, 5)
    t = list(pool["ticker_y"]) + list(pool["ticker_x"])
    assert len(t) == len(set(t))                        # ticker-exclusive


# ------------------------------------------------------------ windows: independent boundary recomputation
def test_walk_forward_windows_boundaries_independent():
    cal = pd.bdate_range("2015-01-01", periods=1500)
    cfg = {"selection": {"formation_window_days": 504, "trading_window_days": 126},
           "periods": {"train": {"start": str(cal[0].date()), "end": str(cal[899].date())},
                       "validation": {"start": str(cal[900].date()), "end": str(cal[1199].date())},
                       "test": {"start": str(cal[1200].date()), "end": str(cal[1499].date())}}}
    w = win.walk_forward_windows(cal, cfg)
    exp = []
    for lo, hi in ((0, 899), (900, 1199), (1200, 1499)):
        for t0 in range(lo, hi + 1, 126):
            t1 = min(t0 + 125, hi)
            exp.append((t0, t1, t0 - 504, t0 - 1))
    assert len(w) == len(exp)
    for (_, r), (t0, t1, f0, f1) in zip(w.iterrows(), exp):
        assert r["trading_start"] == cal[t0] and r["trading_end"] == cal[t1]
        assert r["n_trading_days"] == t1 - t0 + 1
        assert r["available"] == (f0 >= 0)
        if f0 >= 0:
            assert r["formation_start"] == cal[f0] and r["formation_end"] == cal[f1]
            assert (cal.get_loc(r["formation_end"]) - cal.get_loc(r["formation_start"]) + 1) == 504
            assert r["formation_end"] < r["trading_start"]                 # strictly causal
        else:
            assert pd.isna(r["formation_start"])


# ================================ real-statsmodels comparisons of HAND-CODED statistics (need statsmodels) ===
sm_only = pytest.mark.requires_statsmodels


def _adf_t(u, lag, const):
    """t-stat on rho in du_t = [c] + rho u_{t-1} + sum_{i<=lag} g_i du_{t-i} + e (own sample for this lag)."""
    du = np.diff(u)
    y = du[lag:]
    cols = [u[lag:-1]] + [du[lag - i: len(du) - i] for i in range(1, lag + 1)]
    if const:
        cols.append(np.ones(len(y)))
    X = np.column_stack(cols)
    b, r = _lstsq(y, X)
    s2 = r @ r / (len(y) - X.shape[1])
    return float(b[0] / math.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))


def _adf_aic_lag(u, maxlag, const):
    du = np.diff(u)
    n = len(du)
    y = du[maxlag:]
    best, best_aic = 0, np.inf
    for lag in range(maxlag + 1):
        cols = [u[maxlag:-1]] + [du[maxlag - i: n - i] for i in range(1, lag + 1)]
        if const:
            cols.append(np.ones(len(y)))
        X = np.column_stack(cols)
        _, r = _lstsq(y, X)
        T, k = len(y), X.shape[1]
        aic = -2 * (-T / 2 * (math.log(2 * math.pi) + math.log(r @ r / T) + 1)) + 2 * k
        if aic < best_aic:
            best, best_aic = lag, aic
    return best


def _kpss_stat(x, nlags):
    e = x - x.mean()
    n = len(e)
    s2 = e @ e / n
    for i in range(1, nlags + 1):
        s2 += 2 * (1 - i / (nlags + 1)) * (e[i:] @ e[:-i]) / n
    S = np.cumsum(e)
    return float(S @ S / (n ** 2 * s2))


@sm_only
@pytest.mark.parametrize("seed", range(3))
def test_engle_granger_statistic_both_orientations_vs_hand_adf(seed):
    """EG t-statistic = ADF (no deterministic term) of the OLS residuals of the 'c' cointegrating regression, lag by AIC
    with maxlag = ceil(12 (n/100)^0.25) -- reconstructed by hand and compared with the production wrapper (real coint)."""
    y, x = _pair(seed)
    n = len(y)
    maxlag = int(math.ceil(12 * (n / 100) ** 0.25))
    eg = cg.engle_granger(y, x)
    for dep, ind, key in ((y, x, "stat_y_on_x"), (x, y, "stat_x_on_y")):
        _, resid = _lstsq(dep, np.column_stack([np.ones(n), ind]))
        lag = _adf_aic_lag(resid, maxlag, const=False)
        assert eg[key] == pytest.approx(_adf_t(resid, lag, const=False), rel=1e-9, abs=1e-9)
    assert eg["p_adj_bonferroni2"] == pytest.approx(min(1.0, 2 * min(eg["p_y_on_x"], eg["p_x_on_y"])), rel=1e-12)


@sm_only
def test_engle_granger_two_orientations_give_different_statistics():
    y, x = _pair(1)
    eg = cg.engle_granger(y, x)
    assert eg["stat_y_on_x"] != pytest.approx(eg["stat_x_on_y"], abs=1e-6)       # orientation matters (limitation)


@sm_only
@pytest.mark.parametrize("seed", range(3))
def test_adf_statistic_and_lag_vs_hand_code(seed):
    from statsmodels.tsa.stattools import adfuller
    rng = np.random.default_rng(seed)
    for u in (np.cumsum(rng.normal(0, 0.01, 504)), rng.normal(0, 0.01, 504)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = adfuller(u, regression="c", autolag="aic")
        lag = _adf_aic_lag(u, int(math.ceil(12 * (504 / 100) ** 0.25)), const=True)
        assert ref[2] == lag                                                      # AIC lag choice reproduced
        assert ref[0] == pytest.approx(_adf_t(u, ref[2], const=True), rel=1e-9, abs=1e-9)   # statistic at the lag statsmodels chose


@sm_only
@pytest.mark.parametrize("nlags", [0, 5, 12])
def test_kpss_statistic_vs_hand_code(nlags):
    from statsmodels.tsa.stattools import kpss
    u = np.cumsum(np.random.default_rng(2).normal(0, 0.01, 504))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = kpss(u, regression="c", nlags=nlags)[0]
    assert ref == pytest.approx(_kpss_stat(u, nlags), rel=1e-10)


def _johansen_hand(Y):
    """det_order=0, k_ar_diff=1: regress dY_t and Y_{t-1} on [dY_{t-1}, 1], then eigenvalues of S11^-1 S10 S00^-1 S01."""
    dY = np.diff(Y, axis=0)
    dep0, lvl = dY[1:], Y[1:-1]
    Z = np.column_stack([dY[:-1], np.ones(len(dY) - 1)])
    r0, r1 = dep0 - Z @ _lstsq(dep0, Z)[0], lvl - Z @ _lstsq(lvl, Z)[0]
    T = len(r0)
    S00, S11, S01 = r0.T @ r0 / T, r1.T @ r1 / T, r0.T @ r1 / T
    w, v = np.linalg.eig(np.linalg.inv(S11) @ S01.T @ np.linalg.inv(S00) @ S01)
    o = np.argsort(-w.real)
    lam, v = w.real[o], v.real[:, o]
    trace = np.array([-T * np.log(1 - lam[i:]).sum() for i in range(2)])
    return lam, trace, -T * np.log(1 - lam), v


@sm_only
@pytest.mark.parametrize("seed", range(3))
def test_johansen_eigenvalues_trace_maxeig_and_beta_vs_hand_code(seed):
    from statarb.stats import johansen as jh
    y, x = _pair(seed)
    ols_b = cg.ols_hedge(y, x)["beta"]
    r = jh.run_johansen(y, x, ols_b, {"det_order": 0, "k_ar_diff": 1, "confidence": 0.95, "beta_consistency_tolerance": 0.25})
    lam, trace, maxeig, v = _johansen_hand(np.column_stack([y, x]))
    assert r["status"] == "ok"
    assert r["eigenvalue_1"] == pytest.approx(lam[0], rel=1e-8) and r["eigenvalue_2"] == pytest.approx(lam[1], rel=1e-8)
    assert r["trace_r0"] == pytest.approx(trace[0], rel=1e-8) and r["trace_r1"] == pytest.approx(trace[1], rel=1e-8)
    assert r["maxeig_r0"] == pytest.approx(maxeig[0], rel=1e-8)
    assert r["beta_johansen"] == pytest.approx(-v[1, 0] / v[0, 0], rel=1e-6)       # normalised on log Y, sign/scale invariant
    assert r["beta_rel_diff"] == pytest.approx(abs(r["beta_johansen"] - ols_b) / abs(ols_b), rel=1e-12)
