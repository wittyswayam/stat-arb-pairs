"""SYNTHETIC-data tests of the real statsmodels calls. They need statsmodels (skipped otherwise) and have NOT been executed
in the authoring environment; the user runs them. All series are simulated: results say nothing about the project's data."""
import numpy as np
import pytest

from statarb.stats import cointegration as cg
from statarb.stats import integration as integ
from statarb.stats import johansen as jh

pytestmark = pytest.mark.requires_statsmodels
I1 = {"adf_levels_pvalue_min": 0.05, "adf_diff_pvalue_max": 0.05, "kpss_levels_pvalue_max": 0.05, "kpss_gates_i1": False}
JCFG = {"det_order": 0, "k_ar_diff": 1, "confidence": 0.95, "beta_consistency_tolerance": 0.25}


def _rw(seed, n=504):
    return np.random.default_rng(seed).normal(scale=0.01, size=n).cumsum() + 4.0


def _cointegrated(seed, n=504, beta=1.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.01, size=n).cumsum() + 4.0
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.85 * e[t - 1] + rng.normal(scale=0.005)
    return 0.5 + beta * x + e, x


def test_kpss_call_and_output_on_single_series():
    """One call: the wrapper runs with the production settings and returns well-formed output. No claim about the
    outcome of the test on this particular realisation (a stationary sample is rejected ~5% of the time by design)."""
    r = integ.run_kpss(np.random.default_rng(1).normal(size=500), regression="c", nlags="auto")
    assert r["status"] == "ok" and r["reason"] == ""
    assert np.isfinite(r["statistic"]) and r["statistic"] >= 0
    assert 0.0 <= r["pvalue"] <= 1.0
    assert np.isfinite(r["lags"]) and r["lags"] >= 0 and r["nobs"] == 500
    assert r["crit_5"] == pytest.approx(0.463, abs=1e-3)           # tabulated KPSS 5% value for the level-stationary null


def test_kpss_rejection_rates_stationary_vs_random_walk():
    """Robust design: rejection FREQUENCY over many seeded realisations, not one draw.
    Under H0 (stationary) KPSS rejects at about its nominal 5% (finite-sample/auto-lag size distortion allowed up to 20%
    here); a random walk is rejected almost always."""
    n_rep = 200
    stat_rej = [integ.run_kpss(np.random.default_rng(1000 + s).normal(size=500))["pvalue"] < 0.05 for s in range(n_rep)]
    rw_rej = [integ.run_kpss(_rw(5000 + s))["pvalue"] < 0.05 for s in range(n_rep)]
    assert np.mean(stat_rej) <= 0.20            # type-I error: ~5% expected; one rejection (e.g. p=0.024) is NOT a failure
    assert np.mean(rw_rej) >= 0.80              # power against a unit root


def test_adf_rejection_rates_stationary_vs_random_walk():
    n_rep = 100
    stat_rej = [integ.run_adf(np.random.default_rng(2000 + s).normal(size=500))["pvalue"] < 0.05 for s in range(n_rep)]
    rw_rej = [integ.run_adf(_rw(6000 + s))["pvalue"] < 0.05 for s in range(n_rep)]
    assert np.mean(stat_rej) >= 0.95            # power against stationarity of white noise
    assert np.mean(rw_rej) <= 0.20              # type-I error for the unit-root null ~5%
    assert np.median([integ.run_adf(np.diff(_rw(7000 + s)))["pvalue"] for s in range(20)]) < 0.01


def test_i1_pretest_on_random_walk():
    passes = sum(integ.integration_pretests(_rw(s), I1)["i1_status"] == "pass" for s in range(20))
    assert passes >= 14                                              # an I(1) series passes ~95% of the time


def test_engle_granger_cointegrated_vs_independent():
    ps = [cg.engle_granger(*_cointegrated(s))["p_adj_bonferroni2"] for s in range(10)]
    assert np.median(ps) < 0.01
    indep = [cg.engle_granger(_rw(100 + s), _rw(200 + s))["p_adj_bonferroni2"] for s in range(20)]
    assert np.median(indep) > 0.1                                    # null: p roughly uniform; a median < 0.1 is very unlikely
    r = cg.engle_granger(*_cointegrated(0))
    assert r["status"] == "ok" and r["status_y_on_x"] == "ok" and r["status_x_on_y"] == "ok"
    assert r["p_adj_bonferroni2"] == pytest.approx(min(1.0, 2 * min(r["p_y_on_x"], r["p_x_on_y"])))
    assert np.isfinite(r["stat_y_on_x"]) and np.isfinite(r["stat_x_on_y"])


def test_engle_granger_orderings_differ_but_pair_is_symmetric():
    y, x = _cointegrated(3)
    a, b = cg.engle_granger(y, x), cg.engle_granger(x, y)
    assert a["p_adj_bonferroni2"] == pytest.approx(b["p_adj_bonferroni2"])   # reversing the pair gives the same combined p
    assert a["p_y_on_x"] == pytest.approx(b["p_x_on_y"])


def test_johansen_and_hedge_ratio_comparison():
    y, x = _cointegrated(4, beta=1.3)
    o = cg.ols_hedge(y, x)
    r = jh.run_johansen(y, x, o["beta"], JCFG)
    assert r["status"] == "ok" and r["rank0_rejected_95"] is True
    assert r["beta_johansen"] == pytest.approx(1.3, abs=0.3)
    assert r["beta_consistent"] is True
    rej = sum(jh.run_johansen(_rw(300 + s), _rw(400 + s), 1.0, JCFG)["rank0_rejected_95"] for s in range(20))
    assert rej <= 8                                                   # nominal 5%; generous bound for finite-sample size distortion


def test_constant_and_nonfinite_series_with_real_library():
    assert integ.run_adf(np.ones(200))["status"] == "constant"
    assert cg.engle_granger(np.ones(200), _rw(1, 200))["status"] == "constant"
    assert integ.run_kpss(np.r_[_rw(1, 100), np.nan])["status"] == "invalid_data"


def test_johansen_raw_eigen_output_is_real_or_negligibly_imaginary():
    """Mathematical check of statsmodels' own output: Johansen eigenvalues are real; imaginary parts, if the solver returns a
    complex dtype, must be numerical noise. Also: our wrapper must not rely on an implicit complex->float cast."""
    import warnings
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    y, x = _cointegrated(8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = coint_johansen(np.column_stack([y, x]), det_order=0, k_ar_diff=1)
    raw_warn = sorted({w.category.__name__ for w in caught})
    for name in ("eig", "evec", "lr1", "lr2"):
        a = np.asarray(getattr(res, name))
        if np.iscomplexobj(a):
            assert np.max(np.abs(a.imag)) <= 1e-8 * max(1.0, np.max(np.abs(a.real))), f"{name}: non-negligible imaginary part"
    assert np.all((np.real(res.eig) > -1e-12) & (np.real(res.eig) < 1 + 1e-12))
    print("warning classes raised INSIDE statsmodels coint_johansen:", raw_warn)       # visible with pytest -s
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # our parsing must emit no warning at all
        jh.parse_johansen(res.lr1, res.cvt, res.lr2, res.cvm, res.evec, res.eig, 1.3, 0.25)
