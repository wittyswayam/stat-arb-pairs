"""MOCK tests of our wrappers' parsing, status handling and interpretation. The stand-in statsmodels functions
(tests/fake_statsmodels.py) have no statistical meaning: these tests check plumbing only."""
import numpy as np
import pytest

import fake_statsmodels as fake
from statarb.stats import cointegration as cg
from statarb.stats import integration as integ
from statarb.stats import johansen as jh

I1 = {"adf_levels_pvalue_min": 0.05, "adf_diff_pvalue_max": 0.05, "kpss_levels_pvalue_max": 0.05, "kpss_gates_i1": False}
rng = np.random.default_rng(0)


@pytest.fixture
def stub(monkeypatch):
    fake.install(monkeypatch)


def test_constant_nan_short_do_not_call_library(monkeypatch):
    def boom():
        raise AssertionError("library must not be called for unusable input")
    monkeypatch.setattr(integ, "_adfuller", boom)
    monkeypatch.setattr(integ, "_kpss", boom)
    assert integ.run_adf(np.ones(100))["status"] == "constant"
    assert integ.run_adf(np.r_[np.arange(50.0), np.nan])["status"] == "invalid_data"
    assert integ.run_adf(np.arange(5.0))["status"] == "insufficient_observations"
    assert integ.run_kpss(np.r_[np.arange(50.0), np.inf])["status"] == "invalid_data"
    r = integ.run_adf(np.ones(100))
    assert np.isnan(r["pvalue"]) and r["reason"]                    # a status and reason, never a fabricated p-value


def test_library_error_is_recorded(monkeypatch):
    def bad():
        def f(*a, **k):
            raise ValueError("boom")
        return f
    monkeypatch.setattr(integ, "_adfuller", bad)
    r = integ.run_adf(rng.normal(size=100))
    assert r["status"] == "error" and "boom" in r["reason"] and np.isnan(r["pvalue"])


def test_adf_kpss_output_parsing(stub):
    x = rng.normal(size=200).cumsum()
    a = integ.run_adf(x)
    assert a["status"] == "ok" and a["crit_5"] == -2.9 and a["lags"] == 2 and a["nobs"] == 197
    k = integ.run_kpss(x)
    assert k["status"] == "ok" and k["crit_2_5"] == 0.574 and k["nobs"] == 200


def test_warnings_are_recorded_not_hidden(monkeypatch):
    import warnings

    def warny():
        def f(x, regression="c", nlags="auto"):
            warnings.warn("p-value is greater than the indicated p-value", UserWarning)
            return (0.1, 0.1, 5, {"10%": .3, "5%": .4, "2.5%": .5, "1%": .7})
        return f
    monkeypatch.setattr(integ, "_kpss", warny)
    assert "greater than" in integ.run_kpss(rng.normal(size=100).cumsum())["warnings"]



def test_i1_interpretation(monkeypatch):
    seq = {"levels": None}

    def adf_factory(p_levels, p_diff):
        def f(x, regression="c", autolag="aic"):
            is_diff = len(x) == 199
            return (-1.0, p_diff if is_diff else p_levels, 1, len(x), {"5%": -2.9})
        return lambda: f
    lp = rng.normal(size=200).cumsum()                                         # 200 levels -> 199 differences
    monkeypatch.setattr(integ, "_kpss", lambda: (lambda x, regression="c", nlags="auto": (1.0, 0.01, 5, {"5%": 0.4})))
    monkeypatch.setattr(integ, "_adfuller", adf_factory(0.50, 0.01))
    assert integ.integration_pretests(lp, I1)["i1_status"] == "pass"          # levels p>=0.05 and diff p<0.05
    monkeypatch.setattr(integ, "_adfuller", adf_factory(0.01, 0.01))
    assert integ.integration_pretests(lp, I1)["i1_status"] == "fail"          # levels rejects the unit root
    monkeypatch.setattr(integ, "_adfuller", adf_factory(0.50, 0.30))
    assert integ.integration_pretests(lp, I1)["i1_status"] == "fail"          # differences do not reject
    monkeypatch.setattr(integ, "_adfuller", adf_factory(0.05, 0.01))
    assert integ.integration_pretests(lp, I1)["i1_status"] == "pass"          # boundary: p >= 0.05 passes the levels check
    monkeypatch.setattr(integ, "_adfuller", adf_factory(0.50, 0.01))
    monkeypatch.setattr(integ, "_kpss", lambda: (lambda x, regression="c", nlags="auto": (0.1, 0.50, 5, {"5%": 0.4})))
    r = integ.integration_pretests(lp, I1)
    assert r["i1_status"] == "pass" and r["kpss_rejects_stationarity"] is False   # KPSS reported, does not gate
    r = integ.integration_pretests(lp, {**I1, "kpss_gates_i1": True})
    assert r["i1_status"] == "fail"                                            # only if the (false) config flag were set
    assert integ.integration_pretests(np.ones(200), I1)["i1_status"] == "unavailable"


def test_engle_granger_both_orderings_and_bonferroni(monkeypatch):
    calls = []

    def c():
        def f(y0, y1, trend="c", method="aeg", maxlag=None, autolag="aic"):
            calls.append((y0[0], y1[0], trend, autolag))
            return (-3.0, 0.02 if y0[0] == 1.0 else 0.03, np.array([-3.9, -3.3, -3.0]))
        return f
    monkeypatch.setattr(cg, "_coint", c)
    y, x = np.r_[1.0, rng.normal(size=99)], np.r_[2.0, rng.normal(size=99)]
    r = cg.engle_granger(y, x, "c", "aic")
    assert [(a, b) for a, b, *_ in calls] == [(1.0, 2.0), (2.0, 1.0)] and calls[0][2:] == ("c", "aic")
    assert r["p_y_on_x"] == 0.02 and r["p_x_on_y"] == 0.03
    assert r["p_adj_bonferroni2"] == pytest.approx(0.04)                      # 2 * min, not the min itself


def test_engle_granger_failures_never_become_pvalues(monkeypatch, stub):
    assert cg.engle_granger(np.ones(100), rng.normal(size=100))["status"] == "constant"
    assert cg.engle_granger(np.r_[rng.normal(size=99), np.nan], rng.normal(size=100))["status"] == "invalid_data"
    assert cg.engle_granger(rng.normal(size=10), rng.normal(size=10))["status"] == "insufficient_observations"
    assert np.isnan(cg.engle_granger(np.ones(100), rng.normal(size=100))["p_adj_bonferroni2"])
    n = {"i": 0}

    def c():
        def f(y0, y1, trend="c", method="aeg", maxlag=None, autolag="aic"):
            n["i"] += 1
            if n["i"] == 2:
                raise RuntimeError("singular")
            return (-3.0, 0.01, np.array([-3.9, -3.3, -3.0]))
        return f
    monkeypatch.setattr(cg, "_coint", c)
    r = cg.engle_granger(rng.normal(size=100).cumsum(), rng.normal(size=100).cumsum())
    assert r["status"] == "error" and np.isnan(r["p_adj_bonferroni2"]) and "singular" in r["reason"]


def test_ols_and_spread(stub):
    x = rng.normal(size=300).cumsum()
    y = 1.5 + 0.8 * x + rng.normal(scale=0.01, size=300)
    o = cg.ols_hedge(y, x)
    assert o["beta"] == pytest.approx(0.8, abs=0.01) and o["alpha"] == pytest.approx(1.5, abs=0.05)
    np.testing.assert_allclose(o["spread"], y - o["alpha"] - o["beta"] * x)       # same fitted parameters
    assert cg.ols_hedge(np.ones(50), x[:50])["status"] == "constant"
    d = cg.spread_diagnostics(o["spread"], {"adf": {"regression": "c", "autolag": "aic"}, "kpss": {"regression": "c", "nlags": "auto"}})
    assert d["adf"]["status"] == "ok" and d["kpss"]["status"] == "ok"


EV = np.array([[1.0, -0.2], [-1.5, 0.3]])
CVT = np.array([[13.4, 15.5, 19.9], [2.7, 3.8, 6.6]])
CVM = np.array([[12.3, 14.3, 18.5], [2.7, 3.8, 6.6]])


def test_johansen_parse_rank_and_beta_normalisation():
    r = jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, EV, [0.05, 0.002], ols_beta=1.4, tol=0.25)
    assert r["rank0_rejected_95"] is True and r["rank_le1_rejected_95"] is False and r["rank_estimate_trace_95"] == 1
    assert r["trace_r0_cv95"] == 15.5 and r["maxeig_r0_cv95"] == 14.3
    assert r["beta_johansen"] == pytest.approx(1.5)                   # v = (1, -beta): beta = -(-1.5)/1
    assert r["beta_rel_diff"] == pytest.approx(0.1 / 1.4) and r["beta_consistent"] is True
    r2 = jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, EV, [0.05, 0.002], ols_beta=0.9, tol=0.25)
    assert r2["beta_consistent"] is False
    flipped = jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, -EV, [0.05, 0.002], 1.4, 0.25)
    assert flipped["beta_johansen"] == pytest.approx(1.5)             # overall eigenvector sign does not matter
    assert jh.parse_johansen([10.0, 2.0], CVT, [9.0, 2.0], CVM, EV, [0.01, 0.0], 1.0, 0.25)["rank0_rejected_95"] is False
    bad = jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, np.array([[0.0, 1], [1.0, 0]]), [0.05, 0.002], 1.0, 0.25)
    assert bad["beta_status"] == "undefined_eigenvector" and bad["beta_consistent"] is None
    assert "pvalue" not in "".join(r)                                  # no invented p-value


def test_run_johansen_status_paths(stub):
    cfg = {"det_order": 0, "k_ar_diff": 1, "confidence": 0.95, "beta_consistency_tolerance": 0.25}
    x = rng.normal(size=120).cumsum()
    assert jh.run_johansen(x * 1.5, x, 1.4, cfg)["status"] == "ok"
    assert jh.run_johansen(np.ones(120), x, 1.4, cfg)["status"] == "constant"
    assert jh.run_johansen(x[:10], x[:10], 1.0, cfg)["status"] == "insufficient_observations"


def test_complex_noise_is_removed_explicitly_without_warning():
    import warnings
    ev = EV.astype(complex) + 1e-17j * np.ones((2, 2))
    eig = np.array([0.05, 0.002]).astype(complex) + 1e-18j
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                   # a ComplexWarning would raise here
        r = jh.parse_johansen(np.array([20.0, 2.0]), CVT, np.array([18.0, 2.0]), CVM, ev, eig, 1.4, 0.25)
    ref = jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, EV, [0.05, 0.002], 1.4, 0.25)
    assert r["beta_johansen"] == pytest.approx(ref["beta_johansen"]) and r["eigenvalue_1"] == pytest.approx(0.05)
    assert 0 < r["max_abs_imag_discarded"] < 1e-8                          # the discarded magnitude is recorded
    assert ref["max_abs_imag_discarded"] == 0.0


def test_material_imaginary_part_is_reported_not_discarded():
    ev = EV.astype(complex)
    ev[0, 0] += 0.05j
    with pytest.raises(jh.ComplexResultError):
        jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, ev, [0.05, 0.002], 1.4, 0.25)
    eig = np.array([0.05 + 0.01j, 0.05 - 0.01j])
    with pytest.raises(jh.ComplexResultError):
        jh.parse_johansen([20.0, 2.0], CVT, [18.0, 2.0], CVM, EV, eig, 1.4, 0.25)


def test_run_johansen_reports_complex_status(monkeypatch):
    def cj():
        def f(endog, det_order=0, k_ar_diff=1):
            import types
            ev = EV.astype(complex); ev[1, 0] += 0.2j
            return types.SimpleNamespace(lr1=np.array([20.0, 2.0]), cvt=CVT, lr2=np.array([18.0, 2.0]), cvm=CVM, evec=ev, eig=np.array([0.05, 0.002]))
        return f
    monkeypatch.setattr(jh, "_coint_johansen", cj)
    x = rng.normal(size=120).cumsum()
    r = jh.run_johansen(x * 1.5, x, 1.4, {"det_order": 0, "k_ar_diff": 1, "confidence": 0.95, "beta_consistency_tolerance": 0.25})
    assert r["status"] == "complex_result" and "imaginary" in r["reason"] and "beta_johansen" not in r
    from statarb.stats import _common as c
    assert c.status_class("complex_result") == "failed"
