"""T7/T8: metrics, benchmarks, reliability classification (D15d), no bootstrap / controls."""
import numpy as np
import pandas as pd
import pytest

from statarb.evaluation import metrics as M


def _r(n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(rng.normal(0.0004, 0.01, n), idx)


def test_perf_known_values():
    r = pd.Series([0.01, -0.02, 0.03, 0.0], index=pd.bdate_range("2020-01-01", periods=4))
    eq = 100 * (1 + r).cumprod()
    out = M.perf(r, eq, 100.0, tdpy=252)
    assert out["total_return"] == pytest.approx(1.01 * 0.98 * 1.03 - 1)
    assert out["volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert out["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert out["sortino"] == pytest.approx(r.mean() / down * np.sqrt(252))
    assert out["max_drawdown"] == pytest.approx(0.98 * 1.01 / 1.01 - 1)          # peak 101 -> 98.98
    assert out["calmar"] == pytest.approx(out["annualised_return"] / abs(out["max_drawdown"]))


def test_idle_returns_zero_and_returns_definition():
    eq = pd.Series([1e6, 1e6, 1.01e6], index=pd.bdate_range("2020-01-01", periods=3))
    r = M.equity_returns(eq, 1e6)
    assert list(r) == [0.0, 0.0, pytest.approx(0.01)]


def test_newey_west_against_loop_reference():
    r, m = _r(400, 2), _r(400, 3)
    out = M.newey_west_ols(r.to_numpy(), m.to_numpy(), 5)
    X = np.column_stack([np.ones(400), m.to_numpy()]); y = r.to_numpy()
    b = np.linalg.solve(X.T @ X, X.T @ y); u = y - X @ b
    S = sum(np.outer(X[t] * u[t], X[t] * u[t]) for t in range(400))
    for l in range(1, 6):
        w = 1 - l / 6
        G = sum(np.outer(X[t] * u[t], X[t - l] * u[t - l]) for t in range(l, 400))
        S = S + w * (G + G.T)
    cov = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    assert out["beta"] == pytest.approx(b[1]) and out["se_beta"] == pytest.approx(np.sqrt(cov[1, 1]))
    assert out["se_alpha"] == pytest.approx(np.sqrt(cov[0, 0]))


def test_hedged_returns_expost_and_causal_zero_beta_until_lookback():
    r, m = _r(400, 4), _r(400, 5)
    h = M.hedged_returns(r, m, 252)
    assert h["beta_full"] == pytest.approx(np.cov(r, m)[0, 1] / m.var())
    c = h["causal"]
    assert (c.iloc[:252] == r.iloc[:252]).all()                                   # b = 0 until 252 sessions exist
    k = 300
    bk = np.cov(r.iloc[k - 252:k], m.iloc[k - 252:k], ddof=1)[0, 1] / m.iloc[k - 252:k].var(ddof=1)
    assert c.iloc[k] == pytest.approx(r.iloc[k] - bk * m.iloc[k])


def test_equal_weight_benchmark_buy_and_hold_no_rebalance():
    idx = pd.bdate_range("2020-01-01", periods=3)
    adj = pd.DataFrame({"A": [1.0, 2.0, 2.0], "B": [1.0, 1.0, 0.5], "SPY": [1.0, 1.0, 1.0]}, index=idx)
    ret = M.benchmark_equal_weight(adj, idx, ["A", "B"])
    assert (1 + ret).cumprod().iloc[-1] == pytest.approx((2.0 + 0.5) / 2)


def test_reliability_classification_follows_revision4_table():
    clean = M.reliability("completed", False)
    assert set(clean.values()) == {"valid"}
    ev = M.reliability("completed_with_resolved_orphan_events", True)
    for k in ("volatility", "sharpe", "sortino", "max_drawdown", "calmar", "beta_regression", "hedged_returns", "exposure_statistics"):
        assert ev[k] == "suppressed"
    assert ev["total_and_annualised_return"] == "valid" and ev["realised_trade_pnl"] == "valid"
    for st in ("incomplete_unresolved_orphan", "halted_incomplete", "reconciliation_failed"):
        # stale-marked interim valuation: path-dependent families suppressed, everything else diagnostic only
        inc = M.reliability(st, True)
        assert {k for k, v in inc.items() if v == "suppressed"} == set(M.PATH_DEPENDENT)
        assert {v for k, v in inc.items() if k not in M.PATH_DEPENDENT} == {"diagnostic_only"}
        # no stale-marked valuation (e.g. a hard stop at a spin-off): nothing suppressed, all diagnostic only
        assert set(M.reliability(st, False).values()) == {"diagnostic_only"}


def _published(n_spans=("all_periods", "train")):
    span = lambda: {"perf": {"n_sessions": 5, "total_return": 0.01, "annualised_return": 0.2, "volatility": 0.1, "sharpe": 1.0,
                             "sortino": 2.0, "max_drawdown": -0.01, "calmar": 3.0},
                    "trade_stats": {"n_trades": 3}, "beta_to_spy_all_sessions": {"beta": 0.1},
                    "beta_to_spy_invested_sessions": {"beta": 0.2}, "hedged_returns": {"beta_full": 0.1},
                    "turnover_annualised": 1.5,
                    "capital_efficiency_diagnostics": {"note": "n", "avg_gross_frac": 0.1, "avg_gross_frac_invested_sessions": 0.2,
                                                       "fraction_invested": 0.3, "R_G_pnl_per_gross_dollar_session": 1e-4,
                                                       "R_G_annualised_x252": 0.02, "max_gross_frac": 0.4, "max_abs_net_frac": 0.05,
                                                       "max_open_pairs": 3},
                    "benchmarks": {"spy_buy_hold": {"sharpe": 0.5, "volatility": 0.2}}}
    return {"spans": {k: span() for k in n_spans}}


def test_apply_reliability_removes_suppressed_fields_and_keeps_everything_else():
    pub = _published()
    rel = M.reliability("completed_with_resolved_orphan_events", True)
    removed = M.apply_reliability(pub, rel)
    assert removed, "suppressed families must produce removals"
    for span in pub["spans"].values():
        assert set(span["perf"]) == {"n_sessions", "total_return", "annualised_return"}          # path-dependent perf fields gone
        assert "beta_to_spy_all_sessions" not in span and "beta_to_spy_invested_sessions" not in span and "hedged_returns" not in span
        assert set(span["capital_efficiency_diagnostics"]) == {"note"}
        assert span["trade_stats"] == {"n_trades": 3} and span["turnover_annualised"] == 1.5           # unaffected diagnostics stay
        assert span["benchmarks"]["spy_buy_hold"] == {"sharpe": 0.5, "volatility": 0.2}             # benchmark metrics are not the account's
    assert len(removed) == len(set(removed))


def test_apply_reliability_is_a_noop_for_clean_and_for_diagnostic_only_runs():
    for rel in (M.reliability("completed", False), M.reliability("halted_incomplete", False)):
        pub, ref = _published(), _published()
        assert M.apply_reliability(pub, rel) == [] and pub == ref


def test_meaningful_threshold_30_trades_10_clusters():
    assert not M.meaningful(12, 4, 30, 10) and M.meaningful(30, 10, 30, 10) and not M.meaningful(30, 9, 30, 10)


def test_no_bootstrap_or_control_code_in_phase4_modules():
    import inspect
    import statarb.backtest.engine as E, statarb.evaluation.metrics as Mm
    for mod in (E, Mm):
        src = inspect.getsource(mod).lower()
        assert "bootstrap(" not in src and "random_pair" not in src and "default_rng" not in src
