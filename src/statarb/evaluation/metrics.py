"""Performance metrics, benchmarks and the metric-reliability rules (roadmap T7/T8; methodology C7, E, E1, D5; D15d).

Headline returns are EQUITY returns r_t = E_t / E_{t-1} - 1 (idle sessions contribute 0). Capital-efficiency
diagnostics (R_G, average gross) are never headline. No bootstrap and no control experiments (D19, D16).
Valid / unreliable classification after orphan or stale-mark events follows the Revision 4 reliability table.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PATH_DEPENDENT = ("volatility", "sharpe", "sortino", "max_drawdown", "calmar", "beta_regression", "hedged_returns",
                  "exposure_statistics")
LABEL = "Contains stale-marked interim valuation (orphan event); path-dependent metrics are unreliable."


def equity_returns(equity: pd.Series, initial: float) -> pd.Series:
    prev = equity.shift(1)
    prev.iloc[0] = initial
    return equity / prev - 1.0


def max_drawdown(equity: pd.Series, initial: float | None = None) -> float:
    e = equity.to_numpy(dtype=float)
    if initial is not None:
        e = np.concatenate([[initial], e])
    peak = np.maximum.accumulate(e)
    return float((e / peak - 1.0).min())


def perf(r: pd.Series, equity: pd.Series, initial: float, tdpy: int = 252, rf_annual: float = 0.0, mar_annual: float = 0.0) -> dict:
    n = len(r)
    if n == 0:
        return {"n_sessions": 0}
    total = float((1 + r).prod() - 1)
    ann = float((1 + total) ** (tdpy / n) - 1) if (1 + total) > 0 else float("nan")
    vol = float(r.std(ddof=1) * np.sqrt(tdpy)) if n > 1 else float("nan")
    rf_d, mar_d = rf_annual / tdpy, mar_annual / tdpy
    ex = r - rf_d
    sharpe = float(ex.mean() / r.std(ddof=1) * np.sqrt(tdpy)) if n > 1 and r.std(ddof=1) > 0 else float("nan")
    dd = np.sqrt(np.mean(np.minimum(r - mar_d, 0.0) ** 2))
    sortino = float((r.mean() - mar_d) / dd * np.sqrt(tdpy)) if dd > 0 else float("nan")
    mdd = max_drawdown(equity, initial)
    calmar = float(ann / abs(mdd)) if mdd < 0 and np.isfinite(ann) else float("nan")
    return {"n_sessions": n, "total_return": total, "annualised_return": ann, "volatility": vol, "sharpe": sharpe,
            "sortino": sortino, "max_drawdown": mdd, "calmar": calmar}


def newey_west_ols(y: np.ndarray, x: np.ndarray, lag: int) -> dict:
    """OLS y = a + b x with Newey-West (Bartlett) standard errors, by hand (numpy only). Descriptive only."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(cov))
    ss_res, ss_tot = float((u ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"alpha": float(beta[0]), "beta": float(beta[1]), "se_alpha": float(se[0]), "se_beta": float(se[1]),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"), "n": n}


def beta_to_spy(r: pd.Series, m: pd.Series, lag: int, tdpy: int, invested_mask: pd.Series | None = None) -> dict:
    d = pd.concat([r, m], axis=1, keys=["r", "m"]).dropna()
    if invested_mask is not None:
        d = d[invested_mask.reindex(d.index).fillna(False)]
    if len(d) < 10 or d["m"].std() == 0:
        return {"n": len(d), "note": "insufficient data"}
    out = newey_west_ols(d["r"].to_numpy(), d["m"].to_numpy(), lag)
    out["alpha_annualised_arithmetic"] = out["alpha"] * tdpy
    return out


def hedged_returns(r: pd.Series, m: pd.Series, lookback: int) -> dict[str, pd.Series]:
    """Ex-post hedged r - b m (b from the full span: not tradable) and causal r - b_{t-1} m (b from the previous lookback sessions)."""
    d = pd.concat([r, m], axis=1, keys=["r", "m"]).dropna()
    var = d["m"].var()
    b_full = float(d["r"].cov(d["m"]) / var) if var > 0 else 0.0
    expost = d["r"] - b_full * d["m"]
    bc = pd.Series(0.0, index=d.index)
    rv, mv = d["r"].to_numpy(), d["m"].to_numpy()
    for k in range(lookback, len(d)):
        mm, rr = mv[k - lookback:k], rv[k - lookback:k]
        v = mm.var(ddof=1)
        bc.iat[k] = np.cov(rr, mm, ddof=1)[0, 1] / v if v > 0 else 0.0
    causal = d["r"] - bc * d["m"]
    return {"expost": expost, "causal": causal, "beta_full": b_full}


def benchmark_spy(adj_close: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    return adj_close["SPY"].pct_change().reindex(index).fillna(0.0)


def benchmark_equal_weight(adj_close: pd.DataFrame, index: pd.DatetimeIndex, tickers: list[str]) -> pd.Series:
    """Equal weights over tickers with a valid price on the first span session, no rebalancing, dividends via Adj Close."""
    first = index[0]
    valid = [t for t in tickers if t in adj_close.columns and np.isfinite(adj_close.loc[first, t]) and adj_close.loc[first, t] > 0]
    rel = adj_close.loc[index, valid] / adj_close.loc[first, valid]
    port = rel.mean(axis=1)                     # buy-and-hold with 1/N initial weights
    ret = port.pct_change()
    ret.iloc[0] = 0.0
    return ret


def trade_stats(trades: pd.DataFrame) -> dict:
    t = trades[trades["closed"]] if len(trades) else trades
    if not len(t):
        return {"n_trades": 0}
    w = t["net_pnl"] > 0
    gp, gl = t.loc[w, "net_pnl"].sum(), -t.loc[~w, "net_pnl"].sum()
    return {"n_trades": int(len(t)), "win_rate": float(w.mean()), "profit_factor": float(gp / gl) if gl > 0 else float("nan"),
            "avg_holding_sessions": float(t["holding_sessions"].mean()), "exit_reason_mix": t["exit_reason"].value_counts().to_dict(),
            "net_pnl": float(t["net_pnl"].sum()), "price_pnl": float(t["price_pnl"].sum()),
            "dividend_cash": float(t["dividend_cash"].sum()), "commission": float(t["commission"].sum()),
            "slippage": float(t["slippage"].sum()), "borrow": float(t["borrow"].sum())}


# Published metric fields that belong to each path-dependent family (Revision 4 methodology D5 reliability table).
# Fields of a family classified "suppressed" are REMOVED from the published metrics (never labelled and left in place).
FAMILY_FIELDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "volatility": (("perf", "volatility"),),
    "sharpe": (("perf", "sharpe"),),
    "sortino": (("perf", "sortino"),),
    "max_drawdown": (("perf", "max_drawdown"),),
    "calmar": (("perf", "calmar"),),
    "beta_regression": (("beta_to_spy_all_sessions",), ("beta_to_spy_invested_sessions",)),
    "hedged_returns": (("hedged_returns",),),
    "exposure_statistics": tuple(("capital_efficiency_diagnostics", k) for k in (
        "avg_gross_frac", "avg_gross_frac_invested_sessions", "fraction_invested", "R_G_pnl_per_gross_dollar_session",
        "R_G_annualised_x252", "max_gross_frac", "max_abs_net_frac", "max_open_pairs")),
}
assert set(FAMILY_FIELDS) == set(PATH_DEPENDENT)


def reliability(run_status: str, had_events: bool) -> dict[str, str]:
    """Classification of every metric family (Revision 4, D15d). 'valid', 'suppressed' or 'diagnostic_only'.

    * Stale-marked interim valuation (any orphan or stale-mark event): the path-dependent families are 'suppressed' and are
      omitted from the published output by :func:`apply_reliability`. The realised-trade families stay 'valid' in a
      completed run and are 'diagnostic_only' in an incomplete run ("for an incomplete run all metrics are diagnostics only").
    * Incomplete / halted / reconciliation_failed without any stale-mark event: nothing is stale-marked, so nothing is
      suppressed, but every family is 'diagnostic_only' and is published only under the NOT FINAL banner.
    """
    incomplete = run_status.startswith("incomplete") or run_status in ("halted_incomplete", "reconciliation_failed")
    base = {"period_end_equity": "valid", "total_and_annualised_return": "valid", "realised_trade_pnl": "valid",
            "costs_borrow_dividends_of_trades": "valid", "trade_counts": "valid"}
    if incomplete:
        base = {k: "diagnostic_only" for k in base}
        out = dict(base)
        out.update({k: ("suppressed" if had_events else "diagnostic_only") for k in PATH_DEPENDENT})
        return out
    if had_events:
        out = dict(base)
        out.update({k: "suppressed" for k in PATH_DEPENDENT})
        out["trades_entered_during_stale_span"] = "affected_unless_entries_suspended"
        return out
    out = dict(base)
    out.update({k: "valid" for k in PATH_DEPENDENT})
    return out


def apply_reliability(published: dict, rel: dict[str, str]) -> list[str]:
    """Remove, from every span of ``published``, the fields of each family classified 'suppressed'.

    Returns the removed field paths (``span.path.to.field``); empty (and ``published`` untouched) when nothing is suppressed,
    so a clean run's metrics are byte-for-byte what they were before this correction.
    """
    removed: list[str] = []
    for fam, status in rel.items():
        if status != "suppressed":
            continue
        for span_name, span in published.get("spans", {}).items():
            for path in FAMILY_FIELDS.get(fam, ()):
                node = span
                for key in path[:-1]:
                    node = node.get(key) if isinstance(node, dict) else None
                    if node is None:
                        break
                if isinstance(node, dict) and path[-1] in node:
                    del node[path[-1]]
                    removed.append(f"{span_name}." + ".".join(path))
    return removed


def meaningful(n_trades: int, n_clusters: int, min_trades: int, min_clusters: int) -> bool:
    return n_trades >= min_trades and n_clusters >= min_clusters
