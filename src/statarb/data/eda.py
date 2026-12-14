"""Exploratory data analysis and the data-quality report (Phase 2).

All functions work on a ``CleanResult`` and return tables or write figures; nothing here
alters data. Correlations are of daily LOG RETURNS of Adj Close (total return), never of
price levels. EDA descriptive statistics over the full sample are for understanding the
data only; they do not feed pair selection (which is walk-forward, Phase 3).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statarb.config import get_universe_tickers as get_universe_tickers_from
from statarb.data import corporate_actions as ca
from statarb.data import reconcile as rc  # noqa: E402
from statarb.data.clean import CleanResult  # noqa: E402


def log_returns(result: CleanResult) -> pd.DataFrame:
    return np.log(result.adj_close / result.adj_close.shift(1))


def return_summary(result: CleanResult, trading_days: int = 252) -> pd.DataFrame:
    r = log_returns(result)
    out = pd.DataFrame({
        "n_obs": r.count(),
        "ann_return": r.mean() * trading_days,
        "ann_vol": r.std() * np.sqrt(trading_days),
        "skew": r.skew(),
        "excess_kurtosis": r.kurt(),
        "min_daily": r.min(),
        "max_daily": r.max(),
    })
    out["first_date"] = [result.adj_close[t].first_valid_index() for t in out.index]
    return out


def group_correlation_table(result: CleanResult, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Within-group pairwise return correlations (descriptive; NOT a cointegration test)."""
    r = log_returns(result)
    rows = []
    for g, members in groups.items():
        m = [t for t in members if t in r.columns]
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                pair = r[[m[i], m[j]]].dropna()
                rows.append({"group": g, "a": m[i], "b": m[j], "n_obs": len(pair),
                             "return_corr": float(pair.corr().iloc[0, 1]) if len(pair) > 2 else np.nan})
    return pd.DataFrame(rows)


def coverage_table(result: CleanResult) -> pd.DataFrame:
    """Valid observations per ticker per calendar year."""
    valid = result.adj_close.notna()
    return valid.groupby(valid.index.year).sum().T


def period_coverage(result: CleanResult, cfg: dict[str, Any]) -> pd.DataFrame:
    """Tickers and observation counts available in each chronological period."""
    rows = []
    for name, p in cfg["periods"].items():
        w = result.adj_close.loc[p["start"]:p["end"]]
        full = w.notna().all()
        rows.append({"period": name, "start": p["start"], "end": p["end"], "n_days": int(len(w)),
                     "tickers_complete": int(full.sum()), "tickers_partial": int((w.notna().any() & ~full).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Corporate actions, ledger reconciliation, outliers, counters (real-data checks)
# ---------------------------------------------------------------------------
def corporate_actions_table(raw: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
                            cfg: dict[str, Any], tickers: list[str]) -> pd.DataFrame:
    """Every entry of the 'Stock Splits' column, classified by the rule in ``corporate_actions``.

    ``kind`` is ``genuine_split`` (ratio or reciprocal an integer >= 2) or ``spinoff_like``
    (anything else: a spin-off or distribution that Yahoo records as a split; NOT a split).
    ``value_fraction`` is the distributed value fraction 1 - 1/k for spin-off-like events.
    ``check`` is 'ok' or the finding of ``reconcile.check_splits``; for |ln k| <= tolerance it is
    'declared_split_small_ratio' (the price-jump test cannot decide), which is informational.
    """
    q = cfg["data"]["quality"]
    tol = cfg["corporate_actions"]["integer_ratio_tolerance"]
    rows = []
    for t in tickers:
        if t not in raw:
            continue
        df = raw[t].reindex(calendar)
        close = df["close"].where(df["close"] > 0)
        adj = df["adj_close"].where(df["adj_close"] > 0)
        spl = df["stock_splits"].fillna(0.0)
        found = rc.check_splits(close, spl, q["split_ratio_tolerance"], q["undeclared_split_min_abs_return"],
                                q["undeclared_split_tolerance"])
        finding = dict(zip(found["date"], found["kind"])) if len(found) else {}
        events = ca.classify_events(spl, tol)
        for _, e in events.iterrows():
            d = e["date"]
            i = calendar.get_loc(d)
            if i == 0:
                continue
            rows.append({
                "ticker": t, "date": d, "stock_splits_value": e["ratio"], "kind": e["kind"],
                "value_fraction": e["value_fraction"], "factor_decimals": int(e["factor_decimals"]),
                "close_ratio": float(close.iloc[i] / close.iloc[i - 1]),
                "adj_close_ratio": float(adj.iloc[i] / adj.iloc[i - 1]),
                "check": finding.get(d, "ok"),
            })
    return pd.DataFrame(rows, columns=["ticker", "date", "stock_splits_value", "kind", "value_fraction",
                                       "factor_decimals", "close_ratio", "adj_close_ratio", "check"])


def dividend_inconsistency_impact(result: CleanResult) -> pd.DataFrame:
    """For tickers whose Dividends look unscaled while Close is back-adjusted: how much Adj Close
    overstates the units-consistent total return. A diagnostic; Adj Close is NOT replaced."""
    rows = []
    q = result.quality
    bad = q.loc[q.get("dividend_scale_verdict") == "unscaled_inconsistent", "ticker"] if "dividend_scale_verdict" in q else []
    for t in bad:
        if t not in result.close.columns:
            continue
        o = ca.adj_close_overstatement(result.close[t], result.dividends[t], result.splits[t])
        rows.append({"ticker": t, "overstatement_bp_per_year": o.annual_bp,
                     f"mean_{o.window}d_window_bp": o.mean_window_bp, f"max_{o.window}d_window_bp": o.max_window_bp,
                     "share_of_days_before_last_event": float((ca.cumulative_factor(result.close.index, result.splits[t]) > 1.0000001).mean())})
    return pd.DataFrame(rows, columns=["ticker", "overstatement_bp_per_year", "mean_60d_window_bp",
                                       "max_60d_window_bp", "share_of_days_before_last_event"])


def _cagr(series: pd.Series, trading_days: int = 252) -> float:
    s = series.dropna()
    return float((s.iloc[-1] / s.iloc[0]) ** (trading_days / (len(s) - 1)) - 1.0) if len(s) > 1 else float("nan")


def rebuild_validation_table(result: CleanResult) -> pd.DataFrame:
    """Method check. ``rms_yahoo_formula_bp`` rebuilds Adj Close with Yahoo's formula from Close and the
    Dividends as given and compares daily log returns with Yahoo's Adj Close (must be ~0 for every ticker: the
    method is Yahoo's). ``rms_rescaled_bp`` does the same after dividing Dividends by F: ~0 only where the
    dividends really are in traded units. Verified tickers must NOT fit when rescaled; the unit-inconsistent one must."""
    q = result.quality.set_index("ticker")
    rows = []
    for t in result.included:
        st = q.loc[t, "dividend_units_status"]
        if st not in ("verified_scaled", "unscaled_rebuilt"):
            continue
        c, d, sp, a = result.close[t], result.dividends[t], result.splits[t], result.adj_close[t]
        ya = np.log(a / a.shift(1)).dropna()
        g = np.log(ca.rebuilt_adj_close(c, d, sp, False) / ca.rebuilt_adj_close(c, d, sp, False).shift(1)).dropna()
        r = np.log(ca.rebuilt_adj_close(c, d, sp, True) / ca.rebuilt_adj_close(c, d, sp, True).shift(1)).dropna()
        rows.append({"ticker": t, "dividend_units_status": st,
                     "rms_yahoo_formula_bp": float(np.sqrt(((g - ya) ** 2).mean()) * 1e4),
                     "rms_rescaled_bp": float(np.sqrt(((r - ya) ** 2).mean()) * 1e4)})
    return pd.DataFrame(rows, columns=["ticker", "dividend_units_status", "rms_yahoo_formula_bp", "rms_rescaled_bp"])


def rebuild_comparison_tables(result: CleanResult, cfg: dict[str, Any], window: int = 60) -> dict[str, pd.DataFrame]:
    """Rebuilt vs Yahoo Adj Close for tickers whose signal source is the rebuilt series: annualised returns,
    rolling-``window`` returns, calendar-year returns and implied dividend yields. Yahoo data are not changed."""
    td = cfg["evaluation"]["trading_days_per_year"]
    q = result.quality.set_index("ticker")
    tick = [t for t in result.included if q.loc[t, "signal_source"] != "yahoo_adj_close"]
    summ, roll, yearly, yld = [], [], [], []
    for t in tick:
        y, rb = result.adj_close[t], result.signal_adj_close[t]
        spans = {"full": (y.index[0], y.index[-1])}
        for n in ("train", "validation", "test"):
            a, b = (pd.Timestamp(cfg["periods"][n]["start"]), pd.Timestamp(cfg["periods"][n]["end"]))
            spans[n] = (a, b)
        for name, (a, b) in spans.items():
            yy, rr = y.loc[a:b], rb.loc[a:b]
            cy, cr = _cagr(yy, td), _cagr(rr, td)
            summ.append({"ticker": t, "span": name, "yahoo_cagr_pct": 100 * cy, "rebuilt_cagr_pct": 100 * cr,
                         "difference_bp_per_year": 1e4 * (cy - cr)})
        ry = np.log(y / y.shift(window)).dropna()
        rr = np.log(rb / rb.shift(window)).dropna()
        dd = (ry - rr) * 1e4
        roll.append({"ticker": t, "window_sessions": window, "n_windows": len(dd), "mean_diff_bp": dd.mean(),
                     "median_diff_bp": dd.median(), "p05_diff_bp": dd.quantile(0.05), "p95_diff_bp": dd.quantile(0.95),
                     "min_diff_bp": dd.min(), "max_diff_bp": dd.max(),
                     "share_windows_diff_gt_10bp": float((dd.abs() > 10).mean()),
                     "yahoo_window_return_pct_mean": 100 * (np.exp(ry.mean()) - 1),
                     "rebuilt_window_return_pct_mean": 100 * (np.exp(rr.mean()) - 1)})
        for yr, g in y.groupby(y.index.year):
            gr = rb.loc[g.index]
            if len(g) > 1:
                yearly.append({"ticker": t, "year": int(yr), "yahoo_return_pct": 100 * (g.iloc[-1] / g.iloc[0] - 1),
                               "rebuilt_return_pct": 100 * (gr.iloc[-1] / gr.iloc[0] - 1)})
        f = ca.cumulative_factor(result.close.index, result.splits[t])
        d = result.dividends[t]
        pay = d > 0
        prev = result.close[t].shift(1)
        traded_prev = prev * f.shift(1)
        yy_ = (d / prev)[pay]                   # what Yahoo's Adj Close implicitly assumes (dividend over back-adjusted price)
        tr_ = (d / traded_prev)[pay]            # actual dividend over the price that traded
        dfy = pd.DataFrame({"yahoo_implied_pct": 100 * yy_, "traded_basis_pct": 100 * tr_})
        for yr, g in dfy.groupby(dfy.index.year):
            yld.append({"ticker": t, "year": int(yr), "yahoo_implied_annual_yield_pct": g["yahoo_implied_pct"].sum(),
                        "traded_basis_annual_yield_pct": g["traded_basis_pct"].sum(), "n_dividends": len(g)})
    out = {"summary": pd.DataFrame(summ), "rolling": pd.DataFrame(roll), "yearly": pd.DataFrame(yearly),
           "yield": pd.DataFrame(yld)}
    for k, v in out.items():
        if v.empty:
            out[k] = pd.DataFrame(columns=["ticker"])
    return out


def ledger_reconciliation_table(result: CleanResult, cfg: dict[str, Any]) -> pd.DataFrame:
    """Buy-and-hold ledger vs total-return P&L per ticker, side and window (full sample + 3 periods).

    data_gap_bps      ledger with dividends reinvested vs Adj Close return (must be ~0)
    convention_gap_bps cash-dividend ledger vs Adj Close return (a convention difference)
    dividend_pct      cash dividends received (long) or owed (short) as % of entry notional
    """
    tol = cfg["price_methodology"]["reconcile_tolerance_bps"]
    conv = result.quality.set_index("ticker")["adjustment_convention"] if "adjustment_convention" in result.quality else {}
    windows = {"full": (result.calendar[0], result.calendar[-1])}
    for name, p in cfg["periods"].items():
        windows[name] = (pd.Timestamp(p["start"]), pd.Timestamp(p["end"]))
    rows = []
    for t in result.included:
        close, div, adj = result.close[t], result.dividends[t], result.adj_close[t]
        c = conv.get(t, "prev_close") if hasattr(conv, "get") else "prev_close"
        for w, (a, b) in windows.items():
            idx = close.dropna().index
            idx = idx[(idx >= a) & (idx <= b)]
            if len(idx) < 2:
                continue
            for side, sh in (("long", 1.0), ("short", -1.0)):
                shares = sh * 1e6 / float(close.loc[idx[0]])
                r = rc.reconcile_position(close, div, adj, shares, idx[0], idx[-1], tol, c)
                base = abs(r.ledger.entry_notional)
                rows.append({
                    "ticker": t, "window": w, "side": side, "entry": idx[0], "exit": idx[-1],
                    "dividends_counted": r.ledger.dividends_counted,
                    "dividend_pct": 100 * r.ledger.dividend_cash / base,
                    "price_pnl_pct": 100 * r.ledger.price_pnl / base,
                    "ledger_total_pct": 100 * r.ledger.total / base,
                    "total_return_pct": 100 * r.total_return_pnl / base,
                    "data_gap_bps": r.reinvested_vs_tr_bps,
                    "convention_gap_bps": r.cash_vs_tr_bps,
                    "within_tolerance": r.within_tolerance,
                })
    return pd.DataFrame(rows)


def holding_window_gaps(result: CleanResult, cfg: dict[str, Any], horizon: int | None = None) -> pd.DataFrame:
    """Reconciliation over EVERY holding window of ``horizon`` sessions (default: max_holding_days).

    Vectorised equivalent of ``reconcile_position`` for a long position entered on each day and
    held ``horizon`` sessions. A short position has the mirror-image values.
    """
    h = int(horizon or cfg["signal"]["max_holding_days"])
    conv = result.quality.set_index("ticker")["adjustment_convention"]
    rows = []
    for t in result.included:
        C, D, A = (result.close[t].to_numpy(float), result.dividends[t].to_numpy(float),
                   result.adj_close[t].to_numpy(float))
        n = len(C)
        if n <= h:
            continue
        prev = np.r_[np.nan, C[:-1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (-np.log(1 - D / prev) if conv.get(t, "prev_close") == "prev_close" else np.log(1 + D / C))
        g = np.nan_to_num(g, nan=0.0)
        cum_g, cum_d = np.cumsum(g), np.cumsum(np.nan_to_num(D))
        s, e = np.arange(0, n - h), np.arange(h, n)
        cash = (C[e] - C[s] + cum_d[e] - cum_d[s]) / C[s]
        tr = A[e] / A[s] - 1
        reinv = C[e] / C[s] * np.exp(cum_g[e] - cum_g[s]) - 1
        data_gap, conv_gap = 1e4 * (reinv - tr), 1e4 * (cash - tr)
        div_bps = 1e4 * (cum_d[e] - cum_d[s]) / C[s]
        rows.append({
            "ticker": t, "horizon_days": h, "n_windows": int(len(s)),
            "mean_dividend_bps": float(div_bps.mean()), "max_dividend_bps": float(div_bps.max()),
            "mean_abs_data_gap_bps": float(np.abs(data_gap).mean()), "max_abs_data_gap_bps": float(np.abs(data_gap).max()),
            "mean_abs_convention_gap_bps": float(np.abs(conv_gap).mean()),
            "max_abs_convention_gap_bps": float(np.abs(conv_gap).max()),
        })
    return pd.DataFrame(rows)


def largest_moves_table(result: CleanResult, n: int = 15) -> pd.DataFrame:
    """The n largest absolute daily total-return moves, with context from the corporate-action columns."""
    r = log_returns(result).stack().rename("log_return").reset_index()
    r.columns = ["date", "ticker", "log_return"]
    r["abs"] = r["log_return"].abs()
    r = r.sort_values("abs", ascending=False).head(n).drop(columns="abs")
    ctx = []
    for _, row in r.iterrows():
        d, t = row["date"], row["ticker"]
        ctx.append("dividend" if result.dividends.loc[d, t] > 0 else
                   "stock_splits_value" if result.splits.loc[d, t] > 0 else "none recorded")
    r["corporate_action_that_day"] = ctx
    return r.reset_index(drop=True)


def quality_counters(result: CleanResult) -> pd.DataFrame:
    """Aggregate data-quality counters over the included tickers."""
    q = result.quality[result.quality["included"]]
    cols = ["raw_rows", "rows_outside_calendar", "events_outside_calendar", "nonpositive_price_rows",
            "internal_missing_days", "filled_days", "zero_volume_days", "ohlc_inconsistent_days",
            "adjustment_breaks", "split_findings", "large_return_days", "large_dividend_events",
            "n_dividend_events", "n_split_events"]
    out = [{"check": c, "total": int(q[c].sum()), "tickers_affected": int((q[c] > 0).sum())}
           for c in cols if c in q.columns]
    out.append({"check": "longest_stale_run_days (max over tickers)",
                "total": int(q["max_stale_run"].max()), "tickers_affected": int((q["max_stale_run"] >= 5).sum())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def plot_normalised_prices(result: CleanResult, groups: dict[str, list[str]], path: Path) -> str:
    gs = [(g, [t for t in m if t in result.adj_close.columns]) for g, m in groups.items()]
    gs = [(g, m) for g, m in gs if m]
    ncols = 3
    nrows = int(np.ceil(len(gs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.2 * nrows), squeeze=False)
    for ax, (g, m) in zip(axes.ravel(), gs):
        base = result.adj_close[m].apply(lambda s: s / s.dropna().iloc[0])
        base.plot(ax=ax, logy=True, lw=0.9, legend=False)
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("")
        ax.legend(m, fontsize=6, ncol=2)
    for ax in axes.ravel()[len(gs):]:
        ax.axis("off")
    fig.suptitle("Total-return index by group (Adj Close, rebased to 1, log scale)")
    return _save(fig, path)


def plot_missing_heatmap(result: CleanResult, path: Path) -> str:
    miss = (~result.adj_close.notna()).astype(int)
    monthly = miss.groupby([miss.index.year, miss.index.month]).mean().T
    fig, ax = plt.subplots(figsize=(14, max(4, 0.18 * len(monthly))))
    im = ax.imshow(monthly.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_yticks(range(len(monthly))); ax.set_yticklabels(monthly.index, fontsize=6)
    years = [i for i, (y, m) in enumerate(monthly.columns) if m == 1]
    ax.set_xticks(years); ax.set_xticklabels([monthly.columns[i][0] for i in years], fontsize=7)
    ax.set_title("Share of missing observations per ticker-month (after cleaning)")
    fig.colorbar(im, ax=ax, fraction=0.02)
    return _save(fig, path)


def plot_correlation_heatmap(result: CleanResult, path: Path) -> str:
    c = log_returns(result).corr()
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=90, fontsize=5)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.columns, fontsize=5)
    ax.set_title("Daily log-return correlation (full sample, descriptive only)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    return _save(fig, path)


def plot_return_distribution(result: CleanResult, path: Path) -> str:
    r = log_returns(result).stack()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r.clip(-0.1, 0.1), bins=200, color="#4C78A8")
    ax.set_yscale("log")
    ax.set_title("Pooled daily log returns (clipped to +/-10% for display)")
    return _save(fig, path)


def plot_adjustment_residuals(result: CleanResult, path: Path) -> str:
    q = result.quality.dropna(subset=["max_abs_residual_bps"]) if "max_abs_residual_bps" in result.quality else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(q):
        q = q.sort_values("max_abs_residual_bps", ascending=False)
        ax.bar(q["ticker"], q["max_abs_residual_bps"], color="#E45756")
        ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.set_ylabel("bps")
    ax.set_title("Largest daily |Adj Close vs Close+Dividends| residual per ticker")
    return _save(fig, path)


def make_figures(result: CleanResult, cfg: dict[str, Any], figures_dir: Path) -> list[str]:
    g = cfg["universe"]["groups"]
    return [
        plot_normalised_prices(result, g, figures_dir / "eda_normalised_prices.png"),
        plot_missing_heatmap(result, figures_dir / "eda_missing_data.png"),
        plot_correlation_heatmap(result, figures_dir / "eda_return_correlation.png"),
        plot_return_distribution(result, figures_dir / "eda_return_distribution.png"),
        plot_adjustment_residuals(result, figures_dir / "eda_adjustment_residuals.png"),
    ]


# ---------------------------------------------------------------------------
# Data quality report (markdown)
# ---------------------------------------------------------------------------
def _md(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    if df is None or df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) and pd.notna(v) else
                         ("" if (not isinstance(v, str) and pd.isna(v)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_quality_report(result: CleanResult, cfg: dict[str, Any], raw_manifest: dict[str, Any],
                         integrity: pd.DataFrame, extras: dict[str, pd.DataFrame] | None = None) -> str:
    q = result.quality
    n_univ = len(q)
    inc = int(q["included"].sum())
    cal = result.calendar_info
    parts = [
        "# Data Quality Report (Phase 2)\n",
        "Generated by `scripts/run_phase2.py` from the raw files listed in the download manifest. "
        "Every number below is computed from the data; nothing is hand-written.\n",
        "## 1. Download status\n",
        f"- Source: {raw_manifest.get('source')}; download time (UTC): {raw_manifest.get('created_utc')}",
        f"- Environment: {raw_manifest.get('environment')}",
        f"- Tickers in manifest: {raw_manifest.get('n_tickers')}; failed downloads: {raw_manifest.get('n_failed')}",
        f"- File integrity (SHA-256 vs manifest): {int(integrity['hash_ok'].sum())} of {len(integrity)} OK",
    ]
    bad = integrity[~integrity["hash_ok"]]
    if len(bad):
        parts.append("- **Integrity or download problems:**\n\n" + _md(bad))
    parts += [
        "\n## 2. Calendar\n",
        f"- Reference ticker {cal['reference']}: {cal['n_days']} sessions, {cal['start']} to {cal['end']}",
        f"- Weekend dates in calendar: {cal['weekend_dates']}",
        f"- Dates missing from the reference but present in at least half of other tickers: "
        f"{cal['dates_missing_from_reference_but_in_most_tickers'] or 'none'}",
        "\n## 3. Universe outcome\n",
        f"- Universe tickers: {n_univ}; included: {inc}; excluded: {n_univ - inc}",
        "\n### Exclusions and reasons\n", _md(result.exclusions),
        "\n## 4. Completeness (included tickers)\n",
    ]
    cols = [c for c in ("ticker", "first_valid", "last_valid", "history_fraction", "internal_missing_days",
                        "max_gap_run", "filled_days", "rows_outside_calendar", "events_outside_calendar")
            if c in q.columns]
    parts.append(_md(q[q["included"]][cols]))
    parts += ["\n## 5. Price-methodology checks (Close vs Adj Close vs Dividends vs Splits)\n"]
    conv = q[q["included"]].get("adjustment_convention")
    if conv is not None:
        parts.append(f"- Adjustment convention fitted per ticker: {conv.value_counts().to_dict()}")
    pcols = [c for c in ("ticker", "n_dividend_events", "n_split_events", "max_abs_residual_bps",
                         "cumulative_gap_bps", "adjustment_breaks", "split_findings",
                         "large_dividend_events", "large_return_days") if c in q.columns]
    parts.append(_md(q[q["included"]][pcols]))
    ex = extras or {}
    if "corporate_actions" in ex:
        cat = ex["corporate_actions"]
        n_sp = cat[cat["kind"] == ca.SPINOFF]
        parts += ["\n### Every entry in the 'Stock Splits' column, classified\n",
                  f"{len(cat)} entries across {cat['ticker'].nunique()} tickers: "
                  f"**{int((cat['kind'] == ca.GENUINE).sum())} genuine splits** (ratio or reciprocal is an integer >= 2) and "
                  f"**{len(n_sp)} spin-off-like events across {n_sp['ticker'].nunique()} tickers** "
                  f"({', '.join(sorted(n_sp['ticker'].unique()))}). Spin-off-like entries are NOT stock splits: the holder "
                  "also receives a separate security whose prices are not in the data. `value_fraction` = 1 - 1/k is the "
                  "share of value distributed. `close_ratio` is the Close return on the event day: Yahoo's factor is value-based (1/(1 - V/P_prev)), so it is the parent's own return ex-distribution, an ordinary market move that can be several percent, NOT forced to 1; "
                  "`declared_split_small_ratio` means the price-jump test cannot decide (informational).\n",
                  _md(cat)]
    if "dividend_scale" in ex and len(ex["dividend_scale"]):
        ds = ex["dividend_scale"]
        parts += ["\n### Are Dividends in the same units as the back-adjusted Close?\n",
                  "Round-amount test per segment between corporate actions (independent of Adj Close): "
                  "`scaled_consistent` = Dividends x F are round amounts, `unscaled_inconsistent` = Dividends themselves "
                  "are round while Close is back-adjusted, `indeterminate` = test cannot decide (ETFs, half-cent payers, "
                  "small factors).\n",
                  _md(ds[ds["verdict"] != "not_tested"])]
    if "rebuild_validation" in ex and len(ex["rebuild_validation"]):
        parts += ["\n### Rebuilt total-return series for unit-inconsistent dividends (T)\n",
                  "Yahoo data are unchanged (`prices_adj_close.csv`); the rebuilt series is in `prices_signal_adj_close.csv` "
                  "and is the signal series only for tickers whose `signal_source` is not `yahoo_adj_close`. Method "
                  "check: Yahoo's formula applied to Close and Dividends as given reproduces Yahoo's Adj Close for every "
                  "ticker (`rms_yahoo_formula_bp`); rescaling Dividends by F fits only where the dividends are in traded units.\n",
                  _md(ex["rebuild_validation"])]
        for key, title in (("rebuild_summary", "Annualised return, Yahoo vs rebuilt"),
                           ("rebuild_rolling", "Rolling 60-session return difference (Yahoo - rebuilt)"),
                           ("rebuild_yearly", "Calendar-year return, Yahoo vs rebuilt"),
                           ("rebuild_yield", "Dividend yield implied by Yahoo vs on the traded basis")):
            if key in ex and len(ex[key]):
                parts += [f"\n**{title}**\n", _md(ex[key])]
    if "dividend_units_status" in result.quality.columns:
        st = result.quality[result.quality["ticker"].isin(get_universe_tickers_from(cfg))]
        counts = st["dividend_units_status"].value_counts(dropna=False).to_dict()
        unv = sorted(st.loc[st["dividend_units_status"] == "unverified", "ticker"])
        parts += ["\n### Dividend-unit status per ticker\n", f"Counts: {counts}. **Unverified (test indeterminate, NOT "
                  f"classified as verified; Yahoo Adj Close used as is): {', '.join(unv)}.**\n"]
    if "dividend_assessment" in ex:
        da = ex["dividend_assessment"]
        parts += ["\n### Stricter dividend-unit assessment (Close, Dividends, Stock Splits, factors)\n",
                  "**Limit: every check below uses the same Yahoo files. Agreement is internal consistency of one vendor, not "
                  "independent validation.** M1 round amounts (binomial test, adjusted over 3 grids), M2 annual-dividend "
                  "continuity across genuine splits only (spin-offs are excluded: companies reset dividends there), "
                  "M3 ex-date price drop (diagnostic only, not scored). Classes: verified_scaled, "
                  "verified_unscaled_reconstructable, unverified_insufficient_evidence, inconsistent_unreconstructable; "
                  "ambiguity is never forced into a verified class.\n",
                  _md(ex["dividend_assessment_summary"]), "\n", _md(da)]
    if "independent_summary" in ex:
        isum = ex["independent_summary"]
        cols = [c for c in ("ticker", "dividend_units_assessment", "verdict", "n_records", "n_matched", "n_informative",
                            "share_fit_scaled", "share_fit_unscaled", "source", "retrieved") if c in isum.columns]
        parts += ["\n### Independent-source comparison of dividend units (issuer / fund records vs Yahoo raw Dividends)\n",
                  "Published amounts and dates were compared with Yahoo's raw Dividends under both unit hypotheses. Thresholds "
                  "were fixed in the config before any comparison (tolerance 1%, >= 8 informative rows, confirm >= 0.9, "
                  "reject <= 0.1). **This does not change the frozen classification;** it is shown beside it. Where no official "
                  "table could be retrieved the verdict is `no_independent_source_retrieved`, not a guess. Source URLs and "
                  "retrieval dates are in `data/external/independent_dividends.csv`.\n",
                  _md(isum[cols])]
        det = ex.get("independent_details")
        if det is not None and len(det) and {"informative", "fits_scaled", "fits_unscaled"} <= set(det.columns):
            miss = det[det["informative"].astype(bool) & ~det["fits_scaled"].astype(bool) & ~det["fits_unscaled"].astype(bool)]
            parts += ["\nInformative rows that fit NEITHER hypothesis (kept visible):\n", _md(miss) if len(miss) else "none\n"]
    if "universes" in ex:
        un = ex["universes"]
        parts += ["\n### Two-universe configuration for Phase 3\n",
                  "Primary (conservative): verified or unaffected dividend units, T via its rebuilt series, USO if its history is "
                  "suitable. Expanded (sensitivity): all tickers in the clean panel with their flags preserved. Selection and the "
                  "FDR correction run independently per universe in Phase 3.\n",
                  _md(un["pair_counts"]), "\n", _md(un["membership"][["ticker", "group", "dividend_units_assessment", "signal_source",
                  "independent_validation", "in_primary", "in_expanded", "primary_reason"]])]
    if "spinoff_windows" in ex:
        sw = ex["spinoff_windows"]["lookback"]
        parts += ["\n### Spin-off exclusion of pairs from formation windows\n",
                  "Rule: a pair is ineligible for a formation window if either ticker has a spin-off-like ex-date inside it "
                  "(inclusive). Approved convention: each trading window uses the 504 sessions BEFORE it, even across the "
                  "previous period; the two early training windows without 504 sessions of history are unavailable.\n",
                  _md(sw["total"]), _md(sw["per_period"]), _md(sw["by_ticker"])]
    if "sensitivity" in ex:
        sn = ex["sensitivity"]["strict"]
        parts += ["\n### Sensitivity: unverified tickers included vs excluded\n",
                  f"Unverified set ({len(sn['tickers'])}): {', '.join(sn['tickers'])}. Compared: candidate and eligible pairs "
                  "(spin-off rule) and pairs passing the descriptive log-return correlation screen, using only data inside "
                  "each formation window. **Selected pairs and research results do not exist yet** (cointegration tests, "
                  "pair selection and backtest belong to Phase 3+; statsmodels is not installed in this environment) and are "
                  "not estimated here.\n",
                  _md(sn["total"]), _md(sn["per_period"]),
                  "\n**Hypothetical** exposure if these tickers' dividends were in traded units (arithmetic on the real "
                  "columns under that hypothesis, not evidence that it holds; positive = Yahoo would overstate):\n",
                  _md(sn["hypothetical"])]
    if "dividend_impact" in ex and len(ex["dividend_impact"]):
        parts += ["\n### Impact of unit-inconsistent dividends on Adj Close (diagnostic; Adj Close not replaced)\n",
                  _md(ex["dividend_impact"])]
    if "ledger_windows" in ex:
        lw = ex["ledger_windows"]
        summ = lw.groupby(["window", "side"]).agg(
            n=("ticker", "size"), max_abs_data_gap_bps=("data_gap_bps", lambda x: x.abs().max()),
            all_within_tolerance=("within_tolerance", "all"),
            median_dividend_pct=("dividend_pct", "median"),
            median_convention_gap_bps=("convention_gap_bps", "median"),
            max_abs_convention_gap_bps=("convention_gap_bps", lambda x: x.abs().max())).reset_index()
        parts += ["\n## 6. Ledger vs adjusted-price (total-return) reconciliation\n",
                  "Buy-and-hold positions of every included ticker, long and short, over the full sample and each "
                  "chronological period. `data_gap` tests the data (ledger with dividends reinvested vs Adj Close "
                  "return; must be ~0). `convention_gap` is cash-dividend ledger vs Adj Close return: a convention "
                  "difference that grows with holding time and is not an error. A short's dividend liability is the "
                  "negative of the long's `dividend_pct`.\n", _md(summ)]
    if "ledger_holding" in ex:
        lh = ex["ledger_holding"]
        h = int(lh["horizon_days"].iloc[0])
        parts += [f"\n### Every {h}-session holding window (the strategy's maximum holding period)\n",
                  f"- Windows evaluated: {int(lh['n_windows'].sum())} across {len(lh)} tickers",
                  f"- Largest |data gap|: {lh['max_abs_data_gap_bps'].max():.4f} bp; mean over tickers: "
                  f"{lh['mean_abs_data_gap_bps'].mean():.4f} bp",
                  f"- Largest |convention gap|: {lh['max_abs_convention_gap_bps'].max():.2f} bp; mean over tickers: "
                  f"{lh['mean_abs_convention_gap_bps'].mean():.3f} bp",
                  f"- Largest dividend inside one window: {lh['max_dividend_bps'].max():.1f} bp of entry price\n"]
    parts += ["\n## 7. Flagged events (kept in the data, not removed)\n"]
    fl = result.flagged
    if len(fl):
        parts.append("Counts by kind:\n\n" + _md(fl.groupby("kind").size().rename("count").reset_index()))
        parts.append("\nAll flagged events (first 100):\n\n" + _md(fl.head(100)))
    else:
        parts.append("_none_\n")
    if "counters" in ex:
        parts += ["\n## 8. Aggregate quality counters (included tickers)\n", _md(ex["counters"])]
    if "largest_moves" in ex:
        parts += ["\n### Largest absolute daily total-return moves\n", _md(ex["largest_moves"])]
    if "return_summary" in ex:
        parts += ["\n## 9. Return summary (daily log returns of Adj Close, full sample)\n",
                  _md(ex["return_summary"].reset_index().rename(columns={"index": "ticker"}))]
    parts += ["\n## 10. Context series\n", _md(result.context_quality)]
    parts += ["\n## 11. Coverage by chronological period\n", _md(period_coverage(result, cfg))]
    parts += [
        "\n## 12. Known limitations\n",
        "- **Survivorship bias:** the universe is today's liquid names; delisted securities are absent.",
        "- **Circular reconciliation:** Yahoo derives Adj Close from its own Close and Dividends, so the ~0 bp data gap "
        "proves internal consistency, not that Yahoo's dividend or split records are complete or correct. The Stooq "
        "cross-check is disabled, so there is no independent second source.",
        "- **Spin-offs are not splits:** Yahoo records spin-offs and distributions as fractional 'splits' and back-adjusts "
        "Close for them, so historical Close is not the price that traded before such an event. Adj Close embeds the "
        "distributed value as if reinvested in the parent. Traded prices are reconstructed as Close x F and flagged "
        "`exact_split_only` or `estimated_spinoff` (`prices_traded_close_reconstructed.csv`). A position held across a "
        "spin-off ex-date cannot be valued (the spun-off security is not in the data), so the accounting is flat across "
        "such dates (see docs/phase2_corporate_actions.md).",
        "- **Dividend units:** for tickers flagged `unscaled_inconsistent` Yahoo's Adj Close overstates total return; "
        "the size is in the impact table above. No corrected series has been substituted.",
        "- **Calendar** is derived from SPY, not an exchange calendar.",
        "- **Forward-filled values** (at most 3 sessions) are recorded in `filled_mask.csv`; none were needed here.",
        "- **Dividend pay-date lag, taxes and withholding** are ignored.",
        "- **Ticker-level exclusion on full-sample history** ignores that a late-listed ETF could be used in later "
        "walk-forward windows; see the exclusions table.",
    ]
    return "\n".join(parts) + "\n"
