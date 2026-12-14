"""Trade, leg, dividend and reconciliation tables built from an engine result (roadmap T6; D14, D14d).

Everything is leg-level: a leg's entitlement uses ITS OWN entry fill and ITS OWN actual exit fill (e < ex <= x), so an
orphan leg's later exit and its orphan-period dividends are never dropped by a trade-level definition. Open legs of
incomplete runs are reported up to the last processed session and marked ``open_leg_run_incomplete``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FLAG_NOTE = "includes dividends on tickers whose dividend units/amounts are not independently verified"


def flagged_tickers(status_table: pd.DataFrame) -> set[str]:
    """Tickers whose frozen dividend-unit status is 'unverified' or whose assessment is 'unverified_insufficient_evidence'."""
    st = status_table["dividend_units_status"].astype(str)
    asm = status_table["dividend_units_assessment"].astype(str)
    return set(status_table.loc[(st == "unverified") | (asm == "unverified_insufficient_evidence"), "ticker"])


def leg_table(res: dict[str, Any], cal: pd.DatetimeIndex, flagged: set[str], dollar_volume: pd.DataFrame | None = None) -> pd.DataFrame:
    last = res["last_idx"]
    rows = []
    for p in res["positions"]:
        for l in p.legs:
            end = l.x_idx if l.x_idx is not None else last
            ex_in = [(k, c) for (k, c) in l.div_events if l.e_idx < k <= end]
            orphan_ex = [(k, c) for (k, c) in ex_in if p.intended_exit_idx is not None and k > p.intended_exit_idx]
            xp = l.x_price if l.x_price is not None else l.mark
            rows.append({
                "pid": p.pid, "pair_id": p.pair_id, "window_id": p.window_id, "period": p.period, "ticker": l.ticker,
                "direction": "long" if l.q > 0 else "short", "q_panel": l.q, "n_traded": l.n_traded,
                "entry_idx": l.e_idx, "entry_date": cal[l.e_idx], "entry_price": l.e_price,
                "exit_idx": l.x_idx, "exit_date": cal[l.x_idx] if l.x_idx is not None else pd.NaT,
                "exit_price": l.x_price, "open_leg_run_incomplete": l.x_idx is None,
                "orphan": l.orphan_since is not None, "orphan_since_idx": l.orphan_since,
                "stale_marks": l.stale_marks_total,
                "price_pnl": l.q * (xp - l.e_price), "dividend_cash": sum(c for _, c in ex_in),
                "dividend_cash_orphan_period": sum(c for _, c in orphan_ex),
                "n_ex_dates": len(ex_in), "ex_dates": ";".join(str(cal[k].date()) for k, _ in ex_in),
                "commission": l.commission, "slippage": l.slippage, "borrow": l.borrow,
                "flagged_dividend_ticker": l.ticker in flagged,
                "participation_entry": _participation(dollar_volume, l.ticker, l.e_idx, abs(l.q * l.e_price)),
            })
    df = pd.DataFrame(rows)
    if len(df):
        df["net_pnl"] = df["price_pnl"] + df["dividend_cash"] - df["commission"] - df["slippage"] - df["borrow"]
    return df


def _participation(dv: pd.DataFrame | None, ticker: str, e_idx: int, notional: float) -> float:
    """Diagnostic only: leg notional / median dollar volume (Close x Volume) of the 20 sessions up to the signal date."""
    if dv is None or ticker not in dv.columns or e_idx < 21:
        return float("nan")
    med = float(dv[ticker].iloc[e_idx - 21:e_idx - 1 + 1].median())
    return notional / med if med > 0 else float("nan")


def trade_table(res: dict[str, Any], legs: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for p in res["positions"]:
        lg = legs[legs["pid"] == p.pid]
        net = float(lg["net_pnl"].sum()) if len(lg) else 0.0
        fully_closed = not p.open
        rows.append({
            "pid": p.pid, "pair_id": p.pair_id, "window_id": p.window_id, "period": p.period,
            "direction": "long_spread" if p.direction == 1 else "short_spread",
            "signal_date": cal[p.signal_idx], "entry_date": cal[p.e_idx], "entry_idx": p.e_idx,
            "intended_exit_idx": p.intended_exit_idx, "exit_reason": p.exit_reason,
            "exit_date": cal[p.closed_idx] if p.closed_idx is not None else pd.NaT,
            "holding_sessions": (p.closed_idx - p.e_idx) if p.closed_idx is not None else np.nan,
            "initial_gross": p.gross0, "price_pnl": float(lg["price_pnl"].sum()),
            "dividend_cash": float(lg["dividend_cash"].sum()),
            "dividend_cash_orphan_period": float(lg["dividend_cash_orphan_period"].sum()),
            "commission": float(lg["commission"].sum()), "slippage": float(lg["slippage"].sum()),
            "borrow": float(lg["borrow"].sum()), "net_pnl": net, "return_on_gross": net / p.gross0 if p.gross0 else np.nan,
            "rounding_used_estimated_traded_close": p.rounding_estimated, "orphan_event": p.orphan_event,
            "beta": p.beta, "realised_ratio_x_over_y": (abs(p.legs[1].q * p.legs[1].e_price) / abs(p.legs[0].q * p.legs[0].e_price)),
            "ratio_deviation_from_beta": (abs(p.legs[1].q * p.legs[1].e_price) / abs(p.legs[0].q * p.legs[0].e_price)) - p.beta,
            "max_leg_participation": float(lg["participation_entry"].max()) if "participation_entry" in lg else np.nan,
            "closed": fully_closed, "flagged_dividend_ticker_leg": bool(lg["flagged_dividend_ticker"].any()),
        })
    return pd.DataFrame(rows)


def flagged_dividend_report(legs: pd.DataFrame) -> pd.DataFrame:
    """D14d: one row per leg in a flagged ticker that spans at least one ex-date (e_leg < ex <= x_leg)."""
    if legs.empty:
        return legs
    f = legs[legs["flagged_dividend_ticker"] & (legs["n_ex_dates"] > 0)].copy()
    f["note"] = np.where(f["open_leg_run_incomplete"], "open leg, run incomplete", "")
    return f[["pid", "pair_id", "window_id", "period", "ticker", "direction", "entry_date", "exit_date", "ex_dates",
              "dividend_cash", "dividend_cash_orphan_period", "net_pnl", "open_leg_run_incomplete", "note"]]


def dividend_split(legs: pd.DataFrame) -> dict[str, float]:
    if legs.empty:
        return {"flagged": 0.0, "other": 0.0}
    fl = float(legs.loc[legs["flagged_dividend_ticker"], "dividend_cash"].sum())
    return {"flagged": fl, "other": float(legs["dividend_cash"].sum()) - fl}


def reconcile_legs(res: dict[str, Any], legs: pd.DataFrame, close_full: pd.DataFrame, adj_full: pd.DataFrame,
                   div_full: pd.DataFrame, cal: pd.DatetimeIndex, tol_bps: float, convention: str,
                   spinoff_dates: dict[str, list]) -> pd.DataFrame:
    """Per-leg 5 bp data-consistency audit with the leg's OWN dates (internal consistency, not independent verification)."""
    from statarb.data.reconcile import reconcile_position
    rows = []
    for _, r in legs.iterrows():
        xi = int(r["exit_idx"]) if pd.notna(r["exit_idx"]) else int(res["last_idx"])
        ei = int(r["entry_idx"])
        if xi <= ei:
            continue
        tk = r["ticker"]
        rec = reconcile_position(close_full[tk], div_full[tk], adj_full[tk], float(r["q_panel"]), cal[ei], cal[xi],
                                 tolerance_bps=tol_bps, convention=convention, spinoff_dates=spinoff_dates.get(tk))
        rows.append({"pid": r["pid"], "ticker": tk, "entry_date": cal[ei], "exit_date": cal[xi],
                     "open_leg_run_incomplete": bool(r["open_leg_run_incomplete"]),
                     "reinvested_vs_tr_bps": rec.reinvested_vs_tr_bps, "cash_vs_tr_bps": rec.cash_vs_tr_bps,
                     "within_tolerance": rec.within_tolerance})
    return pd.DataFrame(rows)
