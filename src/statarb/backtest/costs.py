"""Transaction costs and borrow accrual (roadmap T5; methodology D2, D3; D13).

* Costs are booked per leg per fill as separate commission and slippage lines: (bps / 1e4) x |fill notional|.
* Borrow: ACT/365 on the previous close's short market value, charged on every short leg from the session AFTER the
  entry fill through the leg's OWN actual exit fill (calendar days between consecutive sessions, so Friday->Monday is 3).
  charge_t = |short MV at close t-1| x rate x calendar_days(t-1 -> t) / 365. No charge at the entry fill or after the exit.
"""
from __future__ import annotations

import pandas as pd


def fill_costs(notional: float, commission_bps: float, slippage_bps: float) -> tuple[float, float]:
    n = abs(float(notional))
    return n * commission_bps / 1e4, n * slippage_bps / 1e4


def calendar_days(prev: pd.Timestamp, cur: pd.Timestamp) -> int:
    return int((pd.Timestamp(cur) - pd.Timestamp(prev)).days)


def borrow_charge(short_mv_prev_close: float, annual_bps: float, days: int) -> float:
    """ACT/365 borrow for one short leg over one session interval; the input is the (positive or negative) market value."""
    return abs(float(short_mv_prev_close)) * (annual_bps / 1e4) * days / 365.0
