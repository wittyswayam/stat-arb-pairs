"""Pure trading-rule helpers (roadmap T3; methodology B3, C5, D1, D8a, D9).

Sessions are integer positions on the SPY-calendar panel. All conventions live here so that the engine and the
tests share one definition:

* age(t) = idx(t) - idx(entry fill); the entry fill session is age 0 and is not counted.
* time-stop SIGNAL at age 59, exit FILL at age 60 (max_holding_days = 60 means "fill age <= 60").
* other exits signalled at ages 0..59 fill at ages 1..60 (next-close rule).
* reason precedence: forced_spinoff > period_flatten > stop > target > time_stop.
* spin-off: exit signal at ex-2, fill (flat) at ex-1, entry-fill blackout at ex-5..ex-1, ex-date entry fill allowed.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

PRECEDENCE = ("forced_spinoff", "period_flatten", "stop", "target", "time_stop")
EXIT_REASONS = frozenset(PRECEDENCE)


def age(i: int, entry_idx: int) -> int:
    return int(i) - int(entry_idx)


def time_stop_signal_age(max_holding_days: int) -> int:
    """Age at whose close the time-stop signal is raised (fill follows at age max_holding_days)."""
    return int(max_holding_days) - 1


def entry_direction(z: float, entry_z: float) -> int:
    """+1 = long spread (buy Y, sell beta*X) when z <= -entry_z; -1 = short spread when z >= +entry_z; 0 = none."""
    if z is None or not math.isfinite(z):
        return 0
    if z <= -entry_z:
        return 1
    if z >= entry_z:
        return -1
    return 0


def price_exit_conditions(z: float, exit_z: float, stop_z: float) -> set[str]:
    """{'stop'} and/or {'target'} that hold at this z; empty when z is undefined (no price-based exit signal)."""
    if z is None or not math.isfinite(z):
        return set()
    out = set()
    if abs(z) >= stop_z:
        out.add("stop")
    if abs(z) <= exit_z:
        out.add("target")
    return out


def resolve_reason(conditions: Iterable[str]) -> str | None:
    """Highest-precedence reason among the conditions that hold at one close (attribution only)."""
    c = set(conditions)
    for r in PRECEDENCE:
        if r in c:
            return r
    return None


def exit_signal_conditions(i: int, entry_idx: int, z: float, *, exit_z: float, stop_z: float, max_holding_days: int,
                           period_last_idx: int, forced_signal_idx: int | None, forced_ex_idx: int | None) -> set[str]:
    """All exit conditions true at the close of session i for a position that has no exit pending."""
    c = price_exit_conditions(z, exit_z, stop_z)
    if age(i, entry_idx) >= time_stop_signal_age(max_holding_days):
        c.add("time_stop")
    if i >= period_last_idx - 1:
        c.add("period_flatten")
    if forced_signal_idx is not None and forced_ex_idx is not None and forced_signal_idx <= i < forced_ex_idx:
        c.add("forced_spinoff")
    return c


def entry_fill_blackout(ex_idx: int, entry_blackout_days: int, flatten_lead_days: int = 1) -> range:
    """Session indices at whose close no ENTRY fill is allowed: ex-5 .. ex-1 (the ex-date itself is allowed)."""
    return range(max(0, ex_idx - max(entry_blackout_days, flatten_lead_days)), ex_idx)


def forced_exit_indices(ex_idx: int, flatten_lead_days: int = 1) -> tuple[int, int]:
    """(signal idx, fill idx) of the forced spin-off exit: signal ex-2, fill ex-1 (lead 1, next-close rule)."""
    fill = ex_idx - flatten_lead_days
    return fill - 1, fill


def entry_signal_allowed(i: int, window_end_idx: int, period_last_idx: int) -> tuple[bool, str | None]:
    """An entry signal at close i fills at i+1, which must lie inside the window and be <= period_last - 1."""
    f = i + 1
    if f > window_end_idx:
        return False, "fill_outside_window"
    if f > period_last_idx - 1:
        return False, "fill_after_last_entry_day"
    return True, None


def cooldown_blocks(i: int, last_stop_exit_idx: int | None, cooldown_days: int) -> bool:
    """Signals are blocked on the cooldown_days sessions after the stop's exit fill (x+1 .. x+cooldown_days)."""
    if last_stop_exit_idx is None:
        return False
    return 0 < i - last_stop_exit_idx <= cooldown_days


def round_down_shares(target_notional: float, traded_close: float) -> int:
    """Whole traded shares, rounded down (D14a)."""
    if not (np.isfinite(target_notional) and np.isfinite(traded_close)) or traded_close <= 0 or target_notional <= 0:
        return 0
    return int(math.floor(target_notional / traded_close + 1e-12))
