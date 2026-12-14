"""Corporate actions: split vs spin-off classification, traded-price reconstruction, dividend scaling.

Why this module exists
----------------------
Yahoo records spin-offs and special distributions in the ``Stock Splits`` column as fractional
"splits" (ABT 2.0842, T 1.324, ...). A spin-off is NOT a split:

* In a split the holder keeps the same economic claim in more or fewer shares.
* In a spin-off the holder keeps the parent shares AND receives shares of a separate security
  whose prices are not in the data. The parent's price drops by roughly the value distributed.

Yahoo back-adjusts history by ``k = P_cum / P_ex`` (the factor in the column), so the adjusted
series is the total return of the parent *as if the distributed value had been reinvested in the
parent at the ex-date*. The distributed value fraction is ``phi = 1 - 1/k``.

Consequences (see docs/phase2_corporate_actions.md):

* Before the event, Close is NOT the price that traded:
  ``traded_close = Close * F`` where ``F`` is the product of all later factors.
* A real position that crosses a spin-off ex-date holds a second security the data cannot value,
  so its P&L cannot be computed honestly. The accounting policy is to be flat across such dates.
* Reconstructed traded prices are exact up to float rounding only for genuine splits; with
  spin-off factors involved they are *estimates* whose error is bounded by the precision of the
  published factors (3-4 decimals).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GENUINE = "genuine_split"
SPINOFF = "spinoff_like"


class SpinoffCrossingError(ValueError):
    """A position would be held across a spin-off-like ex-date; its P&L cannot be computed."""


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def factor_decimals(k: float, max_decimals: int = 6) -> int:
    """Number of decimals Yahoo published for ``k`` (smallest d with round(k, d) == k)."""
    for d in range(max_decimals + 1):
        if abs(round(k, d) - k) <= 1e-9 * max(1.0, abs(k)):
            return d
    return max_decimals


def _override_matches(known: dict, date, ratio: float, tol: float) -> bool:
    """A ``known_splits`` override applies only if the date matches AND the stated ratio equals the entry.

    Repair r2 hardening: the original rule matched on date alone and ignored the ratio value, so a typo'd or stale
    override could silently relabel a spin-off as a split. No caller passes ``known_splits`` (default None), so
    default behaviour is unchanged. The ratio must be given and must match within ``tol`` (relative).
    """
    ts = pd.Timestamp(date)
    if ts not in known:
        return False
    stated = known[ts]
    try:
        stated = float(stated)
    except (TypeError, ValueError):
        return False
    if not stated > 0:
        return False
    return abs(stated - ratio) / ratio <= tol


def classify_events(stock_splits: pd.Series, integer_ratio_tolerance: float = 1e-4,
                    known_splits: dict | None = None) -> pd.DataFrame:
    """Rule-based classification of every non-trivial entry of the Stock Splits column.

    ``genuine_split``: the ratio, or its reciprocal, is an integer >= 2 within a relative
    ``integer_ratio_tolerance`` (2:1, 7:1, 10:1 and reverse splits such as 1:10).
    ``spinoff_like``: anything else (a spin-off or distribution recorded as a split).
    Non-integer genuine splits (3:2) would be classified spinoff_like; list them in
    ``known_splits`` ({(ticker-agnostic) date string: ratio}) to override. None exist in this data.

    Columns: date, ratio, kind, value_fraction (phi = 1 - 1/k for spinoff_like, else NaN),
    factor_decimals, factor_rel_error (half a unit of the last published decimal, relative).
    """
    known = {pd.Timestamp(k): v for k, v in (known_splits or {}).items()}
    s = stock_splits.dropna()
    s = s[(s > 0) & (s != 1.0)]
    rows = []
    for date, k in s.items():
        k = float(k)
        m = k if k > 1 else 1.0 / k
        is_int = round(m) >= 2 and abs(m - round(m)) / m <= integer_ratio_tolerance
        kind = GENUINE if (is_int or _override_matches(known, date, k, integer_ratio_tolerance)) else SPINOFF
        dec = factor_decimals(k)
        rows.append({
            "date": date, "ratio": k, "kind": kind,
            "value_fraction": (1.0 - 1.0 / k) if kind == SPINOFF else np.nan,
            "factor_decimals": dec,
            "factor_rel_error": (0.5 * 10.0 ** (-dec)) / k if kind == SPINOFF else 0.0,
        })
    return pd.DataFrame(rows, columns=["date", "ratio", "kind", "value_fraction",
                                       "factor_decimals", "factor_rel_error"])


# ---------------------------------------------------------------------------
# Traded-price reconstruction
# ---------------------------------------------------------------------------
def cumulative_factor(index: pd.DatetimeIndex, stock_splits: pd.Series) -> pd.Series:
    """F(date) = product of all Stock Splits values strictly AFTER ``date`` (1 after the last)."""
    s = stock_splits.reindex(index).fillna(0.0)
    s = s.where(s > 0, 1.0)
    return s[::-1].cumprod()[::-1].shift(-1).fillna(1.0)


def reconstruct_traded_close(close: pd.Series, stock_splits: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    """Estimate the price that actually traded: ``Close * F``.

    Returns columns ``traded_close``, ``factor``, ``reliability`` and ``rel_error_bound``:

    * ``as_reported``      no later events: Close is the traded price itself.
    * ``exact_split_only`` only genuine splits follow: the identity is exact up to float rounding
      (checked against known historical prices in the project's notes).
    * ``estimated_spinoff`` at least one later spin-off-like factor: the value is an ESTIMATE; the
      bound is the summed relative precision of those factors. It does not cover vendor error in
      the factor itself, which this data set cannot test.
    """
    f = cumulative_factor(close.index, stock_splits)
    out = pd.DataFrame({"traded_close": close * f, "factor": f}, index=close.index)
    rel = pd.Series(0.0, index=close.index)
    rel_after_spin = pd.Series(False, index=close.index)
    any_after = pd.Series(False, index=close.index)
    for _, ev in events.iterrows():
        before = close.index < ev["date"]
        any_after |= before
        if ev["kind"] == SPINOFF:
            rel_after_spin |= before
            rel = rel + np.where(before, ev["factor_rel_error"], 0.0)
    out["reliability"] = np.where(rel_after_spin, "estimated_spinoff",
                                  np.where(any_after, "exact_split_only", "as_reported"))
    out["rel_error_bound"] = rel
    return out


# ---------------------------------------------------------------------------
# Ledger guard
# ---------------------------------------------------------------------------
def crosses_spinoff(entry: pd.Timestamp, exit_: pd.Timestamp, ex_dates) -> bool:
    """True if a position opened at close ``entry`` and closed at close ``exit_`` is held over a
    spin-off ex-date, i.e. ``entry < ex_date <= exit_`` (the dividend-entitlement window)."""
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    return any(entry < pd.Timestamp(d) <= exit_ for d in ex_dates)


def assert_no_spinoff_crossing(entry, exit_, ex_dates) -> None:
    if crosses_spinoff(entry, exit_, ex_dates):
        hit = [str(pd.Timestamp(d).date()) for d in ex_dates if pd.Timestamp(entry) < pd.Timestamp(d) <= pd.Timestamp(exit_)]
        raise SpinoffCrossingError(
            f"position {pd.Timestamp(entry).date()} -> {pd.Timestamp(exit_).date()} is held across spin-off-like "
            f"ex-date(s) {hit}: the spun-off security is not in the data, so P&L is not computable")


def spinoff_trading_masks(calendar: pd.DatetimeIndex, ex_dates, flatten_lead_days: int = 1,
                          entry_blackout_days: int = 5) -> pd.DataFrame:
    """Per-date policy flags for one ticker.

    ``must_be_flat``: the book must hold nothing at this CLOSE (the closes ``flatten_lead_days``
    sessions up to the one before the ex-date). With signal at t and fill at t+1 the exit signal
    is therefore due one session earlier; the backtester must implement that.
    ``no_entry``: no new fill at these closes (``entry_blackout_days`` sessions before the
    ex-date). The ex-date close itself is allowed: a position opened there has no exposure to the event.
    """
    must = pd.Series(False, index=calendar)
    block = pd.Series(False, index=calendar)
    for d in ex_dates:
        pos = calendar.searchsorted(pd.Timestamp(d))
        if pos >= len(calendar):
            continue
        must.iloc[max(0, pos - flatten_lead_days):pos] = True
        block.iloc[max(0, pos - max(entry_blackout_days, flatten_lead_days)):pos] = True
    return pd.DataFrame({"must_be_flat": must, "no_entry": block})


# ---------------------------------------------------------------------------
# Dividend scaling consistency (is Dividends in the same units as Close?)
# ---------------------------------------------------------------------------
_GRIDS = ((0.01, 0.0008), (0.005, 0.0006), (0.0025, 0.0004))


def _hit(x: np.ndarray, grid: float, tol: float) -> float:
    return float((np.abs(x / grid - np.round(x / grid)) * grid < tol).mean())


def same_day_dividend_dates(dividends: pd.Series, stock_splits: pd.Series) -> pd.DatetimeIndex:
    """Dates with BOTH a positive dividend and a Stock Splits entry (ratio > 0 and != 1).

    On such a date the unit of the dividend relative to the split is ambiguous (``cumulative_factor`` applies only
    splits strictly after t, but the segmenters group the event date with the pre-event segment).
    """
    idx = dividends.index
    s = stock_splits.reindex(idx).fillna(0.0)
    return idx[((dividends > 0) & (s > 0) & (s != 1.0)).to_numpy()]


def dividend_scale_check(dividends: pd.Series, stock_splits: pd.Series, min_dividends: int = 4,
                         exclude_same_day: bool = False) -> pd.DataFrame:
    """Test whether Dividends were back-adjusted by F like Close was.

    Companies pay round amounts (cents / half cents). Within a segment between two corporate
    actions, ``Dividends * F`` is round iff Dividends are in adjusted units (scaled); ``Dividends``
    itself is round iff they are in traded units (UNSCALED while Close is scaled: inconsistent).
    Depends only on the raw Dividends and Stock Splits columns, not on Adj Close, so it is not
    circular. Verdicts: ``scaled_consistent`` (round after x F, not before), ``unscaled_inconsistent``
    (round before, not after), ``indeterminate`` (both or neither; e.g. ETF payouts, half-cent
    payers, small factors) and ``not_tested`` (fewer than ``min_dividends`` or F == 1).
    """
    idx = dividends.index
    s = stock_splits.reindex(idx).fillna(0.0)
    s = s.where(s > 0, 1.0)
    f = s[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    seg = (s != 1.0)[::-1].cumsum()[::-1]
    pay = dividends > 0
    if exclude_same_day:            # repair r2: ambiguous split-date dividends are not evidence (default: off = r1)
        pay = pay & ~idx.isin(same_day_dividend_dates(dividends, stock_splits))
    rows = []
    for g, ix in dividends[pay].groupby(seg[pay]).groups.items():
        fg = float(f.loc[ix].iloc[0])
        dv = dividends.loc[ix].to_numpy(float)
        row = {"segment_start": ix[0], "segment_end": ix[-1], "factor": fg, "n_dividends": len(dv),
               "grid": np.nan, "hit_scaled": np.nan, "hit_unscaled": np.nan}
        if abs(fg - 1.0) < 1e-7 or len(dv) < min_dividends:
            row["verdict"] = "not_tested"
        else:
            best = max(((gr, _hit(dv * fg, gr, tl), _hit(dv, gr, tl)) for gr, tl in _GRIDS),
                       key=lambda x: abs(x[1] - x[2]))
            row.update(grid=best[0], hit_scaled=best[1], hit_unscaled=best[2])
            hs, hu = best[1], best[2]
            row["verdict"] = ("scaled_consistent" if hs >= 0.9 and hu <= 0.6
                              else "unscaled_inconsistent" if hu >= 0.9 and hs <= 0.6 else "indeterminate")
        rows.append(row)
    return pd.DataFrame(rows, columns=["segment_start", "segment_end", "factor", "n_dividends", "grid",
                                       "hit_scaled", "hit_unscaled", "verdict"])


def dividend_scale_summary(check: pd.DataFrame) -> str:
    """One verdict per ticker: unscaled_inconsistent wins, then scaled_consistent, else indeterminate/not_tested."""
    if check.empty:
        return "not_tested"
    v = set(check["verdict"])
    for k in ("unscaled_inconsistent", "scaled_consistent", "indeterminate"):
        if k in v:
            return k
    return "not_tested"


def rebuilt_tr_log_returns(close: pd.Series, dividends: pd.Series, stock_splits: pd.Series,
                           scale_dividends: bool) -> pd.Series:
    """Total-return log returns from Close and dividends using the prev_close convention.

    With ``scale_dividends`` the dividends are divided by F first (traded -> adjusted units),
    which is the correct treatment when the raw Dividends are in traded units. This is a
    PROPOSED alternative for inconsistent tickers; it is never substituted silently.
    """
    f = cumulative_factor(close.index, stock_splits)
    d = dividends.reindex(close.index).fillna(0.0) / (f if scale_dividends else 1.0)
    factor = (1.0 - d / close.shift(1)).fillna(1.0)
    return np.log(close / close.shift(1)).fillna(0.0) - np.log(factor)


@dataclass(frozen=True)
class AdjOverstatement:
    annual_bp: float
    max_window_bp: float
    mean_window_bp: float
    window: int


def adj_close_overstatement(close: pd.Series, dividends: pd.Series, stock_splits: pd.Series,
                            window: int = 60, trading_days: int = 252) -> AdjOverstatement:
    """How much Adj Close (dividends taken as given) exceeds the units-consistent total return."""
    given = rebuilt_tr_log_returns(close, dividends, stock_splits, scale_dividends=False)
    fixed = rebuilt_tr_log_returns(close, dividends, stock_splits, scale_dividends=True)
    diff = (given - fixed)
    roll = diff.rolling(window).sum().dropna() * 1e4
    return AdjOverstatement(annual_bp=float(diff.sum() / (len(diff) / trading_days) * 1e4),
                            max_window_bp=float(roll.max()) if len(roll) else 0.0,
                            mean_window_bp=float(roll.mean()) if len(roll) else 0.0, window=window)


# ---------------------------------------------------------------------------
# Rebuilt total-return series (approved for unit-inconsistent tickers; Yahoo data are never modified)
# ---------------------------------------------------------------------------
def rebuilt_adj_close(close: pd.Series, dividends: pd.Series, stock_splits: pd.Series,
                      scale_dividends: bool) -> pd.Series:
    """Adj Close rebuilt with Yahoo's own formula: ``adj_t = close_t * prod_{j>t} (1 - d_j / close_{j-1})``.

    With ``scale_dividends=False`` and Yahoo's columns this reproduces Yahoo's Adj Close (the method check).
    With ``scale_dividends=True`` the dividends are first divided by F (traded -> back-adjusted units),
    which is correct when the raw Dividends are in traded units while Close is back-adjusted.
    """
    f = cumulative_factor(close.index, stock_splits)
    d = dividends.reindex(close.index).fillna(0.0) / (f if scale_dividends else 1.0)
    step = (1.0 - d / close.shift(1)).fillna(1.0)
    later = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return close * later


def dividend_units_status(n_split_events: int, verdict: str, rebuild_justified: bool) -> str:
    """Explicit per-ticker label; ``unverified`` is never promoted to verified."""
    if n_split_events == 0:
        return "no_adjustment_applied"
    if verdict == "scaled_consistent":
        return "verified_scaled"
    if verdict == "unscaled_inconsistent":
        return "unscaled_rebuilt" if rebuild_justified else "unscaled_unreconstructable"
    if verdict == "indeterminate":
        return "unverified"
    return "untested_few_dividends"


def rebuild_justified(scale_check: pd.DataFrame) -> bool:
    """The rebuild is justified only if EVERY testable segment is unscaled-inconsistent (no mixed evidence)."""
    t = scale_check[scale_check["verdict"] != "not_tested"]
    return bool(len(t) > 0 and (t["verdict"] == "unscaled_inconsistent").all())


def forced_exit_schedule(calendar: pd.DatetimeIndex, ex_dates, flatten_lead_days: int = 1) -> pd.DataFrame:
    """Dates a position must be closed because of a spin-off-like ex-date (ex-dates assumed known in advance).

    Fill is at the close ``flatten_lead_days`` sessions before the ex-date; with signal at t and fill at t+1
    the exit signal is one session earlier. The backtester must log these exits as ``forced_spinoff`` so they
    are reported separately from signal exits.
    """
    rows = []
    for d in ex_dates:
        pos = calendar.searchsorted(pd.Timestamp(d))
        if pos - flatten_lead_days - 1 < 0 or pos >= len(calendar):
            continue
        rows.append({"ex_date": calendar[pos], "flat_at_close": calendar[pos - flatten_lead_days],
                     "exit_signal_date": calendar[pos - flatten_lead_days - 1], "reason": "forced_spinoff"})
    return pd.DataFrame(rows, columns=["ex_date", "flat_at_close", "exit_signal_date", "reason"])
