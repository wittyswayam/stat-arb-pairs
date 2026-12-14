"""Synthetic markets for tests. NEVER used to produce reported results.

``make_market`` first builds the TRUE unadjusted economics of a stock (real price
path, real per-share dividends, real splits). It then derives Yahoo-style columns:

    close          = real price / (product of split ratios AFTER the date)
    dividends      = real dividend / (product of split ratios AFTER the date)
    stock_splits   = ratio on the split date
    adj_close      = close x (product of dividend back-adjustment factors AFTER the date)

so tests can compare the pipeline's answers with an independent real-world oracle
(``real_world_pnl``) that tracks real shares through splits and dividends.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Market:
    frame: pd.DataFrame          # Yahoo-style, normalised lower-case columns
    real_price: pd.Series        # true unadjusted price
    real_dividend: pd.Series     # true per-share dividend in that day's share units
    split_after: pd.Series       # product of split ratios strictly AFTER each date
    splits: pd.Series            # split ratio on its date (0 elsewhere)
    convention: str

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.frame.index


def make_market(
    n: int = 260,
    seed: int = 1,
    start: str = "2021-01-04",
    p0: float = 100.0,
    daily_vol: float = 0.01,
    dividends: dict[int, float] | None = None,
    splits: dict[int, float] | None = None,
    convention: str = "prev_close",
    volume: float = 1_000_000.0,
    ex_day_move: float = 0.0,
) -> Market:
    """dividends / splits map a day NUMBER (position in the index) to the real amount / ratio.

    Returns on event days are set to zero so event effects are exact and tests deterministic,
    except that ``ex_day_move`` sets the market move on dividend days (not split days). A
    non-zero value is REQUIRED to tell the two adjustment conventions apart: with a zero move
    on the ex-date they give identical residuals.
    """
    dividends = dividends or {}
    splits = splits or {}
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0002, daily_vol, n)
    m[0] = 0.0
    for i in list(dividends) + list(splits):
        m[i] = 0.0
    for i in dividends:
        if i not in splits:
            m[i] = ex_day_move

    real = np.empty(n)
    real[0] = p0
    d_real = np.zeros(n)
    k_arr = np.zeros(n)
    for t in range(1, n):
        p = real[t - 1]
        if t in splits:
            p = p / splits[t]
            k_arr[t] = splits[t]
        p = p * (1.0 + m[t])
        if t in dividends:
            d_real[t] = dividends[t]
            p = p - dividends[t]
        real[t] = p
    assert (real > 0).all(), "synthetic price went non-positive; use smaller dividends"

    # product of split ratios strictly after each date
    ratio = np.where(k_arr > 0, k_arr, 1.0)
    split_after = np.ones(n)
    for t in range(n - 2, -1, -1):
        split_after[t] = split_after[t + 1] * ratio[t + 1]

    close = real / split_after
    div_adj = d_real / split_after

    # back-adjust for dividends on the split-adjusted close
    f = np.ones(n)
    for t in range(1, n):
        if div_adj[t] > 0:
            if convention == "prev_close":
                f[t] = 1.0 - div_adj[t] / close[t - 1]
            else:  # ex_close
                f[t] = close[t] / (close[t] + div_adj[t])
    adj_factor_after = np.ones(n)
    for t in range(n - 2, -1, -1):
        adj_factor_after[t] = adj_factor_after[t + 1] * f[t + 1]
    adj = close * adj_factor_after

    frame = pd.DataFrame({
        "open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
        "adj_close": adj, "volume": volume, "dividends": div_adj, "stock_splits": k_arr,
    }, index=idx)
    frame.index.name = "Date"
    return Market(
        frame=frame,
        real_price=pd.Series(real, index=idx),
        real_dividend=pd.Series(d_real, index=idx),
        split_after=pd.Series(split_after, index=idx),
        splits=pd.Series(k_arr, index=idx),
        convention=convention,
    )


def real_world_pnl(m: Market, real_shares_at_entry: float, entry: pd.Timestamp, exit_: pd.Timestamp) -> float:
    """Independent oracle: track REAL shares through splits and collect real cash dividends.

    A split on date s multiplies the share count at the open of s. A dividend on date d is
    per share of that date's units, paid to whoever holds the position at the close of d-1.
    """
    shares = real_shares_at_entry
    cash = 0.0
    for d in m.index[(m.index > entry) & (m.index <= exit_)]:
        if m.splits.loc[d] > 0:
            shares *= m.splits.loc[d]
        cash += shares * m.real_dividend.loc[d]
    return shares * m.real_price.loc[exit_] - real_shares_at_entry * m.real_price.loc[entry] + cash


def to_raw_yahoo_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename normalised columns to the raw Yahoo names used on disk."""
    return frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close",
        "volume": "Volume", "dividends": "Dividends", "stock_splits": "Stock Splits"})
