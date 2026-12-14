"""Spread and rolling z-score (roadmap T2; methodology B1-B2, D07).

s_u = ln Y_u - alpha - beta ln X_u for EVERY session u (formation and trading) with formation (alpha, beta).
z_t = (s_t - mean(s_{t-59..t})) / sd(s_{t-59..t}), ddof = 1, window of 60 INCLUDING s_t, no forward fill:
any missing/non-finite value in the 60 makes z_t undefined. Because s is defined on formation sessions too,
the first valid z of a window is at tau_0 (59 formation values + the first trading value); tau_0 + 59 is the first
z whose 60 values are all trading-window values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def spread_series(signal_y: pd.Series, signal_x: pd.Series, alpha: float, beta: float) -> pd.Series:
    """Log spread with fixed (alpha, beta). Non-positive or missing prices give NaN (never filled)."""
    y = signal_y.where(signal_y > 0)
    x = signal_x.where(signal_x > 0)
    return np.log(y) - alpha - beta * np.log(x)


def rolling_z(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score; value at t uses spread[t-window+1 .. t] only (causal)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    s = spread.where(np.isfinite(spread))
    r = s.rolling(window, min_periods=window)
    sd = r.std(ddof=1)
    z = (s - r.mean()) / sd
    return z.where(sd > 0)


def window_values(spread: pd.Series, t, window: int = 60) -> pd.Series:
    """The exact 60 values used at date t (for audits and tests)."""
    i = spread.index.get_loc(pd.Timestamp(t))
    if i < window - 1:
        raise ValueError("not enough history")
    return spread.iloc[i - window + 1:i + 1]
