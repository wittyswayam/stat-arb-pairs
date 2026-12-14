"""AR(1)/OU half-life (config selection.half_life_method = ar1_ou). Pure numpy; no statistical test is implemented.

ds_t = a + b * s_(t-1) + e  (intercept included), estimated by OLS on the n-1 first differences of an n-point spread.
Valid only if -1 < b < 0; hl = -ln(2)/ln(1+b) in TRADING SESSIONS (the spread is observed on daily bars; no calendar
conversion). No significance requirement.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from statarb.stats import _common as c


def half_life_ar1(spread, expected_obs: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"b": np.nan, "intercept": np.nan, "hl_sessions": np.nan, "n_obs": 0, "status": c.OK, "reason": ""}
    s, status, reason = c.check_series(spread, 3)
    if s is None:
        out.update(status=status, reason=reason)
        return out
    x, dy = s[:-1], np.diff(s)
    out["n_obs"] = len(dy)
    if expected_obs is not None and len(dy) != expected_obs:
        out.update(status="insufficient_observations", reason=f"{len(dy)} regression observations != {expected_obs}")
        return out
    xm, ym = x.mean(), dy.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 0.0 or not np.isfinite(sxx):
        out.update(status="constant", reason="lagged spread has no variation")
        return out
    b = float(((x - xm) * (dy - ym)).sum() / sxx)
    out["b"], out["intercept"] = b, float(ym - b * xm)
    if not (-1.0 < b < 0.0):
        out.update(status="invalid_b", reason=f"b={b:.6g} outside (-1, 0)")
        return out
    out["hl_sessions"] = float(-math.log(2.0) / math.log1p(b))
    return out


def within_bounds(hl: float, lo: float, hi: float) -> bool:
    """Inclusive bounds: lo <= hl <= hi. A non-finite half-life never passes."""
    return bool(np.isfinite(hl) and lo <= hl <= hi)
