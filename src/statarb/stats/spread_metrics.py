"""Spread metrics for Phase 3B: zero crossings and split-half hedge-ratio drift (pure numpy)."""
from __future__ import annotations

from typing import Any

import numpy as np

from statarb.stats import cointegration as cg


def count_zero_crossings(spread) -> tuple[int, int]:
    """(crossings, n_zero_runs) of the sign of ``spread`` around zero.

    Exact zeros are their own sign; consecutive zeros form one zero run. A crossing is counted when the nonzero sign after
    a position (or zero run) differs from the previous nonzero sign. Leading and trailing zero runs have no nonzero sign on
    one side and count as no crossing; a zero touch followed by the same sign is not a crossing.
    """
    s = np.asarray(spread, dtype=float)
    sg = np.sign(s)
    crossings, runs, prev, in_zero = 0, 0, 0.0, False
    for v in sg:
        if v == 0.0:
            if not in_zero:
                runs += 1
            in_zero = True
            continue
        in_zero = False
        if prev != 0.0 and v != prev:
            crossings += 1
        prev = v
    return crossings, runs


def split_half_betas(log_y, log_x, half: int) -> dict[str, Any]:
    """Independent static OLS (with intercept) on the first ``half`` and the next ``half`` sessions."""
    ly, lx = np.asarray(log_y, float), np.asarray(log_x, float)
    h1 = cg.ols_hedge(ly[:half], lx[:half])
    h2 = cg.ols_hedge(ly[half:2 * half], lx[half:2 * half])
    return {"beta_half1": h1["beta"], "beta_half2": h2["beta"], "status_half1": h1["status"], "status_half2": h2["status"],
            "reason_half1": h1["reason"], "reason_half2": h2["reason"]}


def hedge_ratio_drift(beta1: float, beta2: float, near_zero: float) -> tuple[float, str, str]:
    """(drift, status, reason). drift = abs(beta2/beta1 - 1). beta1 <= 0 or abs(beta1) <= near_zero => invalid (NaN)."""
    if not np.isfinite(beta1):
        return float("nan"), "invalid_beta_half1", "beta_half1 unavailable"
    if beta1 <= 0.0:
        return float("nan"), "invalid_beta_half1", f"beta_half1={beta1:.6g} is non-positive"
    if abs(beta1) <= near_zero:
        return float("nan"), "invalid_beta_half1", f"abs(beta_half1)={abs(beta1):.3g} <= {near_zero:g}"
    if not np.isfinite(beta2):
        return float("nan"), "invalid_beta_half2", "beta_half2 unavailable"
    return float(abs(beta2 / beta1 - 1.0)), "ok", ""
