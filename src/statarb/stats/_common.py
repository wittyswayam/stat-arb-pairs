"""Shared helpers for the Phase 3A statistical wrappers.

Statuses (never a fabricated number):
  ok                        test ran and returned finite values
  constant                  series has no variation
  invalid_data              NaN / inf / non-positive input
  insufficient_observations fewer than the minimum sample
  error                     statsmodels raised
  invalid_result            statsmodels returned a non-finite statistic or p-value
  complex_result            Johansen eigenvalues/eigenvectors have a non-negligible imaginary part (never discarded silently)
Warnings raised inside a test are RECORDED in the result (``warnings`` column); they are not suppressed globally.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np

OK = "ok"
UNAVAILABLE_STATUSES = ("constant", "invalid_data", "insufficient_observations")
FAILED_STATUSES = ("error", "invalid_result", "complex_result")


def status_class(status: str) -> str:
    """'success' / 'unavailable' (input cannot support the test) / 'failed' (library error)."""
    if status == OK:
        return "success"
    if status in UNAVAILABLE_STATUSES:
        return "unavailable"
    return "failed"


def check_series(x: Any, min_obs: int) -> tuple[np.ndarray | None, str, str]:
    """Validate a 1-d series; returns (array or None, status, reason)."""
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        return None, "invalid_data", f"not numeric: {exc}"
    if a.ndim != 1:
        return None, "invalid_data", f"expected 1-d series, got {a.ndim}-d"
    bad = int((~np.isfinite(a)).sum())
    if bad:
        return None, "invalid_data", f"{bad} non-finite observation(s)"
    if len(a) < min_obs:
        return None, "insufficient_observations", f"{len(a)} observations < minimum {min_obs}"
    if float(np.ptp(a)) <= 1e-12 * max(1.0, float(np.max(np.abs(a)))):
        return None, "constant", "series is constant"
    return a, OK, ""


def call_recording_warnings(fn: Callable[[], Any]) -> tuple[Any, str]:
    """Run fn() and return (result, '; '-joined warning messages). Warnings are recorded, not hidden."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    return out, "; ".join(msgs)


def blank_test(status: str = "invalid_data", reason: str = "") -> dict[str, Any]:
    return {"statistic": np.nan, "pvalue": np.nan, "lags": np.nan, "nobs": np.nan, "crit_1": np.nan,
            "crit_2_5": np.nan, "crit_5": np.nan, "crit_10": np.nan, "status": status, "reason": reason, "warnings": ""}
