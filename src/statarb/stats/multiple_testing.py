"""Bonferroni ordering adjustment and Benjamini-Hochberg FDR (pure Python, no statsmodels).

Missing-p-value policy (approved): an unavailable / failed / ineligible p-value is 1.0. It keeps its place in the
denominator ``m`` and can never be rejected. ``m`` is the FULL gross candidate count, never the number of valid tests.
"""
from __future__ import annotations

import numpy as np


def bonferroni_two(p_a: float, p_b: float) -> float:
    """p = min(1, 2*min(p_a, p_b)); NaN if either input is not finite."""
    if not (np.isfinite(p_a) and np.isfinite(p_b)):
        return float("nan")
    return float(min(1.0, 2.0 * min(p_a, p_b)))


def bh_qvalues(pvalues, m: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values) with denominator ``m``.

    NaN p-values are set to 1.0 (kept in the count). ``m`` defaults to len(p); if given it must be >= len(p)
    (the missing m - len(p) hypotheses are implicit p = 1.0, which rank last and cannot change other ranks).
    q_(i) = min_{j >= i} min(1, p_(j) * m / j).
    """
    p = np.asarray(pvalues, dtype=float).copy()
    n = len(p)
    m = n if m is None else int(m)
    if m < n:
        raise ValueError(f"denominator m={m} is smaller than the number of p-values {n}")
    if n == 0:
        return p
    p[~np.isfinite(p)] = 1.0
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(p, kind="mergesort")       # stable: ties keep input order -> deterministic
    ranked = p[order] * m / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(1.0, q_sorted)
    return q


def bh_reject(qvalues, level: float) -> np.ndarray:
    return np.asarray(qvalues, dtype=float) <= level
