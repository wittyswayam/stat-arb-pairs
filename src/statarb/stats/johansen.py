"""Johansen confirmatory test (statsmodels ``coint_johansen``). Reported only; never a selection gate.

Conventions (explicit):
  endog columns = [log Y, log X], Y = first ticker of the canonical (alphabetical) pair id.
  det_order=0, k_ar_diff=1, confidence 95% -> critical-value column index 1 of ``cvt`` / ``cvm`` (columns are 90/95/99%).
  rank-zero rejected  <=>  trace[0] > cvt[0, 1].   Rank estimate = number of consecutive trace rejections from r=0.
  Eigenvector: first column of ``evec`` (largest eigenvalue). Normalised so the coefficient on log Y is +1:
      v = (1, -beta_J)   =>   spread_J = log Y - beta_J * log X,   beta_J = -evec[1,0] / evec[0,0].
  This is the same sign/scale as the OLS spread log Y - alpha - beta_OLS * log X, so beta_J and beta_OLS are directly
  comparable. Relative difference = |beta_J - beta_OLS| / |beta_OLS|; 'consistent' if <= beta_consistency_tolerance.
  No p-value is produced (the test does not return one).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from statarb.stats import _common as c


def _coint_johansen():
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    return coint_johansen


IMAG_TOL = 1e-8


class ComplexResultError(ValueError):
    """Eigen-structure has a non-negligible imaginary part: the real-valued interpretation is not valid."""


def real_part_checked(a, name: str, tol: float = IMAG_TOL) -> tuple[np.ndarray, float]:
    """Return (real array, max |imaginary part|). A complex input is accepted ONLY if its imaginary part is numerical
    noise (<= tol * max(1, max|real|)); otherwise ComplexResultError. Nothing is cast implicitly, so no ComplexWarning
    can hide a discarded component.

    Why this is mathematically justified: the Johansen eigenproblem is that of S11^-1 S10 S00^-1 S01, which is similar to a
    symmetric positive semi-definite matrix, so its eigenvalues are real in [0, 1] and the eigenvectors can be chosen real.
    A general-purpose (non-symmetric) eigen-solver can still return complex dtype with ~1e-16 imaginary noise. A genuinely
    complex pair would mean a numerical failure (near-singular data), which is reported, not truncated.
    """
    arr = np.asarray(a)
    if not np.iscomplexobj(arr):
        return arr.astype(float), 0.0
    mx = float(np.max(np.abs(arr.imag))) if arr.size else 0.0
    scale = max(1.0, float(np.max(np.abs(arr.real)))) if arr.size else 1.0
    if not np.isfinite(mx) or mx > tol * scale:
        raise ComplexResultError(f"{name} has imaginary part {mx:.3g} (> {tol * scale:.3g})")
    return arr.real.astype(float), mx


def parse_johansen(lr1, cvt, lr2, cvm, evec, eig, ols_beta: float, tol: float, conf_col: int = 1) -> dict[str, Any]:
    """Turn statsmodels' arrays into one flat record (pure, testable without statsmodels).
    Raises ComplexResultError if any array carries a non-negligible imaginary part."""
    imag = 0.0
    parts = {}
    for name, a in (("lr1", lr1), ("lr2", lr2), ("cvt", cvt), ("cvm", cvm), ("evec", evec), ("eig", eig)):
        parts[name], mi = real_part_checked(a, name)
        imag = max(imag, mi)
    lr1, lr2, cvt, cvm, evec, eig = (parts[k] for k in ("lr1", "lr2", "cvt", "cvm", "evec", "eig"))
    trace_reject = [bool(lr1[i] > cvt[i, conf_col]) for i in range(len(lr1))]
    rank = 0
    for r in trace_reject:
        if r:
            rank += 1
        else:
            break
    out: dict[str, Any] = {
        "trace_r0": float(lr1[0]), "trace_r0_cv95": float(cvt[0, conf_col]),
        "trace_r1": float(lr1[1]), "trace_r1_cv95": float(cvt[1, conf_col]),
        "maxeig_r0": float(lr2[0]), "maxeig_r0_cv95": float(cvm[0, conf_col]),
        "maxeig_r1": float(lr2[1]), "maxeig_r1_cv95": float(cvm[1, conf_col]),
        "eigenvalue_1": float(eig[0]), "eigenvalue_2": float(eig[1]),
        "rank0_rejected_95": trace_reject[0], "rank_le1_rejected_95": trace_reject[1],
        "maxeig_rank0_rejected_95": bool(lr2[0] > cvm[0, conf_col]),
        "rank_estimate_trace_95": rank, "max_abs_imag_discarded": imag}
    v0, v1 = float(evec[0, 0]), float(evec[1, 0])
    if abs(v0) < 1e-12 or not np.isfinite(v0 + v1):
        out.update(beta_johansen=np.nan, beta_rel_diff=np.nan, beta_consistent=None,
                   beta_status="undefined_eigenvector")
    else:
        bj = -v1 / v0
        out["beta_johansen"] = float(bj)
        if not np.isfinite(ols_beta) or abs(ols_beta) < 1e-12:
            out.update(beta_rel_diff=np.nan, beta_consistent=None, beta_status="undefined_ols_beta")
        else:
            rd = abs(bj - ols_beta) / abs(ols_beta)
            out.update(beta_rel_diff=float(rd), beta_consistent=bool(rd <= tol), beta_status="ok")
    return out


def run_johansen(log_y, log_x, ols_beta: float, jcfg: dict[str, Any], min_obs: int = 50) -> dict[str, Any]:
    ay, sy, ry = c.check_series(log_y, min_obs)
    ax, sx, rx = c.check_series(log_x, min_obs)
    if ay is None or ax is None or len(ay) != len(ax):
        st = sy if ay is None else (sx if ax is None else "invalid_data")
        return {"status": st, "reason": ry or rx or "length mismatch", "warnings": ""}
    if jcfg["confidence"] != 0.95:
        raise ValueError("only the approved 95% confidence level (cv column 1) is implemented")
    try:
        res, warn = c.call_recording_warnings(
            lambda: _coint_johansen()(np.column_stack([ay, ax]), det_order=jcfg["det_order"], k_ar_diff=jcfg["k_ar_diff"]))
        rec = parse_johansen(res.lr1, res.cvt, res.lr2, res.cvm, res.evec, res.eig, ols_beta,
                             jcfg["beta_consistency_tolerance"])
    except ComplexResultError as exc:
        return {"status": "complex_result", "reason": str(exc), "warnings": ""}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "warnings": ""}
    if not np.isfinite(rec["trace_r0"]):
        return {"status": "invalid_result", "reason": "non-finite trace statistic", "warnings": warn}
    return {"status": c.OK, "reason": "", "warnings": warn, **rec}
