"""Engle-Granger primary test (both orderings, Bonferroni-2), OLS hedge ratio and descriptive spread diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np

from statarb.stats import _common as c
from statarb.stats import integration as integ
from statarb.stats.multiple_testing import bonferroni_two


def _coint():
    from statsmodels.tsa.stattools import coint
    return coint


def _one_ordering(dep: np.ndarray, indep: np.ndarray, trend: str, autolag: str | None) -> dict[str, Any]:
    out = {"stat": np.nan, "pvalue": np.nan, "crit_1": np.nan, "crit_5": np.nan, "crit_10": np.nan,
           "status": c.OK, "reason": "", "warnings": ""}
    try:
        res, warn = c.call_recording_warnings(lambda: _coint()(dep, indep, trend=trend, autolag=autolag))
    except Exception as exc:  # noqa: BLE001
        out.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        return out
    out["stat"], out["pvalue"], out["warnings"] = float(res[0]), float(res[1]), warn
    crit = np.asarray(res[2], dtype=float).ravel()
    if crit.size == 3:
        out["crit_1"], out["crit_5"], out["crit_10"] = (float(v) for v in crit)
    if not (np.isfinite(out["stat"]) and np.isfinite(out["pvalue"])):
        out.update(status="invalid_result", reason="non-finite statistic or p-value")
    return out


def engle_granger(y, x, trend: str = "c", autolag: str | None = "aic", min_obs: int = 50) -> dict[str, Any]:
    """Run statsmodels ``coint`` with y dependent, then x dependent. The pair p-value is
    min(1, 2*min(p_y_on_x, p_x_on_y)); if EITHER ordering is unavailable the pair p-value is NaN (treated as 1.0 in BH)."""
    ay, sy, ry = c.check_series(y, min_obs)
    ax, sx, rx = c.check_series(x, min_obs)
    base = {k: np.nan for k in ("stat_y_on_x", "p_y_on_x", "stat_x_on_y", "p_x_on_y", "p_adj_bonferroni2")}
    if ay is None or ax is None or len(ay) != len(ax):
        reason = "; ".join(r for r in (f"y: {ry}" if ay is None else "", f"x: {rx}" if ax is None else "",
                                       "length mismatch" if (ay is not None and ax is not None and len(ay) != len(ax)) else "") if r)
        st = sy if ay is None else (sx if ax is None else "invalid_data")
        return {**base, "status_y_on_x": st, "status_x_on_y": st, "reason": reason, "status": st, "warnings": ""}
    a = _one_ordering(ay, ax, trend, autolag)
    b = _one_ordering(ax, ay, trend, autolag)
    p_adj = bonferroni_two(a["pvalue"], b["pvalue"]) if (a["status"] == c.OK and b["status"] == c.OK) else np.nan
    status = c.OK if np.isfinite(p_adj) else ("error" if "error" in (a["status"], b["status"]) else "invalid_result")
    return {"stat_y_on_x": a["stat"], "p_y_on_x": a["pvalue"], "stat_x_on_y": b["stat"], "p_x_on_y": b["pvalue"],
            "crit_5_y_on_x": a["crit_5"], "crit_5_x_on_y": b["crit_5"],
            "p_adj_bonferroni2": p_adj, "status_y_on_x": a["status"], "status_x_on_y": b["status"], "status": status,
            "reason": "; ".join(r for r in (a["reason"], b["reason"]) if r),
            "warnings": "; ".join(w for w in (a["warnings"], b["warnings"]) if w)}


def ols_hedge(y, x) -> dict[str, Any]:
    """Static OLS  y = alpha + beta*x + e  on the formation window; spread = y - alpha - beta*x (same parameters)."""
    ay, sy, ry = c.check_series(y, 3)
    ax, sx, rx = c.check_series(x, 3)
    if ay is None or ax is None or len(ay) != len(ax):
        return {"status": sy if ay is None else (sx if ax is None else "invalid_data"),
                "reason": ry or rx or "length mismatch", "alpha": np.nan, "beta": np.nan, "spread": None,
                "resid_std": np.nan, "r_squared": np.nan}
    xm, ym = ax.mean(), ay.mean()
    beta = float(((ax - xm) * (ay - ym)).sum() / ((ax - xm) ** 2).sum())
    alpha = float(ym - beta * xm)
    spread = ay - alpha - beta * ax
    ss_tot = float(((ay - ym) ** 2).sum())
    return {"status": c.OK, "reason": "", "alpha": alpha, "beta": beta, "spread": spread,
            "resid_std": float(spread.std(ddof=2)) if len(spread) > 2 else np.nan,
            "r_squared": 1.0 - float((spread ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan}


def spread_diagnostics(spread, diag_cfg: dict[str, Any]) -> dict[str, Any]:
    """Descriptive ADF/KPSS on the estimated spread. Ordinary ADF/KPSS p-values are NOT valid Engle-Granger
    inference on estimated residuals; they never gate selection."""
    if spread is None:
        return {"adf": c.blank_test("invalid_data", "no spread"), "kpss": c.blank_test("invalid_data", "no spread")}
    return {"adf": integ.run_adf(spread, diag_cfg["adf"]["regression"], diag_cfg["adf"]["autolag"]),
            "kpss": integ.run_kpss(spread, diag_cfg["kpss"]["regression"], diag_cfg["kpss"]["nlags"])}
