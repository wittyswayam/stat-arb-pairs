"""Integration-order pretests (Stage 0): ADF levels, ADF first differences, KPSS levels.

statsmodels is called directly (``adfuller``, ``kpss``); nothing is re-implemented. Interpretation of the approved rule:
  ADF levels      p >= adf_levels_pvalue_min  (cannot reject unit root)
  ADF differences p <  adf_diff_pvalue_max    (rejects unit root)
  KPSS levels     p <  kpss_levels_pvalue_max (rejects stationarity) -- REPORTED ONLY when kpss_gates_i1 is false
"""
from __future__ import annotations

from typing import Any

import numpy as np

from statarb.stats import _common as c


def _adfuller():  # indirection so tests can inject a stand-in for the parsing tests
    from statsmodels.tsa.stattools import adfuller
    return adfuller


def _kpss():
    from statsmodels.tsa.stattools import kpss
    return kpss


def _crit(d: dict[str, float] | None, out: dict[str, Any]) -> None:
    d = d or {}
    out["crit_1"], out["crit_2_5"] = d.get("1%", np.nan), d.get("2.5%", np.nan)
    out["crit_5"], out["crit_10"] = d.get("5%", np.nan), d.get("10%", np.nan)


def run_adf(x, regression: str = "c", autolag: str | None = "aic", min_obs: int = 20) -> dict[str, Any]:
    a, status, reason = c.check_series(x, min_obs)
    if a is None:
        return c.blank_test(status, reason)
    out = c.blank_test(c.OK)
    try:
        res, warn = c.call_recording_warnings(lambda: _adfuller()(a, regression=regression, autolag=autolag))
        stat, p, lags, nobs, crit = res[0], res[1], res[2], res[3], res[4]
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed silently
        return c.blank_test("error", f"{type(exc).__name__}: {exc}")
    out.update(statistic=float(stat), pvalue=float(p), lags=float(lags), nobs=float(nobs), warnings=warn)
    _crit(crit, out)
    if not (np.isfinite(out["statistic"]) and np.isfinite(out["pvalue"])):
        out.update(status="invalid_result", reason="non-finite statistic or p-value")
    return out


def run_kpss(x, regression: str = "c", nlags: str | int = "auto", min_obs: int = 20) -> dict[str, Any]:
    a, status, reason = c.check_series(x, min_obs)
    if a is None:
        return c.blank_test(status, reason)
    out = c.blank_test(c.OK)
    try:
        res, warn = c.call_recording_warnings(lambda: _kpss()(a, regression=regression, nlags=nlags))
        stat, p, lags, crit = res[0], res[1], res[2], res[3]
    except Exception as exc:  # noqa: BLE001
        return c.blank_test("error", f"{type(exc).__name__}: {exc}")
    out.update(statistic=float(stat), pvalue=float(p), lags=float(lags), nobs=float(len(a)), warnings=warn)
    _crit(crit, out)
    if not (np.isfinite(out["statistic"]) and np.isfinite(out["pvalue"])):
        out.update(status="invalid_result", reason="non-finite statistic or p-value")
    return out


def integration_pretests(log_price, i1_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the three Stage-0 tests on one leg's log-price series and apply the approved I(1) interpretation."""
    lp = np.asarray(log_price, dtype=float)
    adf_l = run_adf(lp, "c", "aic")
    adf_d = run_adf(np.diff(lp), "c", "aic")
    kp = run_kpss(lp, "c", "auto")
    if adf_l["status"] == c.OK and adf_d["status"] == c.OK:
        levels_ok = adf_l["pvalue"] >= i1_cfg["adf_levels_pvalue_min"]
        diff_ok = adf_d["pvalue"] < i1_cfg["adf_diff_pvalue_max"]
        i1_status = "pass" if (levels_ok and diff_ok) else "fail"
    else:
        levels_ok = diff_ok = None
        i1_status = "unavailable"          # a test could not run: NOT a pass (conservative, p=1.0 in the FDR step)
    kpss_rejects = (kp["pvalue"] < i1_cfg["kpss_levels_pvalue_max"]) if kp["status"] == c.OK else None
    if i1_cfg.get("kpss_gates_i1", False) and i1_status == "pass" and kpss_rejects is not True:
        i1_status = "fail"
    return {"adf_levels": adf_l, "adf_diff": adf_d, "kpss_levels": kp, "adf_levels_ok": levels_ok,
            "adf_diff_ok": diff_ok, "kpss_rejects_stationarity": kpss_rejects, "i1_status": i1_status}
