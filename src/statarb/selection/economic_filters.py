"""Economic filters S1-S8 (spec section 2). Every criterion is evaluated for every candidate: no short-circuiting."""
from __future__ import annotations

from typing import Any

import numpy as np

from statarb.selection import phase3b_constants as K
from statarb.selection.phase3b_io import CoefficientMismatchError
from statarb.stats import cointegration as cg
from statarb.stats import halflife as hl
from statarb.stats import spread_metrics as sm

COLUMNS = ["universe", "window_id", "period", "group", "pair_id", "ticker_y", "ticker_x", "p_adj_bonferroni2", "q_selection",
           "i1_status_pair", "n_filled_y", "n_filled_x", "n_formation_obs", "n_half1_obs", "n_half2_obs", "obs_pass",
           "ols_alpha_3a", "ols_beta_3a", "alpha_refit", "beta_refit", "alpha_abs_diff", "beta_abs_diff", "coef_check_pass",
           "hl_b", "hl_intercept", "hl_sessions", "hl_status", "hl_pass", "zero_crossings", "n_zero_runs", "zc_pass",
           "beta_full", "beta_pos_pass", "beta_half1", "beta_half2", "drift", "drift_status", "drift_reason", "drift_pass",
           "eligible", "fail_reasons"]


def _valid(ly: np.ndarray, lx: np.ndarray) -> np.ndarray:
    return np.isfinite(ly) & np.isfinite(lx)


def evaluate_candidate(ly, lx, alpha_3a: float, beta_3a: float, filt: dict[str, Any], label: str = "") -> dict[str, Any]:
    """ly, lx: the 504 formation log signal prices of Y and X (NaN allowed for invalid/non-positive prices).
    filt: half_life_min_days, half_life_max_days, min_zero_crossings, max_hedge_ratio_drift, require_positive_hedge_ratio."""
    ly, lx = np.asarray(ly, float), np.asarray(lx, float)
    n = len(ly)
    ok = _valid(ly, lx)
    h = K.MIN_HALF_OBS
    n1, n2 = int(ok[:h].sum()), int(ok[h:2 * h].sum())
    obs_pass = bool(n == K.MIN_FORMATION_OBS and int(ok.sum()) == n and n1 == h and n2 == h)
    r: dict[str, Any] = {"n_formation_obs": int(ok.sum()), "n_half1_obs": n1, "n_half2_obs": n2, "obs_pass": obs_pass,
                         "ols_alpha_3a": float(alpha_3a), "ols_beta_3a": float(beta_3a)}
    nan = float("nan")
    if not obs_pass:
        # S1 failed. S2, S4, S5 and S7 need the full, valid 504 observations (and halves); computing them on a subset would be a
        # different methodology, so they are NOT EVALUATED: values blank, status NOT_EVALUATED, and they are never counted as
        # failures of those filters. S6 depends only on the Phase 3A beta and IS evaluated. The candidate is ineligible because of S1.
        beta_ok = bool(beta_3a > 0) if filt["require_positive_hedge_ratio"] else True
        r.update(alpha_refit=nan, beta_refit=nan, alpha_abs_diff=nan, beta_abs_diff=nan, coef_check_pass=False,
                 hl_b=nan, hl_intercept=nan, hl_sessions=nan, hl_status=K.NOT_EVALUATED, hl_pass=False,
                 zero_crossings=nan, n_zero_runs=nan, zc_pass=False, beta_full=float(beta_3a), beta_pos_pass=beta_ok,
                 beta_half1=nan, beta_half2=nan, drift=nan, drift_status=K.NOT_EVALUATED,
                 drift_reason="S1 failed: formation observations not valid; drift not evaluated", drift_pass=False, eligible=False,
                 fail_reasons="obs" + ("" if beta_ok else ";beta_nonpositive"))
        return r
    # S2 coefficient check: refit on the same observations; a mismatch is a HARD STOP, refitted values are never used.
    fit = cg.ols_hedge(ly, lx)
    if fit["status"] != "ok":
        raise CoefficientMismatchError(f"{label}: OLS refit failed ({fit['status']}: {fit['reason']})")
    a_ok = bool(np.isclose(fit["alpha"], alpha_3a, rtol=K.RTOL, atol=K.ATOL))
    b_ok = bool(np.isclose(fit["beta"], beta_3a, rtol=K.RTOL, atol=K.ATOL))
    r.update(alpha_refit=float(fit["alpha"]), beta_refit=float(fit["beta"]), alpha_abs_diff=float(abs(fit["alpha"] - alpha_3a)),
             beta_abs_diff=float(abs(fit["beta"] - beta_3a)), coef_check_pass=a_ok and b_ok)
    if not (a_ok and b_ok):
        raise CoefficientMismatchError(f"{label}: refit alpha={fit['alpha']!r} beta={fit['beta']!r} vs Phase 3A "
                                       f"alpha={alpha_3a!r} beta={beta_3a!r} (rtol={K.RTOL}, atol={K.ATOL})")
    s = ly - alpha_3a - beta_3a * lx                                   # S3: Phase 3A parameters, never the refit
    # S4 half-life
    hq = hl.half_life_ar1(s, K.HL_REGRESSION_OBS)
    r.update(hl_b=hq["b"], hl_intercept=hq["intercept"], hl_sessions=hq["hl_sessions"], hl_status=hq["status"],
             hl_pass=bool(hq["status"] == "ok" and hl.within_bounds(hq["hl_sessions"], filt["half_life_min_days"], filt["half_life_max_days"])))
    # S5 zero crossings
    zc, runs = sm.count_zero_crossings(s)
    r.update(zero_crossings=int(zc), n_zero_runs=int(runs), zc_pass=bool(zc >= filt["min_zero_crossings"]))
    # S6 hedge ratio
    r.update(beta_full=float(beta_3a), beta_pos_pass=bool(beta_3a > 0) if filt["require_positive_hedge_ratio"] else True)
    # S7 drift
    hb = sm.split_half_betas(ly, lx, h)
    drift, dstat, dreason = sm.hedge_ratio_drift(hb["beta_half1"], hb["beta_half2"], K.BETA_NEAR_ZERO)
    if dstat == "ok" and hb["status_half2"] != "ok":
        drift, dstat, dreason = float("nan"), "invalid_beta_half2", f"half 2: {hb['reason_half2']}"
    r.update(beta_half1=hb["beta_half1"], beta_half2=hb["beta_half2"], drift=drift, drift_status=dstat, drift_reason=dreason,
             drift_pass=bool(dstat == "ok" and drift <= filt["max_hedge_ratio_drift"]))
    fails = [name for name, ok_ in (("half_life:" + str(hq["status"]) if hq["status"] != "ok" else "half_life", r["hl_pass"]),
                                    ("zero_crossings", r["zc_pass"]), ("beta_nonpositive", r["beta_pos_pass"]),
                                    ("drift:" + dstat if dstat != "ok" else "drift", r["drift_pass"])) if not ok_]
    r["eligible"] = bool(not fails)
    r["fail_reasons"] = ";".join(fails)
    return r
