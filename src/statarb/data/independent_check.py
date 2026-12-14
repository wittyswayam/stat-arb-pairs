"""Comparison of Yahoo's raw Dividends with independently published issuer / fund dividend records.

Thresholds are pre-registered in ``config.corporate_actions.independent_validation`` (set before any comparison was run).
This check does NOT change the frozen dividend-unit classification; it is reported next to it.

For every published record the matching Yahoo dividend is found (ex-date within +-3 days; for sources that publish only
a record date, a Yahoo date up to 5 days before it). The published amount is converted to the two hypotheses for what
Yahoo's raw number should be:

* scaled   : in the same back-adjusted units as Yahoo's Close
* unscaled : in the units in force on the date (traded units)

``amount_basis`` says how the source states amounts:
  traded_unadjusted / as_paid_traded      : the amount actually paid per share then
        scaled = amount / F_total       unscaled = amount
  split_adjusted_to_current_shares        : adjusted for genuine splits only (no spin-off adjustment)
        scaled = amount / F_spinoff     unscaled = amount * F_genuine
A record is informative only if the two expectations differ by more than twice the tolerance (after the last
corporate-action date both coincide and the record cannot discriminate).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from statarb.data import corporate_actions as ca


def _factors(index: pd.DatetimeIndex, splits: pd.Series, tol: float) -> tuple[pd.Series, pd.Series]:
    ev = ca.classify_events(splits.reindex(index).fillna(0.0), tol)
    f_total = ca.cumulative_factor(index, splits)
    g = ev[ev["kind"] == ca.GENUINE]
    f_gen = pd.Series(1.0, index=index)
    for _, e in g.iterrows():
        f_gen = f_gen * np.where(index < e["date"], e["ratio"], 1.0)
    return f_total, f_gen


def compare_source(records: pd.DataFrame, dividends: pd.Series, splits: pd.Series, params: dict[str, Any],
                   integer_ratio_tolerance: float = 1e-4) -> tuple[pd.DataFrame, dict[str, Any]]:
    idx = dividends.index
    ydates = idx[(dividends > 0).to_numpy()]
    f_total, f_gen = _factors(idx, splits, integer_ratio_tolerance)
    tol = params["tolerance_rel"]
    rows = []
    for _, r in records.iterrows():
        d = pd.Timestamp(r["date"])
        if d < idx[0] or d > idx[-1]:
            continue
        if r["date_kind"] == "ex_date":
            cand = ydates[(abs((ydates - d).days) <= params["ex_date_window_days"])]
        else:
            cand = ydates[((d - ydates).days >= 0) & ((d - ydates).days <= params["record_date_window_days"])]
        if len(cand) == 0:
            rows.append({**r.to_dict(), "yahoo_date": pd.NaT, "yahoo_raw": np.nan, "matched": False})
            continue
        yd = cand[np.argmin(abs((cand - d).days))]
        ft, fg = float(f_total.loc[yd]), float(f_gen.loc[yd])
        amt = float(r["amount"])
        if r["amount_basis"] == "split_adjusted_to_current_shares":
            exp_s, exp_u = amt / (ft / fg), amt * fg
        else:
            exp_s, exp_u = amt / ft, amt
        raw = float(dividends.loc[yd])
        slack = params.get("abs_slack", 0.0006)
        hit = lambda e: abs(raw - e) <= tol * e + slack
        rows.append({**r.to_dict(), "yahoo_date": yd, "date_offset_days": int((d - yd).days), "yahoo_raw": raw,
                     "factor_total": ft, "factor_genuine": fg, "expected_if_scaled": exp_s,
                     "expected_if_unscaled": exp_u, "matched": True,
                     "informative": abs(exp_s - exp_u) > 2 * (tol * min(exp_s, exp_u) + slack),
                     "fits_scaled": hit(exp_s), "fits_unscaled": hit(exp_u)})
    det = pd.DataFrame(rows)
    if det.empty or not det["matched"].any():
        return det, {"n_records": len(det), "n_matched": 0, "n_informative": 0, "verdict": "no_matches"}
    m = det[det["matched"]]
    inf = m[m["informative"]]
    s = {"n_records": len(det), "n_matched": int(len(m)), "n_informative": int(len(inf)),
         "share_matched": float(len(m) / len(det)),
         "median_abs_date_offset_days": float(m["date_offset_days"].abs().median()),
         "share_fits_scaled": float(inf["fits_scaled"].mean()) if len(inf) else np.nan,
         "share_fits_unscaled": float(inf["fits_unscaled"].mean()) if len(inf) else np.nan,
         "share_raw_equals_published_all_matched": float(((m["yahoo_raw"] - m["amount"]).abs() <= tol * m["amount"] + 0.0006).mean())}
    if len(inf) < params["min_informative"]:
        s["verdict"] = "uninformative_no_adjusted_history_in_published_range"
    elif s["share_fits_scaled"] >= params["share_confirm"] and s["share_fits_unscaled"] <= params["share_reject"]:
        s["verdict"] = "independent_confirms_scaled"
    elif s["share_fits_unscaled"] >= params["share_confirm"] and s["share_fits_scaled"] <= params["share_reject"]:
        s["verdict"] = "independent_confirms_unscaled"
    else:
        s["verdict"] = "inconclusive_mixed"
    return det, s


def run_all(external: pd.DataFrame, tickers: list[str], dividends: pd.DataFrame, splits: pd.DataFrame,
            params: dict[str, Any], integer_ratio_tolerance: float = 1e-4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every ticker; tickers without an external record get ``no_independent_source_retrieved``."""
    details, rows = [], []
    for t in tickers:
        rec = external[external["ticker"] == t]
        if rec.empty or t not in dividends:
            rows.append({"ticker": t, "verdict": "no_independent_source_retrieved", "n_records": 0})
            continue
        det, s = compare_source(rec, dividends[t], splits[t], params, integer_ratio_tolerance)
        det = det.assign(ticker=t)
        details.append(det)
        rows.append({"ticker": t, "source": rec["source"].iloc[0], "source_url": rec["source_url"].iloc[0],
                     "retrieved": rec["retrieved"].iloc[0], **s})
    return (pd.concat(details, ignore_index=True) if details else pd.DataFrame()), pd.DataFrame(rows)
