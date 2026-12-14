"""Stricter dividend-unit assessment (are Dividends in the same units as the back-adjusted Close?).

IMPORTANT LIMIT. Everything here uses the same Yahoo files (Close, Dividends, Stock Splits and the factors
derived from them). Agreement between these checks is internal consistency of one vendor's data, NOT
independent vendor validation. "Verified" below means "no internal evidence against, and strong internal
evidence for"; it never means confirmed by a second source.

Three independent statistics per segment (a segment lies between two consecutive Stock Splits entries and has
a constant cumulative factor F; Close in a segment is Close_traded / F):

M1  Round amounts. Dividends x F are round (cents / half cents / quarter cents) iff Dividends are in
    back-adjusted units (SCALED); Dividends themselves are round iff they are in traded units (UNSCALED).
    Binomial test of the hit rate against the chance rate of the grid (Bonferroni over 3 grids).
M2  Annual-dividend continuity across the event (decisive only when |ln k| is large): the dividends in the
    365 days after the event over those in the 365 days before is ~1 if consistent, ~1/k if unscaled.
M3  Ex-date price drop (DIAGNOSTIC ONLY, NOT SCORED): the market-adjusted ex-date return should equal minus the
    TRUE yield, so its slope on the reported yield D/Close_prev is ~1 if consistent and ~1/F if unscaled
    (bootstrap CI over events). Run on the real data it disagreed with an external spot check (XLE: Yahoo's
    pre-split dividends are exactly half of the amounts an aggregator lists, i.e. scaled, while M3 leaned
    "unscaled" for XLB, XLE, XLU) and with the round-amount evidence for T. The ex-date drop is not an
    unbiased estimate of the dividend, so M3 was demoted to a reported diagnostic BEFORE classification
    (a decision taken after seeing these results, documented as such).

M2 is applied to genuine splits only: at a spin-off the company usually resets its dividend (ABT, T, MMM, ...),
which would masquerade as a unit error.

Segment call = score from M1 (strong round-amount evidence counts 2, weak 1) and M2 (1). A side needs a score
>= 2 with 0 on the other side to be "verified"; evidence on both sides is a conflict.
Ticker classification: verified_scaled | verified_unscaled_reconstructable | unverified_insufficient_evidence |
inconsistent_unreconstructable. Ambiguity is never forced into a verified class.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

VERIFIED_SCALED = "verified_scaled"
VERIFIED_UNSCALED = "verified_unscaled_reconstructable"
UNVERIFIED = "unverified_insufficient_evidence"
INCONSISTENT = "inconsistent_unreconstructable"
NO_ADJUSTMENT = "no_adjustment_applied"
NO_DIVIDENDS = "no_dividends_in_adjusted_history"

GRIDS = ((0.01, 0.0008), (0.005, 0.0006), (0.0025, 0.0004))

DEFAULTS = dict(integer_ratio_tolerance=1e-4, grid_p_strong=1e-3, grid_p_weak=0.01, grid_p_other=0.05, min_dividends=4,
                continuity_window_days=365, continuity_min_abs_ln_k=0.5, continuity_margin=0.15,
                exdrop_min_events=12, exdrop_bootstrap=2000, exdrop_seed=0)


def _params(p: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULTS, **(p or {})}


def segments(dividends: pd.Series, splits: pd.Series) -> pd.DataFrame:
    """Segments between corporate-action entries: dates, constant factor F and the dividend dates in them."""
    idx = dividends.index
    s = splits.reindex(idx).fillna(0.0)
    s = s.where(s > 0, 1.0)
    f = s[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    seg = (s != 1.0)[::-1].cumsum()[::-1]
    rows = []
    for g in sorted(seg.unique(), reverse=True):
        ix = idx[(seg == g).to_numpy()]
        rows.append({"segment_start": ix[0], "segment_end": ix[-1], "factor": float(f.loc[ix[0]]),
                     "dividend_dates": [d for d in ix if dividends.loc[d] > 0],
                     "event_after": (ix[-1] if g > 0 else pd.NaT)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- M1
def round_amount_test(dv: np.ndarray, factor: float, p: dict[str, Any]) -> dict[str, Any]:
    n = len(dv)
    best = None
    for grid, tol in GRIDS:
        chance = min(1.0, 2 * tol / grid)
        hs = int((np.abs(dv * factor / grid - np.round(dv * factor / grid)) * grid < tol).sum())
        hu = int((np.abs(dv / grid - np.round(dv / grid)) * grid < tol).sum())
        ps = min(1.0, 3 * binomtest(hs, n, chance, alternative="greater").pvalue)
        pu = min(1.0, 3 * binomtest(hu, n, chance, alternative="greater").pvalue)
        key = -abs(np.log10(max(ps, 1e-300)) - np.log10(max(pu, 1e-300)))   # pick the grid that SEPARATES the hypotheses most
        if best is None or key < best["key"]:
            best = dict(key=key, grid=grid, hits_scaled=hs, hits_unscaled=hu, p_scaled=ps, p_unscaled=pu)
    ps, pu = best["p_scaled"], best["p_unscaled"]
    sig_s, sig_u = ps < p["grid_p_weak"], pu < p["grid_p_weak"]
    if sig_s and not sig_u and pu >= p["grid_p_other"]:
        v, strong = "scaled", ps < p["grid_p_strong"]
    elif sig_u and not sig_s and ps >= p["grid_p_other"]:
        v, strong = "unscaled", pu < p["grid_p_strong"]
    else:
        v, strong = "ambiguous", False
    return {"verdict": v, "strong": strong, **{k: best[k] for k in ("grid", "hits_scaled", "hits_unscaled", "p_scaled", "p_unscaled")}}


# ----------------------------------------------------------------------------- M2
def continuity_test(dividends: pd.Series, event_date: pd.Timestamp, k: float, p: dict[str, Any]) -> dict[str, Any]:
    out = {"verdict": "not_applicable", "ratio": np.nan, "k": k}
    if abs(np.log(k)) < p["continuity_min_abs_ln_k"]:
        return out
    w = pd.Timedelta(days=p["continuity_window_days"])
    d = dividends[dividends > 0]
    if d.index[0] > event_date - w or d.index[-1] < event_date + w - pd.Timedelta(days=100):
        return out                                   # needs a full year of dividend history on both sides (approx.)
    before = d[(d.index >= event_date - w) & (d.index < event_date)]
    after = d[(d.index > event_date) & (d.index <= event_date + w)]
    if len(before) < 1 or len(after) < 1:
        return out
    r = float(after.sum() / before.sum())
    out["ratio"] = r
    lr, lk, m = np.log(r), np.log(k), p["continuity_margin"]
    d_scaled, d_unscaled = abs(lr), abs(lr + lk)       # unscaled before-dividends are k times too large -> r ~ 1/k
    out["verdict"] = "scaled" if d_scaled + m < d_unscaled else "unscaled" if d_unscaled + m < d_scaled else "ambiguous"
    return out


# ----------------------------------------------------------------------------- M3
def exdate_drop_test(close: pd.Series, dividends: pd.Series, dates: list, factor: float,
                     market_close: pd.Series | None, seg_start, seg_end, p: dict[str, Any]) -> dict[str, Any]:
    out = {"verdict": "not_applicable", "slope": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_events": len(dates)}
    if market_close is None or len(dates) < p["exdrop_min_events"]:
        return out
    r = np.log(close / close.shift(1))
    mc = market_close.reindex(close.index)
    m = np.log(mc / mc.shift(1))
    ex = pd.Index(dates)
    frame = pd.DataFrame({"r": r, "m": m}, index=close.index)
    base = frame[(frame.index >= seg_start) & (frame.index <= seg_end)].dropna()
    base = base.drop(index=base.index.intersection(ex))
    if len(base) < 60 or base["m"].var() == 0:
        return out
    beta = float(np.cov(base["r"], base["m"])[0, 1] / base["m"].var())
    prev = close.shift(1)
    excess = (r - beta * m).reindex(ex) - float((base["r"] - beta * base["m"]).mean())
    y = (dividends / prev).reindex(ex)
    ok = excess.notna() & y.notna()
    excess, y = excess[ok].to_numpy(), y[ok].to_numpy()
    if len(y) < p["exdrop_min_events"]:
        return out
    est = lambda e, yy: -e.mean() / yy.mean()
    rng = np.random.default_rng(p["exdrop_seed"])
    n = len(y)
    boot = np.array([est(excess[i], y[i]) for i in rng.integers(0, n, (p["exdrop_bootstrap"], n))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    b = est(excess, y)
    h_s, h_u = 1.0, 1.0 / factor
    in_s, in_u = lo <= h_s <= hi, lo <= h_u <= hi
    out.update(slope=float(b), ci_lo=float(lo), ci_hi=float(hi),
               verdict="scaled" if in_s and not in_u else "unscaled" if in_u and not in_s else "ambiguous")
    return out


# ----------------------------------------------------------------------------- combine
def segment_call(m1: dict, m2: dict, m3: dict | None = None) -> tuple[str, int, int]:
    s = u = 0
    if m1["verdict"] == "scaled":
        s += 2 if m1["strong"] else 1
    if m1["verdict"] == "unscaled":
        u += 2 if m1["strong"] else 1
    s += m2["verdict"] == "scaled"                     # M3 is a diagnostic and does not score
    u += m2["verdict"] == "unscaled"
    if s >= 1 and u >= 1:
        return "conflict", s, u
    if s >= 2:
        return "scaled", s, u
    if u >= 2:
        return "unscaled", s, u
    return "insufficient", s, u


def classify_ticker(calls: list[str], n_split_events: int, n_dividends_in_adjusted_history: int | None = None) -> str:
    if n_split_events == 0:
        return NO_ADJUSTMENT
    if n_dividends_in_adjusted_history == 0:
        return NO_DIVIDENDS                      # nothing for a unit error to act on
    if not calls:
        return UNVERIFIED
    if "conflict" in calls or ("scaled" in calls and "unscaled" in calls):
        return INCONSISTENT
    if all(c == "scaled" for c in calls):
        return VERIFIED_SCALED
    if all(c == "unscaled" for c in calls):
        return VERIFIED_UNSCALED
    return UNVERIFIED


def assess_ticker(ticker: str, close: pd.Series, dividends: pd.Series, splits: pd.Series,
                  market_close: pd.Series | None = None, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Segment-level evidence for one ticker; rows only for segments with factor != 1 and enough dividends."""
    p = _params(params)
    seg = segments(dividends, splits)
    rows = []
    for _, s in seg.iterrows():
        dates = s["dividend_dates"]
        if abs(s["factor"] - 1.0) < 1e-7 or len(dates) < p["min_dividends"]:
            continue
        dv = dividends.loc[dates].to_numpy(float)
        m1 = round_amount_test(dv, s["factor"], p)
        k_event = float(splits.loc[s["event_after"]]) if pd.notna(s["event_after"]) else 1.0
        genuine = pd.notna(s["event_after"]) and (round(max(k_event, 1 / k_event)) >= 2 and
                  abs(max(k_event, 1 / k_event) - round(max(k_event, 1 / k_event))) / max(k_event, 1 / k_event) <= p["integer_ratio_tolerance"])
        m2 = continuity_test(dividends, s["event_after"], k_event, p) if genuine else \
            {"verdict": "not_applicable", "ratio": np.nan, "k": k_event if pd.notna(s["event_after"]) else np.nan}
        m3 = exdate_drop_test(close, dividends, dates, s["factor"], market_close, s["segment_start"], s["segment_end"], p)
        call, sc, un = segment_call(m1, m2, m3)
        rows.append({"ticker": ticker, "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                     "factor": s["factor"], "n_dividends": len(dates),
                     "m1_verdict": m1["verdict"], "m1_strong": m1["strong"], "m1_grid": m1["grid"],
                     "m1_hits_scaled": m1["hits_scaled"], "m1_hits_unscaled": m1["hits_unscaled"],
                     "m1_p_scaled": m1["p_scaled"], "m1_p_unscaled": m1["p_unscaled"],
                     "m2_verdict": m2["verdict"], "m2_ratio": m2["ratio"], "m2_event_ratio": m2["k"],
                     "m3_verdict": m3["verdict"], "m3_slope": m3["slope"], "m3_ci_lo": m3["ci_lo"],
                     "m3_ci_hi": m3["ci_hi"], "m3_n_events": m3["n_events"],
                     "score_scaled": sc, "score_unscaled": un, "segment_call": call})
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


SEGMENT_COLUMNS = ["ticker", "segment_start", "segment_end", "factor", "n_dividends", "m1_verdict", "m1_strong",
                   "m1_grid", "m1_hits_scaled", "m1_hits_unscaled", "m1_p_scaled", "m1_p_unscaled", "m2_verdict",
                   "m2_ratio", "m2_event_ratio", "m3_verdict", "m3_slope", "m3_ci_lo", "m3_ci_hi", "m3_n_events",
                   "score_scaled", "score_unscaled", "segment_call"]


def n_dividends_in_adjusted_history(dividends: pd.Series, splits: pd.Series) -> int:
    """Dividends paid before the last Stock Splits entry (the only ones whose units can be wrong)."""
    sp = splits.reindex(dividends.index).fillna(0.0)
    ev = sp[(sp > 0) & (sp != 1.0)]
    if ev.empty:
        return 0
    return int((dividends[dividends.index < ev.index[-1]] > 0).sum())


def assess_params(cfg: dict[str, Any]) -> dict[str, Any]:
    ca = cfg["corporate_actions"]
    return {**DEFAULTS, **ca.get("unit_assessment", {}), "min_dividends": ca["dividend_scale_min_dividends"],
            "integer_ratio_tolerance": ca["integer_ratio_tolerance"]}
