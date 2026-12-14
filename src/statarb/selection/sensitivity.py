"""Sensitivity of pair eligibility to the dividend-unit status of the tickers (Phase 2 support for Phase 3).

Compares two universes over the approved look-back formation windows: ALL included tickers vs the same
universe EXCLUDING the tickers whose dividend units are not verified. Only things that exist before Phase 3 are
compared: candidate pairs, spin-off eligibility and the descriptive log-return-correlation screen of the selection
design (it uses only data inside each formation window). Cointegration tests, selected pairs and backtest
results do not exist yet (Phase 3 and later; statsmodels is not installed here) and are NOT estimated or imitated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.data import corporate_actions as ca
from statarb.data import dividend_units as du
from statarb.selection import windows as wf


def unverified_tickers(quality: pd.DataFrame,
                       classes: tuple[str, ...] = (du.UNVERIFIED, du.INCONSISTENT)) -> list[str]:
    q = quality[quality["included"] == True]  # noqa: E712
    return sorted(q.loc[q["dividend_units_assessment"].isin(classes), "ticker"])


def pair_table(windows: pd.DataFrame, pairs: pd.DataFrame, events: pd.DataFrame, prices: pd.DataFrame,
               min_abs_corr: float, unverified: list[str]) -> pd.DataFrame:
    """One row per (available window, pair): eligibility after the spin-off rule and the correlation screen.

    The correlation uses ONLY the log returns inside the formation window (look-back); nothing after
    ``formation_end`` is read.
    """
    elig = wf.spinoff_eligibility(windows, pairs, events, apply_rule=True)
    logp = np.log(prices)
    uv = set(unverified)
    corr = []
    wmap = windows.set_index("window_id")
    for wid, g in elig.groupby("window_id", sort=False):
        f0, f1 = wmap.loc[wid, "formation_start"], wmap.loc[wid, "formation_end"]
        r = logp.loc[f0:f1].diff().iloc[1:]
        c = r.corr()
        for i in g.index:
            a, b = elig.at[i, "ticker_a"], elig.at[i, "ticker_b"]
            ok = a in c.index and b in c.index and r[a].notna().all() and r[b].notna().all()
            corr.append((i, float(c.at[a, b]) if ok else np.nan))
    cs = pd.Series(dict(corr))
    elig["formation_corr"] = cs.reindex(elig.index)
    elig["passes_screen"] = elig["eligible"] & (elig["formation_corr"].abs() >= min_abs_corr)
    elig["involves_unverified"] = elig["ticker_a"].isin(uv) | elig["ticker_b"].isin(uv)
    return elig


def compare_universes(pt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Included-vs-excluded comparison per window, per period and in total (counts and set differences)."""
    cols = ["candidate_all", "candidate_excl", "eligible_all", "eligible_excl", "screened_all", "screened_excl",
            "eligible_lost", "screened_lost"]
    if pt.empty:
        z = pd.DataFrame([{**{c: 0 for c in cols}, "share_screened_lost": np.nan, "windows": 0}])
        return {"per_window": pd.DataFrame(columns=["period", "window_id", *cols, "share_screened_lost"]),
                "per_period": pd.DataFrame(columns=["period", *cols, "share_screened_lost"]), "total": z}
    rows = []
    for (wid, period), g in pt.groupby(["window_id", "period"], sort=False):
        ex = g[~g["involves_unverified"]]
        rows.append({
            "period": period, "window_id": wid,
            "candidate_all": len(g), "candidate_excl": len(ex),
            "eligible_all": int(g["eligible"].sum()), "eligible_excl": int(ex["eligible"].sum()),
            "screened_all": int(g["passes_screen"].sum()), "screened_excl": int(ex["passes_screen"].sum()),
        })
    w = pd.DataFrame(rows)
    w["eligible_lost"] = w["eligible_all"] - w["eligible_excl"]
    w["screened_lost"] = w["screened_all"] - w["screened_excl"]
    w["share_screened_lost"] = np.where(w["screened_all"] > 0, w["screened_lost"] / w["screened_all"], np.nan)
    per = w.groupby("period", sort=False)[["candidate_all", "candidate_excl", "eligible_all", "eligible_excl",
                                           "screened_all", "screened_excl", "eligible_lost", "screened_lost"]].sum().reset_index()
    per["share_screened_lost"] = per["screened_lost"] / per["screened_all"]
    tot = w[["candidate_all", "candidate_excl", "eligible_all", "eligible_excl", "screened_all", "screened_excl",
             "eligible_lost", "screened_lost"]].sum().to_frame().T
    tot["share_screened_lost"] = tot["screened_lost"] / tot["screened_all"]
    tot["windows"] = len(w)
    return {"per_window": w, "per_period": per, "total": tot}


def stability_of_screened_set(pt: pd.DataFrame) -> pd.DataFrame:
    """For each window, the screened pairs among the verified-only universe are a subset of the full set by
    construction; report how many pairs per window involve an unverified ticker and the share of screened pairs
    that would be lost."""
    g = pt[pt["passes_screen"]].groupby("window_id", sort=False)["involves_unverified"].agg(["size", "sum"])
    g.columns = ["screened_pairs", "screened_pairs_with_unverified"]
    g["share"] = g["screened_pairs_with_unverified"] / g["screened_pairs"]
    return g.reset_index()


def hypothetical_exposure(tickers: list[str], close: pd.DataFrame, dividends: pd.DataFrame, splits: pd.DataFrame,
                          window: int = 60) -> pd.DataFrame:
    """HYPOTHETICAL: if these tickers' pre-event dividends were in traded units (like T), by how much would Yahoo's
    Adj Close return differ from the units-consistent one? Arithmetic on real columns under a stated hypothesis, not
    evidence that the hypothesis is true. Signed: positive = Yahoo overstates."""
    rows = []
    for t in tickers:
        o = ca.adj_close_overstatement(close[t], dividends[t], splits[t], window=window)
        f = ca.cumulative_factor(close.index, splits[t])
        rows.append({"ticker": t, "hypothetical_overstatement_bp_per_year": o.annual_bp,
                     f"mean_{window}d_window_bp": o.mean_window_bp, f"max_{window}d_window_bp": o.max_window_bp,
                     "share_of_days_before_last_event": float((abs(f - 1) > 1e-7).mean())})
    return pd.DataFrame(rows, columns=["ticker", "hypothetical_overstatement_bp_per_year", "mean_60d_window_bp",
                                       "max_60d_window_bp", "share_of_days_before_last_event"])
