"""Walk-forward windows and spin-off eligibility of candidate pairs (Phase 2 support for Phase 3).

Window definition (an ASSUMPTION to confirm in Phase 3; the design text says "inside each period"):
trading windows tile each period in blocks of ``trading_window_days`` sessions (the last block of a period
may be shorter; nothing is carried across a period boundary). The formation window is the
``formation_window_days`` sessions immediately BEFORE the trading window start (causal look-back, which may
reach into the previous period). With ``formation_within_period=True`` the formation window must also start
inside the period, so the first trading window of a period starts ``formation_window_days`` sessions later.
A window without a full formation history is marked ``available = False``; nothing is padded.

Spin-off rule (approved): a pair is ineligible for a formation window if EITHER ticker has a spin-off-like
ex-date inside [formation_start, formation_end] (inclusive). Windows entirely before or after an event stay eligible.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

import pandas as pd

from statarb.config import get_period


def candidate_pairs(cfg: dict[str, Any], tickers: list[str] | None = None) -> pd.DataFrame:
    """All within-group pairs; restricted to ``tickers`` (e.g. the included universe) when given."""
    keep = set(tickers) if tickers is not None else None
    rows = []
    for group, members in cfg["universe"]["groups"].items():
        m = [t for t in members if keep is None or t in keep]
        rows += [{"group": group, "ticker_a": a, "ticker_b": b} for a, b in combinations(m, 2)]
    return pd.DataFrame(rows, columns=["group", "ticker_a", "ticker_b"])


def walk_forward_windows(calendar: pd.DatetimeIndex, cfg: dict[str, Any],
                         formation_within_period: bool = False) -> pd.DataFrame:
    fw, tw = cfg["selection"]["formation_window_days"], cfg["selection"]["trading_window_days"]
    rows = []
    for period in ("train", "validation", "test"):
        p0, p1 = get_period(cfg, period)
        pos = [i for i, d in enumerate(calendar) if p0 <= d <= p1]
        if not pos:
            continue
        first, last = pos[0], pos[-1]
        start = first + (fw if formation_within_period else 0)
        k = 0
        for t0 in range(start, last + 1, tw):
            t1 = min(t0 + tw - 1, last)
            f0, f1 = t0 - fw, t0 - 1
            ok = f0 >= 0
            rows.append({
                "period": period, "window_id": f"{period}-{k:02d}",
                "formation_start": calendar[f0] if ok else pd.NaT,
                "formation_end": calendar[f1] if ok else pd.NaT,
                "trading_start": calendar[t0], "trading_end": calendar[t1],
                "n_trading_days": t1 - t0 + 1, "available": bool(ok),
            })
            k += 1
    return pd.DataFrame(rows, columns=["period", "window_id", "formation_start", "formation_end", "trading_start",
                                       "trading_end", "n_trading_days", "available"])


def spinoff_eligibility(windows: pd.DataFrame, pairs: pd.DataFrame, events: pd.DataFrame,
                        apply_rule: bool = True) -> pd.DataFrame:
    """One row per (available window, pair) with eligibility and the blocking event(s).

    ``events`` needs columns ticker, date, kind (kind == 'spinoff_like' blocks).
    """
    ev = events[events["kind"] == "spinoff_like"]
    by_ticker = {t: sorted(pd.to_datetime(g["date"])) for t, g in ev.groupby("ticker")}
    rows = []
    for _, w in windows[windows["available"]].iterrows():
        f0, f1 = w["formation_start"], w["formation_end"]
        inside = {t: [d for d in ds if f0 <= d <= f1] for t, ds in by_ticker.items()}
        inside = {t: v for t, v in inside.items() if v}
        for _, p in pairs.iterrows():
            hit = [(t, d) for t in (p["ticker_a"], p["ticker_b"]) for d in inside.get(t, [])]
            rows.append({
                "window_id": w["window_id"], "period": w["period"], "group": p["group"],
                "ticker_a": p["ticker_a"], "ticker_b": p["ticker_b"],
                "spinoff_in_formation": bool(hit),
                "eligible": (not hit) if apply_rule else True,
                "blocking_events": ";".join(f"{t}@{d.date()}" for t, d in hit),
            })
    return pd.DataFrame(rows, columns=["window_id", "period", "group", "ticker_a", "ticker_b",
                                       "spinoff_in_formation", "eligible", "blocking_events"])


def summarise_exclusions(elig: pd.DataFrame, windows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Counts of excluded pair-window combinations, affected windows and distinct pairs."""
    if elig.empty:
        z = pd.DataFrame([{"available_windows": 0, "unavailable_windows": int((~windows["available"]).sum()) if len(windows) else 0,
                           "candidate_pairs": 0, "pair_window_slots": 0, "pair_windows_excluded": 0,
                           "windows_with_exclusions": 0, "distinct_pairs_ever_excluded": 0, "pairs_never_eligible": 0}])
        return {"total": z, "per_period": pd.DataFrame(columns=["period", "windows", "windows_with_exclusions",
                "pair_window_slots", "pair_windows_excluded", "share_excluded"]),
                "per_window": pd.DataFrame(columns=["period", "window_id", "pairs", "excluded", "share_excluded"]),
                "by_ticker": pd.DataFrame(columns=["ticker", "pair_windows_excluded", "windows"])}
    avail = windows[windows["available"]]
    n_pairs = elig[["ticker_a", "ticker_b"]].drop_duplicates().shape[0] if len(elig) else 0
    ex = elig[~elig["eligible"]]
    per_window = (elig.groupby(["period", "window_id"]).agg(pairs=("eligible", "size"),
                                                            excluded=("eligible", lambda x: int((~x).sum()))).reset_index())
    per_window["share_excluded"] = per_window["excluded"] / per_window["pairs"]
    per_period = per_window.groupby("period").agg(
        windows=("window_id", "size"), windows_with_exclusions=("excluded", lambda x: int((x > 0).sum())),
        pair_window_slots=("pairs", "sum"), pair_windows_excluded=("excluded", "sum")).reset_index()
    per_period["share_excluded"] = per_period["pair_windows_excluded"] / per_period["pair_window_slots"]
    total = pd.DataFrame([{
        "available_windows": len(avail), "unavailable_windows": int((~windows["available"]).sum()),
        "candidate_pairs": n_pairs, "pair_window_slots": len(elig), "pair_windows_excluded": len(ex),
        "windows_with_exclusions": int((per_window["excluded"] > 0).sum()),
        "distinct_pairs_ever_excluded": ex[["ticker_a", "ticker_b"]].drop_duplicates().shape[0],
        "pairs_never_eligible": int((elig.groupby(["ticker_a", "ticker_b"])["eligible"].sum() == 0).sum()) if len(elig) else 0,
    }])
    by_ticker = (ex.assign(t=ex["blocking_events"].str.split(";")).explode("t")
                 .assign(ticker=lambda d: d["t"].str.split("@").str[0])
                 .groupby("ticker").agg(pair_windows_excluded=("window_id", "size"),
                                        windows=("window_id", "nunique")).reset_index()
                 if len(ex) else pd.DataFrame(columns=["ticker", "pair_windows_excluded", "windows"]))
    return {"total": total, "per_period": per_period, "per_window": per_window, "by_ticker": by_ticker}
