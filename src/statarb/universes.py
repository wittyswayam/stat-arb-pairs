"""The two Phase 3 universes (approved) and their membership table.

primary  : conservative. Tickers whose dividend units are verified (or unaffected by any adjustment), T through its
           rebuilt signal series, and USO if its no-dividend history is suitable.
expanded : sensitivity. Every ticker in the clean panel, unverified ones included, with their data-quality flags kept.

The selection procedure, including the multiple-testing correction, is run independently on each universe; nothing
in the primary universe is conditioned on the expanded one or the reverse. Independent-source validation is shown
next to the frozen classification and does NOT change membership (a change would be the user's decision).
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

import pandas as pd

from statarb.data import dividend_units as du


def build_membership(quality: pd.DataFrame, flagged: pd.DataFrame, cfg: dict[str, Any],
                     independent: pd.DataFrame | None = None) -> pd.DataFrame:
    ucfg = cfg["universes"]
    allowed = set(ucfg["primary"]["include_dividend_unit_assessments"])
    indep_ok = set(ucfg["primary"].get("include_independent_verdicts", []))
    q = quality.copy()
    groups = {t: g for g, members in cfg["universe"]["groups"].items() for t in members}
    fl = flagged[flagged["kind"].astype(str).str.startswith(("dividend_units", "spinoff"))] if len(flagged) else flagged
    flags = fl.groupby("ticker")["kind"].agg(lambda s: ";".join(sorted(set(s)))) if len(fl) else pd.Series(dtype=str)
    out = pd.DataFrame({
        "ticker": q["ticker"], "group": q["ticker"].map(groups), "in_clean_panel": q["included"].astype(bool),
        "n_split_events": q.get("n_split_events"), "n_spinoff_like": q.get("n_spinoff_like"),
        "dividend_units_assessment": q["dividend_units_assessment"], "dividend_units_status_first_pass": q["dividend_units_status"],
        "signal_source": q["signal_source"], "flags": q["ticker"].map(flags).fillna("")})
    if independent is not None and len(independent):
        out["independent_validation"] = out["ticker"].map(independent.set_index("ticker")["verdict"]).fillna("no_independent_source_retrieved")
    else:
        out["independent_validation"] = "no_independent_source_retrieved"

    def primary(r) -> tuple[bool, str]:
        if not r["in_clean_panel"]:
            return False, "not in clean panel"
        a = r["dividend_units_assessment"]
        if a not in allowed and r["independent_validation"] in indep_ok:
            if (r["n_spinoff_like"] or 0) > 0:
                return False, "independent confirmation but spin-off events: not qualified"
            return True, f"independent validation: {r['independent_validation']} (frozen classifier: {a})"
        if a not in allowed:
            return False, f"dividend units {a}"
        if a == du.NO_DIVIDENDS and (r["n_spinoff_like"] or 0) > 0:
            return False, "no-dividend history but spin-off events: not suitable"
        return True, ("rebuilt signal series" if r["signal_source"] != "yahoo_adj_close" else a)

    res = out.apply(primary, axis=1, result_type="expand")
    out["in_primary"], out["primary_reason"] = res[0].astype(bool), res[1]
    out["in_expanded"] = out["in_clean_panel"]
    return out


def tickers(membership: pd.DataFrame, which: str) -> list[str]:
    return sorted(membership.loc[membership[f"in_{which}"], "ticker"])


def pair_counts(membership: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for g, members in cfg["universe"]["groups"].items():
        row = {"group": g}
        for u in ("primary", "expanded"):
            ts = set(tickers(membership, u))
            m = [t for t in members if t in ts]
            row[f"{u}_tickers"], row[f"{u}_pairs"] = len(m), len(list(combinations(m, 2)))
        rows.append(row)
    d = pd.DataFrame(rows)
    d["pairs_only_in_expanded"] = d["expanded_pairs"] - d["primary_pairs"]
    return pd.concat([d, d.drop(columns="group").sum().to_frame().T.assign(group="TOTAL")], ignore_index=True)
