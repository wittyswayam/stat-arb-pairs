"""Set-comparison tables (spec section 5): pair-window observations and distinct pairs, never combined."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from statarb.selection import phase3b_constants as K
from statarb.selection.phase3b_io import Phase3BError

BASE = ["n_primary", "n_expanded", "n_union", "overlap", "primary_only", "expanded_only", "jaccard", "jaccard_defined"]


def set_stats(a: set, b: set) -> dict[str, object]:
    """A = primary, B = expanded. Jaccard is undefined (NaN, jaccard_defined False) when the union is empty."""
    u = len(a | b)
    return {"n_primary": len(a), "n_expanded": len(b), "n_union": u, "overlap": len(a & b), "primary_only": len(a - b),
            "expanded_only": len(b - a), "jaccard": (len(a & b) / u) if u else np.nan, "jaccard_defined": bool(u)}


def _period_scopes(windows: pd.DataFrame) -> dict[str, set[str]]:
    d = {p: set(windows.loc[windows["period"] == p, "window_id"]) for p in K.PERIODS}
    d["all_periods"] = set(windows["window_id"])
    return d


def comparison_frame(obs_p: set[tuple[str, str]], obs_e: set[tuple[str, str]], windows: pd.DataFrame) -> pd.DataFrame:
    """Rows: pair_window_observation x each window (manifest order) + 4 period scopes; distinct_pair x 4 period scopes."""
    rows = []
    for w in windows["window_id"]:
        rows.append({"unit": "pair_window_observation", "scope_type": "window", "scope": w,
                     **set_stats({x for x in obs_p if x[0] == w}, {x for x in obs_e if x[0] == w})})
    scopes = _period_scopes(windows)
    for s in K.SCOPES:
        rows.append({"unit": "pair_window_observation", "scope_type": "period", "scope": s,
                     **set_stats({x for x in obs_p if x[0] in scopes[s]}, {x for x in obs_e if x[0] in scopes[s]})})
    for s in K.SCOPES:
        rows.append({"unit": "distinct_pair", "scope_type": "period", "scope": s,
                     **set_stats({x[1] for x in obs_p if x[0] in scopes[s]}, {x[1] for x in obs_e if x[0] in scopes[s]})})
    return pd.DataFrame(rows, columns=["unit", "scope_type", "scope"] + BASE)


def sensitivity_frame(main: pd.DataFrame, without: pd.DataFrame) -> pd.DataFrame:
    cols = ["n_primary", "n_expanded", "n_union", "overlap", "primary_only", "expanded_only", "jaccard", "jaccard_defined"]
    m = main.rename(columns={c: f"{c}_main" for c in cols})
    w = without.rename(columns={c: f"{c}_without" for c in cols})
    out = m.merge(w, on=["unit", "scope_type", "scope"], how="inner", validate="one_to_one")
    order = ["unit", "scope_type", "scope"]
    for sfx in ("main", "without"):
        order += [f"{c}_{sfx}" for c in ("n_primary", "n_expanded", "n_union", "overlap", "primary_only", "expanded_only", "jaccard", "jaccard_defined")]
    return out[order]


def by_window_table(frame: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    f = frame[(frame["unit"] == "pair_window_observation") & (frame["scope_type"] == "window")].rename(columns={"scope": "window_id"})
    f = f.merge(windows[["window_id", "period"]], on="window_id")
    return f[["window_id", "period"] + BASE].reset_index(drop=True)


def obs_by_period_table(frame: pd.DataFrame, windows: pd.DataFrame, pools: dict[tuple[str, str], list[str]]) -> pd.DataFrame:
    f = frame[(frame["unit"] == "pair_window_observation") & (frame["scope_type"] == "period")].copy()
    scopes = _period_scopes(windows)
    f["n_windows"] = [len(scopes[s]) for s in f["scope"]]
    for u in K.UNIVERSES:
        f[f"n_windows_{u}_nonempty"] = [sum(1 for w in scopes[s] if pools.get((u, w))) for s in f["scope"]]
    return f.rename(columns={"scope": "scope"})[["scope", "n_windows", "n_windows_primary_nonempty", "n_windows_expanded_nonempty"] + BASE].reset_index(drop=True)


def distinct_by_period_table(frame: pd.DataFrame, obs_p: set, obs_e: set, windows: pd.DataFrame) -> pd.DataFrame:
    f = frame[frame["unit"] == "distinct_pair"].copy()
    scopes = _period_scopes(windows)
    po, eo = [], []
    for s in f["scope"]:
        a = {x[1] for x in obs_p if x[0] in scopes[s]}
        b = {x[1] for x in obs_e if x[0] in scopes[s]}
        po.append(";".join(sorted(a - b)))
        eo.append(";".join(sorted(b - a)))
    f = f.rename(columns={"n_primary": "n_primary_pairs", "n_expanded": "n_expanded_pairs", "n_union": "n_union_pairs", "overlap": "overlap_pairs",
                          "primary_only": "primary_only_pairs", "expanded_only": "expanded_only_pairs"})
    f["primary_only_list"], f["expanded_only_list"] = po, eo
    return f[["scope", "n_primary_pairs", "n_expanded_pairs", "n_union_pairs", "overlap_pairs", "primary_only_pairs",
              "expanded_only_pairs", "jaccard", "jaccard_defined", "primary_only_list", "expanded_only_list"]].reset_index(drop=True)


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return bool(a == b)


def pair_comparison_table(ef: pd.DataFrame, pools: dict[tuple[str, str], list[str]]) -> pd.DataFrame:
    """One row per (window_id, pair_id) that is an FDR candidate in at least one universe. Differences = expanded - primary
    and are only filled where both universes have the candidate; any non-identical value is a hard stop (same computation)."""
    vals = ["beta_full", "beta_half1", "beta_half2", "drift"]
    P = ef[ef["universe"] == "primary"].set_index(["window_id", "pair_id"])
    E = ef[ef["universe"] == "expanded"].set_index(["window_id", "pair_id"])
    keys = sorted(set(P.index) | set(E.index))
    rows = []
    for (w, p) in keys:
        rp, re_ = (P.loc[(w, p)] if (w, p) in P.index else None), (E.loc[(w, p)] if (w, p) in E.index else None)
        base = rp if rp is not None else re_
        row = {"window_id": w, "period": base["period"], "pair_id": p, "group": base["group"],
               "candidate_primary": rp is not None, "candidate_expanded": re_ is not None,
               "eligible_primary": bool(rp["eligible"]) if rp is not None else False,
               "eligible_expanded": bool(re_["eligible"]) if re_ is not None else False,
               "in_pool_primary": p in pools.get(("primary", w), []), "in_pool_expanded": p in pools.get(("expanded", w), [])}
        for v in vals:
            row[f"{v}_primary"] = rp[v] if rp is not None else np.nan
            row[f"{v}_expanded"] = re_[v] if re_ is not None else np.nan
            if rp is not None and re_ is not None:
                if not _same(rp[v], re_[v]):
                    raise Phase3BError(f"{v} differs between universes for ({w}, {p}): {rp[v]!r} vs {re_[v]!r}")
                row[f"{v}_diff"] = 0.0 if not pd.isna(rp[v]) else np.nan
            else:
                row[f"{v}_diff"] = np.nan
        rows.append(row)
    cols = ["window_id", "period", "pair_id", "group", "candidate_primary", "candidate_expanded", "eligible_primary", "eligible_expanded",
            "in_pool_primary", "in_pool_expanded"]
    for v in vals:
        cols += [f"{v}_primary", f"{v}_expanded", f"{v}_diff"]
    return pd.DataFrame(rows, columns=cols)
