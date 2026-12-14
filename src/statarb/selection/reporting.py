"""Descriptive cross-universe comparison, per-pair stability and the Phase 3A summary. No selection, no performance."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PERIODS = ("train", "validation", "test")


def universe_comparison(fdr: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Per window: BH rejections (selection-oriented FDR) in each universe, their overlap, and hedge-ratio agreement on common pairs."""
    if fdr.empty:
        return pd.DataFrame()
    a = fdr[fdr["universe"] == "primary"].set_index(["window_id", "pair_id"])
    b = fdr[fdr["universe"] == "expanded"].set_index(["window_id", "pair_id"])
    j = a[["q_selection", "fdr_reject_selection"]].join(b[["q_selection", "fdr_reject_selection"]], how="outer", lsuffix="_primary", rsuffix="_expanded")
    ss = spread[["universe", "window_id", "pair_id", "ols_beta"]]
    bp = ss[ss["universe"] == "primary"].set_index(["window_id", "pair_id"])["ols_beta"]
    be = ss[ss["universe"] == "expanded"].set_index(["window_id", "pair_id"])["ols_beta"]
    rows = []
    for wid, g in j.groupby(level="window_id"):
        rp = g["fdr_reject_selection_primary"].fillna(False).astype(bool)
        re_ = g["fdr_reject_selection_expanded"].fillna(False).astype(bool)
        common = g.dropna(subset=["q_selection_primary", "q_selection_expanded"])
        bdiff = (bp.reindex(common.index) - be.reindex(common.index)).abs()
        rows.append({"window_id": wid, "n_pairs_primary": int(g["q_selection_primary"].notna().sum()),
                     "n_pairs_expanded": int(g["q_selection_expanded"].notna().sum()),
                     "fdr_rejections_primary": int(rp.sum()), "fdr_rejections_expanded": int(re_.sum()),
                     "rejected_in_both": int((rp & re_).sum()), "rejected_only_primary": int((rp & ~re_).sum()),
                     "rejected_only_expanded": int((re_ & ~rp).sum()),
                     "median_q_expanded_minus_primary_common": float((common["q_selection_expanded"] - common["q_selection_primary"]).median()) if len(common) else np.nan,
                     "max_abs_beta_diff_common_pairs": float(bdiff.max()) if bdiff.notna().any() else np.nan})
    return pd.DataFrame(rows)


def pair_stability(fdr: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Per universe and pair: how often BH rejects the null in each period, and OLS beta by period (descriptive only)."""
    if fdr.empty:
        return pd.DataFrame()
    rows = []
    sp = spread.set_index(["universe", "window_id", "pair_id"])["ols_beta"] if len(spread) else pd.Series(dtype=float)
    for (u, pid), g in fdr.groupby(["universe", "pair_id"]):
        row = {"universe": u, "pair_id": pid, "group": g["group"].iloc[0], "windows": len(g),
               "windows_spinoff_excluded": int(g["spinoff_excluded"].sum()),
               "windows_fdr_reject": int(g["fdr_reject_selection"].sum())}
        betas = []
        for per in PERIODS:
            gp = g[g["period"] == per]
            row[f"{per}_windows"] = len(gp)
            row[f"{per}_fdr_reject"] = int(gp["fdr_reject_selection"].sum())
            bv = [sp.get((u, w, pid), np.nan) for w in gp["window_id"]]
            bv = [x for x in bv if np.isfinite(x)]
            row[f"{per}_beta_median"] = float(np.median(bv)) if bv else np.nan
            betas += bv
        row["beta_min"], row["beta_max"] = (float(min(betas)), float(max(betas))) if betas else (np.nan, np.nan)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["universe", "group", "pair_id"], kind="mergesort").reset_index(drop=True)


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def summary_markdown(res: dict[str, Any], counts: pd.DataFrame, recon: pd.DataFrame, comp: pd.DataFrame, cfg: dict[str, Any],
                     manifest: dict[str, Any]) -> str:
    sel, fdr, scr = cfg["selection"], res["fdr"], res["screening"]
    p = [f"# Phase 3A statistical screening: summary\n",
         f"Run status: **{manifest['run_status']}**; statsmodels {manifest['libraries']['statsmodels']}; Python {manifest['python']}.\n",
         "This is statistical screening only. A BH rejection is evidence against one pair's no-cointegration null at the "
         "stated FDR level; it is **not** a selected pair. Economic filters (half-life, zero crossings, hedge-ratio drift, "
         "max pairs) belong to Phase 3B. No trading, signals or performance are computed here.\n",
         "## Methodology (approved; unchanged)\n",
         f"- Signal panel: `prices_signal_adj_close.csv` (T from its rebuilt signal series); log prices; formation window {sel['formation_window_days']} sessions "
         f"(preceding), trading window {sel['trading_window_days']}; formation windows are never shortened.",
         f"- Stage 0: ADF levels (c, aic), ADF differences (c, aic), KPSS levels (c, auto). I(1) = ADF-levels p >= {sel['i1_pretest']['adf_levels_pvalue_min']} "
         f"and ADF-diff p < {sel['i1_pretest']['adf_diff_pvalue_max']}; KPSS reported, not gating.",
         "- Correlation (log returns, |r| >= 0.50) is descriptive and never removes a pair from the BH denominator.",
         "- Engle-Granger: statsmodels `coint` (trend c, autolag aic), both orderings, p = min(1, 2*min(p1, p2)); if either ordering fails the pair p-value is unavailable (treated as 1.0).",
         f"- BH at q = {sel['fdr_level']} per universe and per window. Denominator = gross candidate pairs (all pairs of the universe). Spin-off-excluded, EG-unavailable "
         "and (selection-oriented FDR) I(1)-failing pairs have p = 1.0 and stay in the denominator. Ungated q-values are descriptive only.",
         f"- Johansen (det_order {sel['johansen']['det_order']}, k_ar_diff {sel['johansen']['k_ar_diff']}, 95%): confirmatory report only; beta_J normalised with coefficient +1 on log Y; "
         f"consistent if |beta_J - beta_OLS|/|beta_OLS| <= {sel['johansen']['beta_consistency_tolerance']}.",
         "- Spread ADF/KPSS use ordinary critical values and are descriptive, not valid Engle-Granger inference; they never gate anything.\n",
         "## Reconciliation against the approved baseline\n", _md(recon),
         "## Test status counts (success / unavailable / failed)\n", _md(counts)]
    if len(fdr):
        r = (fdr.groupby(["universe", "period"]).agg(pair_window_slots=("pair_id", "size"), spinoff_excluded=("spinoff_excluded", "sum"),
                                                      eg_valid=("p_reason", lambda x: int((x == "tested").sum() + (x == "i1_fail").sum() + (x == "i1_unavailable").sum())),
                                                      i1_fail_or_unavailable=("p_reason", lambda x: int(x.isin(["i1_fail", "i1_unavailable"]).sum())),
                                                      fdr_rejections_selection=("fdr_reject_selection", "sum"),
                                                      fdr_rejections_ungated_descriptive=("fdr_reject_ungated_descriptive", "sum")).reset_index())
        p += ["## BH rejections by universe and period (counts of pair-windows, not selected pairs)\n", _md(r)]
        e = scr[~scr["spinoff_excluded"]]
        cs = e.groupby("universe").agg(tested=("pair_id", "size"), corr_screen_pass=("corr_screen_pass", lambda x: int((x == True).sum())),  # noqa: E712
                                       i1_pair_pass=("i1_status_pair", lambda x: int((x == "pass").sum())),
                                       i1_pair_fail=("i1_status_pair", lambda x: int((x == "fail").sum())),
                                       i1_pair_unavailable=("i1_status_pair", lambda x: int((x == "unavailable").sum()))).reset_index()
        p += ["## Descriptive screens on eligible pair-windows\n", _md(cs)]
        j = res["johansen"]
        if len(j) and "rank0_rejected_95" in j:
            jj = j[j["status"] == "ok"].groupby("universe").agg(johansen_ok=("pair_id", "size"), rank0_rejected_95=("rank0_rejected_95", "sum"),
                                                                 beta_consistent=("beta_consistent", lambda x: int((x == True).sum()))).reset_index()  # noqa: E712
            p += ["## Johansen (confirmatory only)\n", _md(jj)]
        p += ["## Primary vs expanded (per window; descriptive)\n", _md(comp)]
    p += ["## Limitations\n",
          "- Both universes share pair-level test results for pairs in both (identical data), so hedge ratios and p-values agree on common pairs; q-values differ through the denominator.",
          "- Pair p-values need both orderings; a failure in one makes the pair p unavailable (conservative).",
          "- The 504-session formation windows overlap across consecutive windows, so results across windows are not independent.",
          "- Synthetic tests validate code behaviour only and say nothing about the empirical findings above.\n"]
    return "\n".join(p)
