"""Per-universe, per-window Benjamini-Hochberg accounting (pure Python).

Denominator = ALL gross candidate pairs of that universe in that window (approved). Pairs excluded by the spin-off rule,
pairs whose Engle-Granger test is unavailable, and (for the selection-oriented FDR) pairs failing the I(1) requirement
carry p = 1.0: they stay in the denominator and can never be rejected.
Two q-value sets are reported:
  q_selection             p = 1.0 for spin-off-excluded, EG-unavailable and I(1)-failing / I(1)-unavailable pairs
  q_ungated_descriptive   p = 1.0 only for spin-off-excluded and EG-unavailable pairs (descriptive diagnostic, no decision use)
The universes are never pooled and windows are never pooled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.stats.multiple_testing import bh_qvalues, bh_reject

FDR_COLUMNS = [
    "universe", "window_id", "period", "group", "pair_id", "ticker_y", "ticker_x",
    "n_gross_candidates", "n_spinoff_excluded", "n_eligible", "n_valid_eg_pvalues", "n_unavailable_eg", "bh_denominator",
    "fdr_level", "spinoff_excluded", "i1_status_pair", "eg_p_adjusted", "p_reason",
    "p_fdr_input_selection", "q_selection", "fdr_reject_selection",
    "p_fdr_input_ungated", "q_ungated_descriptive", "fdr_reject_ungated_descriptive"]


def build_fdr_table(pairs: pd.DataFrame, level: float) -> pd.DataFrame:
    """``pairs``: one row per gross candidate with universe, window_id, period, group, pair_id, ticker_y, ticker_x,
    spinoff_excluded (bool), i1_status_pair ('pass'/'fail'/'unavailable'/'not_run'), eg_p_adjusted (float or NaN)."""
    if pairs.empty:
        return pd.DataFrame(columns=FDR_COLUMNS)
    if pairs.duplicated(["universe", "window_id", "pair_id"]).any():
        raise ValueError("duplicate (universe, window, pair) rows: a pair must be one candidate")
    parts = []
    for (_, _), g in pairs.sort_values(["universe", "window_id", "group", "pair_id"]).groupby(["universe", "window_id"], sort=True):
        g = g.copy()
        m = len(g)
        eg = g["eg_p_adjusted"].astype(float).to_numpy()
        spin = g["spinoff_excluded"].astype(bool).to_numpy()
        eg_ok = np.isfinite(eg) & ~spin
        i1 = g["i1_status_pair"].to_numpy()
        reason = np.where(spin, "spinoff_excluded", np.where(~np.isfinite(eg), "eg_unavailable", "tested"))
        p_ung = np.where(eg_ok, eg, 1.0)
        i1_fail = eg_ok & (i1 != "pass")
        p_sel = np.where(i1_fail, 1.0, p_ung)
        reason = np.where(i1_fail, np.where(i1 == "fail", "i1_fail", "i1_unavailable"), reason)
        q_sel, q_ung = bh_qvalues(p_sel, m), bh_qvalues(p_ung, m)
        g["n_gross_candidates"], g["n_spinoff_excluded"] = m, int(spin.sum())
        g["n_eligible"] = m - int(spin.sum())
        g["n_valid_eg_pvalues"] = int(eg_ok.sum())
        g["n_unavailable_eg"] = int((~spin & ~np.isfinite(eg)).sum())
        g["bh_denominator"], g["fdr_level"] = m, level
        g["p_reason"] = reason
        g["p_fdr_input_selection"], g["q_selection"] = p_sel, q_sel
        g["fdr_reject_selection"] = bh_reject(q_sel, level)
        g["p_fdr_input_ungated"], g["q_ungated_descriptive"] = p_ung, q_ung
        g["fdr_reject_ungated_descriptive"] = bh_reject(q_ung, level)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[FDR_COLUMNS]
