"""Phase 3A tests that need no statsmodels: BH / Bonferroni, pair handling, FDR accounting, windows, schemas."""
import numpy as np
import pandas as pd
import pytest

from statarb.config import load_config
from statarb.selection import windows as wf
from statarb.selection.fdr_accounting import FDR_COLUMNS, build_fdr_table
from statarb.selection.pairs import canonical_pair, candidate_pairs
from statarb.stats.multiple_testing import bh_qvalues, bh_reject, bonferroni_two
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config" / "config.yaml")

# Benjamini & Hochberg (1995) worked example, 15 p-values
BH95 = [.0001, .0004, .0019, .0095, .0201, .0278, .0298, .0344, .0459, .3240, .4262, .5719, .6528, .7590, 1.0]
BH95_Q = [.0015, .003, .0095, .035625, .0603, .063857, .063857, .0645, .0765, .486, .581182, .714875, .753231, .813214, 1.0]


def test_bh_known_example():
    q = bh_qvalues(BH95)
    np.testing.assert_allclose(q, BH95_Q, atol=1e-6)
    assert bh_reject(q, 0.05).sum() == 4          # the four smallest, as in the 1995 paper


def test_bh_order_invariant_and_deterministic():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=40)
    perm = rng.permutation(40)
    np.testing.assert_allclose(bh_qvalues(p)[perm], bh_qvalues(p[perm]))
    np.testing.assert_array_equal(bh_qvalues(p), bh_qvalues(p))


def test_bh_full_denominator_changes_q():
    p = [0.001, 0.01, 0.02]
    assert np.allclose(bh_qvalues(p), [0.003, 0.015, 0.02])
    q10 = bh_qvalues(p, m=10)                      # same 3 p-values inside a 10-candidate universe
    assert np.allclose(q10, [0.01, 0.05, 0.0666667], atol=1e-6)
    with pytest.raises(ValueError):
        bh_qvalues(p, m=2)


def test_bh_nan_is_one_and_stays_in_count():
    q = bh_qvalues([0.001, np.nan, 0.5])
    assert q[1] == 1.0 and np.isclose(q[0], 0.003)
    assert np.allclose(bh_qvalues([0.001, np.nan, 0.5]), bh_qvalues([0.001, 1.0, 0.5]))


def test_bonferroni_two():
    assert bonferroni_two(0.01, 0.03) == pytest.approx(0.02)
    assert bonferroni_two(0.6, 0.7) == 1.0
    assert np.isnan(bonferroni_two(0.01, np.nan))


def test_canonical_pair_and_duplicates():
    assert canonical_pair("KO", "PEP") == canonical_pair("PEP", "KO") == ("KO", "PEP")
    with pytest.raises(ValueError):
        canonical_pair("KO", "KO")
    pr = candidate_pairs(CFG, ["PEP", "KO", "PG", "XOM"], "primary")
    assert set(pr["pair_id"]) == {"KO|PEP", "KO|PG", "PEP|PG"}          # XOM is in another group: no cross-group pair
    assert not pr["pair_id"].duplicated().any()


def _fdr_frame(universe, n=6, spin=(), i1fail=(), nan=(), pvals=None):
    pv = pvals or [0.001, 0.002, 0.003, 0.2, 0.5, 0.9][:n]
    rows = []
    for i in range(n):
        rows.append({"universe": universe, "window_id": "train-02", "period": "train", "group": "g", "pair_id": f"A{i}|B{i}",
                     "ticker_y": f"A{i}", "ticker_x": f"B{i}", "spinoff_excluded": i in spin,
                     "i1_status_pair": "not_run" if i in spin else ("fail" if i in i1fail else "pass"),
                     "eg_p_adjusted": np.nan if (i in nan or i in spin) else pv[i]})
    return pd.DataFrame(rows)


def test_fdr_denominator_is_full_gross_count():
    f = build_fdr_table(_fdr_frame("primary", spin=(0,), i1fail=(1,), nan=(2,)), 0.10)
    assert (f["bh_denominator"] == 6).all() and (f["n_gross_candidates"] == 6).all()
    assert f["n_spinoff_excluded"].iloc[0] == 1 and f["n_eligible"].iloc[0] == 5
    assert f["n_unavailable_eg"].iloc[0] == 1 and f["n_valid_eg_pvalues"].iloc[0] == 4
    r = f.set_index("pair_id")
    assert r.loc["A0|B0", "p_fdr_input_selection"] == 1.0 and r.loc["A0|B0", "p_reason"] == "spinoff_excluded"
    assert r.loc["A1|B1", "p_fdr_input_selection"] == 1.0 and r.loc["A1|B1", "p_reason"] == "i1_fail"
    assert r.loc["A1|B1", "p_fdr_input_ungated"] == 0.002           # ungated keeps the EG p-value
    assert r.loc["A2|B2", "p_reason"] == "eg_unavailable" and r.loc["A2|B2", "p_fdr_input_selection"] == 1.0
    assert not r.loc["A0|B0", "fdr_reject_selection"] and not r.loc["A2|B2", "fdr_reject_selection"]
    assert list(f.columns) == FDR_COLUMNS


def test_fdr_universes_corrected_independently():
    small = _fdr_frame("primary", n=3, pvals=[0.02, 0.04, 0.5])
    big = _fdr_frame("expanded", n=6, pvals=[0.02, 0.04, 0.5, 0.6, 0.7, 0.8])
    both = build_fdr_table(pd.concat([small, big]), 0.10)
    alone = build_fdr_table(small, 0.10)
    a = both[both["universe"] == "primary"].sort_values("pair_id").reset_index(drop=True)
    np.testing.assert_allclose(a["q_selection"], alone.sort_values("pair_id")["q_selection"])      # not pooled with expanded
    assert (a["bh_denominator"] == 3).all()
    assert (both[both["universe"] == "expanded"]["bh_denominator"] == 6).all()


def test_fdr_duplicate_rows_rejected_and_empty_schema():
    f = _fdr_frame("primary")
    with pytest.raises(ValueError):
        build_fdr_table(pd.concat([f, f]), 0.1)
    assert list(build_fdr_table(f.iloc[0:0], 0.1).columns) == FDR_COLUMNS


def test_window_boundaries_no_lookahead_no_overlap():
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    w = wf.walk_forward_windows(cal, CFG, formation_within_period=False)
    a = w[w["available"]]
    assert (a["formation_end"] < a["trading_start"]).all()
    fw = CFG["selection"]["formation_window_days"]
    pos = {d: i for i, d in enumerate(cal)}
    assert all(pos[r.formation_end] - pos[r.formation_start] + 1 == fw for r in a.itertuples())
    assert all(pos[r.trading_start] - pos[r.formation_end] == 1 for r in a.itertuples())     # formation ends the session before trading
    assert (w["trading_start"].iloc[1:].to_numpy() > w["trading_end"].iloc[:-1].to_numpy()).all()   # trading windows do not overlap
    assert w.loc[~w["available"], ["formation_start", "formation_end"]].isna().all().all()    # unavailable windows are not shortened


def test_spinoff_exclusion_only_in_windows_containing_event():
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    w = wf.walk_forward_windows(cal, CFG, False)
    pr = pd.DataFrame({"group": ["g", "g"], "ticker_a": ["A", "A"], "ticker_b": ["B", "C"]})
    d = w[w["available"]].iloc[3]["formation_start"] + pd.Timedelta(days=30)
    ev = pd.DataFrame({"ticker": ["B"], "date": [d], "kind": ["spinoff_like"]})
    el = wf.spinoff_eligibility(w, pr, ev, True)
    ex = el[~el["eligible"]]
    assert set(ex["ticker_b"]) == {"B"}                                  # pair A|C never touched
    assert 0 < ex["window_id"].nunique() < w["available"].sum()          # excluded only in the windows that contain the event
    assert el.groupby("ticker_b")["eligible"].sum()["B"] > 0             # not permanently ineligible
