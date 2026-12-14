"""Repair r2: same-day split/dividend boundary, fractional-split overrides, insufficient-evidence accounting.

Synthetic data only. r1 (frozen ``dividend_units.py``) behaviour is asserted as the historical baseline and is NOT claimed
to be correct at the boundary; r2 is opt-in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statarb.data import clean as cl
from statarb.data import corporate_actions as ca
from statarb.data import dividend_units as du
from statarb.data import dividend_units_r2 as r2

IDX = pd.bdate_range("2020-01-01", periods=400)


def mk(div_pos, split_pos, k=3.0, amt=0.40):
    div = pd.Series(0.0, IDX)
    spl = pd.Series(0.0, IDX)
    for p in div_pos:
        div.iloc[p] = amt
    for p, kk in (split_pos if isinstance(split_pos, dict) else {split_pos: k}).items():
        spl.iloc[p] = kk
    close = pd.Series(30.0 + np.cumsum(np.random.default_rng(3).normal(0, 0.1, len(IDX))), IDX)
    return close, div, spl


# ---- 1-3: before / on / after ------------------------------------------------------------------------
def test_dividend_strictly_before_split_gets_the_split_factor_in_both_revisions():
    close, div, spl = mk([10, 40, 70, 100, 130], 200)
    F = ca.cumulative_factor(IDX, spl)
    assert all(F.iloc[p] == 3.0 for p in (10, 40, 70, 100, 130))
    for seg in (du.segments(div, spl), du.segments(r2.evidence_dividends(div, spl), spl)):
        row = seg[seg["factor"] != 1.0].iloc[0]
        assert row["factor"] == 3.0 and len(row["dividend_dates"]) == 5


def test_dividend_on_exact_split_date_r1_uses_pre_split_factor_r2_excludes_it():
    close, div, spl = mk([10, 40, 70, 100, 200], 200)
    assert ca.cumulative_factor(IDX, spl).iloc[200] == 1.0           # cumulative_factor: post-split value
    r1 = du.segments(div, spl)
    r1row = r1[r1["factor"] != 1.0].iloc[0]
    assert r1row["factor"] == 3.0 and IDX[200] in r1row["dividend_dates"]   # documented r1 behaviour (inconsistent at the boundary)
    ex = r2.excluded_same_day(div, spl)
    assert list(ex["date"]) == [IDX[200]] and ex["dividend"].iloc[0] == 0.40 and ex["split_ratio"].iloc[0] == 3.0
    r2row = du.segments(r2.evidence_dividends(div, spl), spl)
    r2row = r2row[r2row["factor"] != 1.0].iloc[0]
    assert IDX[200] not in r2row["dividend_dates"] and len(r2row["dividend_dates"]) == 4


def test_dividend_strictly_after_split_is_not_tested_and_not_excluded():
    close, div, spl = mk([210, 240, 270, 300, 330], 200)
    assert r2.excluded_same_day(div, spl).empty
    assert du.assess_ticker("X", close, div, spl).empty and r2.assess_ticker("X", close, div, spl).empty


# ---- 4: multiple splits ------------------------------------------------------------------------------
def test_multiple_splits_factors_and_same_day_on_second_split_only():
    close, div, spl = mk([10, 30, 50, 70, 150, 200, 260, 280, 300, 320], {100: 2.0, 200: 3.0})
    F = ca.cumulative_factor(IDX, spl)
    assert F.iloc[10] == 6.0 and F.iloc[150] == 3.0 and F.iloc[260] == 1.0
    ex = r2.excluded_same_day(div, spl)
    assert list(ex["date"]) == [IDX[200]]
    seg = du.segments(r2.evidence_dividends(div, spl), spl)
    f = {float(x) for x in seg["factor"]}
    assert f == {6.0, 3.0, 1.0}
    d3 = seg[seg["factor"] == 3.0].iloc[0]["dividend_dates"]
    assert IDX[200] not in d3 and IDX[150] in d3


# ---- 5: multiple dividends around a split ------------------------------------------------------------
def test_dividends_day_before_on_and_after_only_the_split_date_one_is_excluded():
    close, div, spl = mk([196, 199, 200, 201, 204], 200)
    assert list(r2.excluded_same_day(div, spl)["date"]) == [IDX[200]]
    ev = r2.evidence_dividends(div, spl)
    assert ev.iloc[199] == 0.40 and ev.iloc[201] == 0.40 and ev.iloc[200] == 0.0
    assert (ev.drop(IDX[200]) == div.drop(IDX[200])).all()           # every other value untouched


# ---- 6: segment falls below the minimum after exclusion ----------------------------------------------
def test_segment_drops_below_min_after_exclusion_is_insufficient_not_evidence():
    close, div, spl = mk([10, 40, 70, 200], 200)                      # 4 dividends incl. the split-date one
    assert len(du.assess_ticker("X", close, div, spl)) == 1           # r1 counts the ambiguous one
    assert r2.assess_ticker("X", close, div, spl).empty               # r2: 3 < min_dividends(4)
    acc = r2.evidence_accounting("X", div, spl)
    assert set(acc["status"]) == {"excluded_same_day", "insufficient_evidence"}
    seg = acc[acc["kind"] == "segment"].iloc[0]
    assert seg["n_dividends"] == 3 and seg["n_excluded_same_day"] == 1


# ---- 7: insufficient evidence overall ----------------------------------------------------------------
def test_ticker_with_insufficient_evidence_is_unverified_with_distinct_reason():
    close, div, spl = mk([10, 40], 200)
    seg = r2.assess_ticker("X", close, div, spl)
    assert seg.empty
    cls, reason = r2.classification_reason(list(seg["segment_call"]), 1, 2, n_insufficient_segments=1)
    assert cls == du.UNVERIFIED and reason == "no_testable_segment"
    cls, reason = r2.classification_reason(["scaled", "unscaled"], 2, 9, 0)
    assert cls == du.INCONSISTENT and reason == "contradictory_evidence"
    cls, reason = r2.classification_reason(["scaled"], 2, 9, 1)         # r1 class unchanged; the reason exposes the gap
    assert cls == du.VERIFIED_SCALED and reason == "verified_with_insufficient_segments"
    assert r2.classification_reason([], 0, 0, 0) == (du.NO_ADJUSTMENT, "no_split_entries")
    assert r2.classification_reason([], 1, 0, 0) == (du.NO_DIVIDENDS, "no_dividends_in_adjusted_history")


def test_insufficient_segments_are_never_positive_evidence_in_assess_ticker():
    close, div, spl = mk([10, 40, 70], 200)
    assert du.assess_ticker("X", close, div, spl).empty               # r1: no row => no call => UNVERIFIED
    assert du.classify_ticker([], 1, 3) == du.UNVERIFIED


# ---- strict vs first pass consistency ----------------------------------------------------------------
def test_first_pass_scale_check_and_strict_assessment_agree_on_exclusion():
    close, div, spl = mk([10, 40, 70, 100, 200], 200)
    d_r1 = ca.dividend_scale_check(div, spl)
    d_r2 = ca.dividend_scale_check(div, spl, exclude_same_day=True)
    a_r2 = r2.assess_ticker("X", close, div, spl)
    assert d_r1["n_dividends"].iloc[0] == 5                           # default = r1
    assert d_r2["n_dividends"].iloc[0] == 4 and a_r2["n_dividends"].iloc[0] == 4
    assert len(ca.same_day_dividend_dates(div, spl)) == 1


def test_unaffected_observations_give_identical_frames_in_r1_and_r2():
    close, div, spl = mk([10, 40, 70, 100, 130, 160], 200)
    pd.testing.assert_frame_equal(du.assess_ticker("X", close, div, spl), r2.assess_ticker("X", close, div, spl))
    pd.testing.assert_frame_equal(ca.dividend_scale_check(div, spl), ca.dividend_scale_check(div, spl, exclude_same_day=True))


# ---- fractional splits ------------------------------------------------------------------------------
def test_fractional_ratio_default_remains_spinoff_like_and_override_requires_matching_date_and_ratio():
    spl = pd.Series(0.0, IDX)
    spl.iloc[100] = 1.5
    assert ca.classify_events(spl)["kind"].iloc[0] == ca.SPINOFF                       # conservative default kept
    ok = ca.classify_events(spl, known_splits={IDX[100]: 1.5})
    assert ok["kind"].iloc[0] == ca.GENUINE
    assert ca.classify_events(spl, known_splits={IDX[100]: 2.0})["kind"].iloc[0] == ca.SPINOFF     # ratio mismatch: refused
    assert ca.classify_events(spl, known_splits={IDX[101]: 1.5})["kind"].iloc[0] == ca.SPINOFF     # date mismatch: refused
    assert ca.classify_events(spl, known_splits={IDX[100]: "bad"})["kind"].iloc[0] == ca.SPINOFF


def test_integer_ratios_unchanged_by_override_hardening():
    spl = pd.Series(0.0, IDX)
    spl.iloc[50], spl.iloc[100] = 2.0, 0.1
    assert list(ca.classify_events(spl)["kind"]) == [ca.GENUINE, ca.GENUINE]


# ---- cleaning switch --------------------------------------------------------------------------------
def test_classifier_revision_switch_validates_and_defaults_to_r1():
    assert cl._is_r2("r2") and not cl._is_r2("r1")
    with pytest.raises(ValueError):
        cl._is_r2("r3")
    import inspect
    assert inspect.signature(cl.clean_panel).parameters["classifier_revision"].default == "r1"
    assert inspect.signature(cl.process_ticker).parameters["classifier_revision"].default == "r1"
