"""r2 cleaning audit trail (detailed same-day records, evidence accounting, classification reasons). Synthetic data only."""
from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from statarb.config import load_config
from statarb.data import clean as cl
from synthetic import make_market


@pytest.fixture()
def cfg():
    c = copy.deepcopy(load_config())
    c["data"]["start_date"] = "2021-01-04"
    c["data"]["end_date"] = "2021-12-31"
    c["data"]["calendar_reference"] = "SPY"
    return c


def raw_panel():
    return {"SPY": make_market(seed=1, dividends={100: 1.0}, ex_day_move=0.01).frame,
            "IVV": make_market(seed=2, dividends={100: 1.0}, ex_day_move=0.01).frame,
            "XOM": make_market(seed=3, dividends={20: 0.5, 50: 0.5, 80: 0.5, 120: 0.5, 180: 0.5},
                               splits={120: 2.0}, ex_day_move=0.01).frame,
            "^VIX": make_market(seed=9).frame.assign(close=15.0)}


def test_r1_default_has_no_r2_fields_or_tables_and_equals_explicit_r1(cfg, tmp_path):
    a = cl.clean_panel(raw_panel(), [], cfg)
    b = cl.clean_panel(raw_panel(), [], cfg, classifier_revision="r1")
    for col in ("dividend_units_assessment_reason", "same_day_dividends_excluded", "same_day_dividends_excluded_detail"):
        assert col not in a.quality.columns
    assert a.evidence_accounting.empty and a.classifier_revision == "r1"
    pd.testing.assert_frame_equal(a.quality, b.quality)
    pd.testing.assert_frame_equal(a.flagged, b.flagged)
    pd.testing.assert_frame_equal(a.dividend_assessment, b.dividend_assessment)
    m = cl.save_processed(a, cfg, tmp_path)
    assert "classifier_revision" not in m and "r2_audit_table" not in m
    assert not (tmp_path / cfg["paths"]["tables_dir"] / "dividend_units_r2_evidence_accounting.csv").exists()


def test_r2_records_dates_amounts_accounting_and_reasons(cfg, tmp_path):
    r1 = cl.clean_panel(raw_panel(), [], cfg)
    r2 = cl.clean_panel(raw_panel(), [], cfg, classifier_revision="r2")
    q = r2.quality.set_index("ticker")
    x = q.loc["XOM"]
    assert x["same_day_dividends_excluded"] == 1
    assert "dividend=" in x["same_day_dividends_excluded_detail"] and "split_ratio=2" in x["same_day_dividends_excluded_detail"]
    assert x["n_insufficient_segments"] == 1                                   # 3 dividends remain before the split after exclusion (< min 4)
    assert x["dividend_units_assessment_reason"] == "no_testable_segment" and x["dividend_units_assessment"] == "unverified_insufficient_evidence"
    assert "insufficient_evidence" in set(r2.evidence_accounting["status"])
    assert (r2.flagged["kind"] == "dividend_units_insufficient_segments").sum() == 1
    # class itself is r1's classify_ticker applied to r2 evidence
    assert x["dividend_units_assessment"] in {"unverified_insufficient_evidence", "verified_scaled", "verified_unscaled_reconstructable",
                                              "inconsistent_unreconstructable", "no_dividends_in_adjusted_history"}
    # tickers without splits carry reasons too, with zero exclusions
    assert q.loc["SPY"]["same_day_dividends_excluded"] == 0 and q.loc["SPY"]["dividend_units_assessment_reason"] == "no_split_entries"
    acc = r2.evidence_accounting
    assert set(acc["status"]) >= {"excluded_same_day"} and (acc["ticker"] == "XOM").all()
    ex = acc[acc["status"] == "excluded_same_day"].iloc[0]
    assert pd.Timestamp(ex["date_or_segment_start"]) == r2.dividends.index[120]
    fl = r2.flagged
    assert (fl["kind"] == "same_day_dividend_excluded").sum() == 1
    assert fl[fl["kind"] == "same_day_dividend_excluded"]["value"].iloc[0] == pytest.approx(r2.dividends["XOM"].iloc[120])
    # r2 changes nothing outside the audit fields for unaffected tickers
    for t in ("SPY", "IVV"):
        pd.testing.assert_series_equal(r1.signal_adj_close[t], r2.signal_adj_close[t])
    m = cl.save_processed(r2, cfg, tmp_path)
    tbl = tmp_path / cfg["paths"]["tables_dir"] / "dividend_units_r2_evidence_accounting.csv"
    assert tbl.exists() and m["classifier_revision"] == "r2" and m["r2_audit_table"]["sha256"]
    assert json.loads((tmp_path / cfg["paths"]["processed_dir"] / "processed_manifest.json").read_text())["classifier_revision"] == "r2"


def test_r2_reason_distinguishes_insufficient_from_contradictory(cfg):
    from statarb.data import dividend_units_r2 as d2
    assert d2.classification_reason([], 1, 3, 1)[1] == "no_testable_segment"
    assert d2.classification_reason(["scaled", "unscaled"], 2, 9, 0)[1] == "contradictory_evidence"


# ------------------------------------------------------------------ hardening additions
def panel_with(xom):
    p = raw_panel()
    p["XOM"] = xom
    return p


def test_r1_and_r2_agree_on_everything_except_audit_fields_when_no_same_day_event(cfg):
    xom = make_market(seed=3, dividends={20: 0.5, 50: 0.5, 80: 0.5, 100: 0.5, 140: 0.5, 180: 0.5}, splits={120: 2.0}, ex_day_move=0.01).frame
    a = cl.clean_panel(panel_with(xom), [], cfg)
    b = cl.clean_panel(panel_with(xom), [], cfg, classifier_revision="r2")
    for attr in ("adj_close", "close", "dividends", "splits", "volume", "filled_mask", "signal_adj_close", "traded_close",
                 "traded_reliability", "traded_rel_error", "dividend_assessment", "dividend_scale", "corporate_events", "exclusions"):
        pd.testing.assert_frame_equal(getattr(a, attr), getattr(b, attr), obj=attr)
    extra = set(b.quality.columns) - set(a.quality.columns)
    assert extra >= {"dividend_units_assessment_reason", "same_day_dividends_excluded", "same_day_dividends_excluded_detail"}
    pd.testing.assert_frame_equal(a.quality, b.quality[a.quality.columns])         # every r1 column identical
    assert (b.quality["same_day_dividends_excluded"].fillna(0) == 0).all()
    assert set(b.flagged["kind"]) - set(a.flagged["kind"]) <= {"fractional_ratio_event_unresolved", "dividend_units_insufficient_segments"}


def test_two_same_day_events_are_recorded_individually(cfg):
    xom = make_market(seed=3, dividends={20: 0.5, 50: 0.5, 80: 0.5, 110: 0.5, 120: 0.25, 160: 0.5, 200: 0.75},
                      splits={120: 2.0, 200: 2.0}, ex_day_move=0.01).frame
    r = cl.clean_panel(panel_with(xom), [], cfg, classifier_revision="r2")
    q = r.quality.set_index("ticker").loc["XOM"]
    assert q["same_day_dividends_excluded"] == 2
    parts = q["same_day_dividends_excluded_detail"].split(";")
    assert len(parts) == 2 and all(p.count(":") == 2 and "dividend=" in p and "split_ratio=2" in p for p in parts)
    fl = r.flagged[r.flagged["kind"] == "same_day_dividend_excluded"]
    assert len(fl) == 2 and set(fl["date"]) == {r.dividends.index[120], r.dividends.index[200]}
    acc = r.evidence_accounting
    assert (acc["status"] == "excluded_same_day").sum() == 2


def test_fractional_split_is_not_silently_misclassified_it_is_listed_as_unresolved(cfg):
    xom = make_market(seed=3, dividends={20: 0.5, 50: 0.5, 80: 0.5, 100: 0.5, 160: 0.5}, splits={120: 1.5}, ex_day_move=0.01).frame
    a = cl.clean_panel(panel_with(xom), [], cfg)
    b = cl.clean_panel(panel_with(xom), [], cfg, classifier_revision="r2")
    ev = b.corporate_events.query("ticker == 'XOM'")
    assert list(ev["kind"]) == ["spinoff_like"]                         # frozen conservative rule is kept ...
    q = b.quality.set_index("ticker").loc["XOM"]
    assert "ratio=1.5" in q["unresolved_fractional_ratio_events"]       # ... and the ambiguity is reported, not hidden
    assert (b.flagged["kind"] == "fractional_ratio_event_unresolved").sum() == 1
    assert (b.evidence_accounting["status"] == "fractional_ratio_unresolved").sum() == 1
    assert "unresolved_fractional_ratio_events" not in a.quality.columns
    assert a.quality.set_index("ticker").loc["XOM", "dividend_units_assessment"] == q["dividend_units_assessment"]   # class not altered


def test_first_pass_report_has_event_detail_even_if_the_ticker_is_later_excluded(cfg):
    m = make_market(seed=3, dividends={20: 0.5, 50: 0.5, 80: 0.5, 120: 0.5}, splits={120: 2.0}, ex_day_move=0.01).frame
    cal = pd.DatetimeIndex(m.index)
    r = cl.process_ticker("XOM", m, cal, cfg, classifier_revision="r2")
    assert r.report["same_day_dividends_excluded"] == 1 and "split_ratio=2" in r.report["same_day_dividends_excluded_detail"]
    r1 = cl.process_ticker("XOM", m, cal, cfg)
    assert "same_day_dividends_excluded" not in r1.report


def test_insufficient_segment_reported_with_counts_in_accounting(cfg):
    xom = make_market(seed=3, dividends={20: 0.5, 50: 0.5, 120: 0.5, 180: 0.5}, splits={120: 2.0}, ex_day_move=0.01).frame
    r = cl.clean_panel(panel_with(xom), [], cfg, classifier_revision="r2")
    acc = r.evidence_accounting.query("kind == 'segment' and status == 'insufficient_evidence'")
    assert len(acc) == 1 and acc["n_dividends"].iloc[0] == 2 and "min_dividends" in acc["detail"].iloc[0]
    q = r.quality.set_index("ticker").loc["XOM"]
    assert q["n_insufficient_segments"] == 1 and q["dividend_units_assessment"] == "unverified_insufficient_evidence"
