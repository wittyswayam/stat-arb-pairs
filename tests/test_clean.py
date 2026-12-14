"""Tests for loading, validation, cleaning and alignment (synthetic raw files only)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from statarb.config import load_config
from statarb.data import clean as cl
from statarb.data import download as dl
from synthetic import make_market, to_raw_yahoo_columns


@pytest.fixture()
def cfg():
    c = load_config()
    c = copy.deepcopy(c)
    c["data"]["start_date"] = "2021-01-04"
    c["data"]["end_date"] = "2021-12-31"
    c["data"]["calendar_reference"] = "SPY"
    return c


def raw_of(**kw):
    kw.setdefault("ex_day_move", 0.01)
    return cl_frame(make_market(**kw).frame)


def cl_frame(f):
    return f.copy()


def panel(cfg, **overrides):
    """SPY plus a few universe tickers, all clean, as normalised raw frames."""
    base = {"SPY": make_market(seed=1, dividends={100: 1.0}, ex_day_move=0.01).frame,
            "IVV": make_market(seed=2, dividends={100: 1.0}, ex_day_move=0.01).frame,
            "XOM": make_market(seed=3, dividends={60: 0.5, 160: 0.5}, ex_day_move=0.01).frame}
    base.update(overrides)
    return base


# ---------------- loading ----------------
def test_load_raw_frame_normalises_columns_and_keeps_values(tmp_path):
    f = make_market(dividends={50: 1.0}).frame
    raw = to_raw_yahoo_columns(f)
    p = tmp_path / "SPY.csv"
    raw.to_csv(p, date_format="%Y-%m-%d")
    back = cl.load_raw_frame(p)
    assert list(back.columns) == cl.NORMALISED
    pd.testing.assert_series_equal(back["close"], f["close"], check_freq=False, check_names=False)


def test_load_raw_frame_rejects_missing_required_and_duplicates(tmp_path):
    f = to_raw_yahoo_columns(make_market().frame)
    f.drop(columns=["Adj Close"]).to_csv(tmp_path / "a.csv", date_format="%Y-%m-%d")
    with pytest.raises(cl.DataError, match="required"):
        cl.load_raw_frame(tmp_path / "a.csv")
    pd.concat([f, f.iloc[[0]]]).to_csv(tmp_path / "b.csv", date_format="%Y-%m-%d")
    with pytest.raises(cl.DataError, match="duplicate"):
        cl.load_raw_frame(tmp_path / "b.csv")


def test_manifest_integrity_detects_tampering(tmp_path):
    c = load_config()
    dl.download_all(c, tmp_path, tickers=["SPY", "XOM"], fetcher=lambda *a: to_raw_yahoo_columns(make_market().frame),
                    sleep=lambda s: None)
    raw_dir = cl.raw_dir_for(c, tmp_path)
    ok = cl.verify_raw_integrity(raw_dir)
    assert ok.hash_ok.all()
    (raw_dir / "XOM.csv").write_text((raw_dir / "XOM.csv").read_text() + "\n")
    bad = cl.verify_raw_integrity(raw_dir).set_index("ticker")
    assert bool(bad.loc["SPY", "hash_ok"]) and not bool(bad.loc["XOM", "hash_ok"])


def test_missing_manifest_gives_clear_error(tmp_path):
    with pytest.raises(cl.DataError, match="download_data.py"):
        cl.load_raw_manifest(tmp_path)


# ---------------- calendar ----------------
def test_calendar_is_reference_ticker_dates_inside_range(cfg):
    p = panel(cfg)
    cal, info = cl.build_calendar(p, cfg)
    assert cal.equals(p["SPY"].index) and info["weekend_dates"] == 0


def test_calendar_reports_dates_missing_from_reference(cfg):
    p = panel(cfg)
    p["SPY"] = p["SPY"].drop(p["SPY"].index[30])
    _, info = cl.build_calendar(p, cfg)
    assert str(p["IVV"].index[30].date()) in info["dates_missing_from_reference_but_in_most_tickers"]


def test_calendar_needs_reference(cfg):
    with pytest.raises(cl.DataError, match="reference"):
        cl.build_calendar({"IVV": make_market().frame}, cfg)


# ---------------- per-ticker ----------------
def run(cfg, frame, ticker="XOM"):
    cal = make_market().frame.index
    return cl.process_ticker(ticker, frame, cal, cfg)


def test_clean_ticker_passes_with_no_flags(cfg):
    r = run(cfg, make_market(dividends={60: 0.5}, ex_day_move=0.01).frame)
    assert r.cleaned is not None and r.exclusion_reasons == []
    assert r.report["adjustment_breaks"] == 0 and r.report["filled_days"] == 0
    assert r.flagged.empty and r.report["n_dividend_events"] == 1


def test_short_gap_is_filled_and_recorded(cfg):
    f = make_market().frame
    f.loc[f.index[50:52], ["close", "adj_close"]] = np.nan          # 2-day gap
    r = run(cfg, f)
    assert r.cleaned is not None and r.report["filled_days"] == 2
    assert r.filled.sum() == 2 and r.filled.iloc[50] and r.filled.iloc[51]
    assert r.cleaned["close"].iloc[50] == f["close"].iloc[49]       # carried forward, not invented
    assert (r.cleaned["volume"].iloc[50:52] == 0).all()             # no fabricated volume


def test_long_gap_excludes_ticker(cfg):
    f = make_market().frame
    f.loc[f.index[50:60], ["close", "adj_close"]] = np.nan          # 10-day gap > 3
    r = run(cfg, f)
    assert r.cleaned is None and "gap_longer_than_ffill_limit" in r.exclusion_reasons


def test_too_many_missing_and_insufficient_history(cfg):
    f = make_market().frame
    f.loc[f.index[::10], ["close", "adj_close"]] = np.nan           # 10% missing, single-day gaps
    r = run(cfg, f)
    assert "too_many_missing" in r.exclusion_reasons
    short = make_market().frame.iloc[100:]                          # listed late
    r2 = run(cfg, short)
    assert r2.cleaned is None and "insufficient_history" in r2.exclusion_reasons


def test_no_valid_data(cfg):
    f = make_market().frame
    f[["close", "adj_close"]] = np.nan
    assert run(cfg, f).exclusion_reasons == ["no_valid_data"]


def test_trailing_gap_is_never_filled(cfg):
    f = make_market().frame
    f.loc[f.index[-2:], ["close", "adj_close"]] = np.nan            # delisted-like tail
    f_short_tail = f
    cfg2 = copy.deepcopy(cfg)
    cfg2["data"]["min_history_fraction"] = 0.9
    r = run(cfg2, f_short_tail)
    assert r.cleaned is not None
    assert r.cleaned["close"].iloc[-2:].isna().all() and r.report["filled_days"] == 0


def test_nonpositive_prices_are_treated_as_missing(cfg):
    f = make_market().frame
    f.loc[f.index[70], "close"] = -5.0
    r = run(cfg, f)
    assert r.report["nonpositive_price_rows"] == 1 and r.report["filled_days"] == 1


def test_rows_outside_calendar_are_dropped_and_counted(cfg):
    f = make_market().frame
    fri = f.index[f.index.dayofweek == 4][2]
    extra = f.loc[[fri]].copy()
    extra.index = [fri + pd.Timedelta(days=1)]                       # a Saturday, not in calendar
    extra.index.name = "Date"
    extra["dividends"] = 0.7
    r = run(cfg, pd.concat([f, extra]).sort_index())
    assert r.report["rows_outside_calendar"] == 1 and r.report["events_outside_calendar"] == 1


def test_double_adjusted_split_excludes_ticker(cfg):
    m = make_market(dividends={60: 1.0}, splits={120: 4.0}, ex_day_move=0.01)
    f = m.frame.copy()
    f["close"] = f["close"] / m.split_after
    f["dividends"] = f["dividends"] / m.split_after
    r = run(cfg, f)
    assert r.cleaned is None
    assert "split_adjustment_inconsistent" in r.exclusion_reasons


def test_structural_inconsistency_excludes_ticker(cfg):
    f = make_market(dividends={60: 1.0}, ex_day_move=0.01).frame
    f.loc[f.index[150:], "adj_close"] = f.loc[f.index[150:], "adj_close"] * 1.2   # 18% unexplained step
    r = run(cfg, f)
    assert "structural_price_inconsistency" in r.exclusion_reasons


def test_moderate_adjustment_break_is_flagged_not_excluded(cfg):
    f = make_market(dividends={60: 1.0}, ex_day_move=0.01).frame
    f.loc[f.index[150:], "adj_close"] = f.loc[f.index[150:], "adj_close"] * 1.005  # 50 bp step
    r = run(cfg, f)
    assert r.cleaned is not None and r.report["adjustment_breaks"] == 1
    assert (r.flagged.kind == "adjustment_break_non_event_day").any()


def test_large_return_and_large_dividend_flagged(cfg):
    f = make_market(dividends={60: 8.0}, ex_day_move=0.0).frame     # 8% dividend
    r = run(cfg, f)
    assert r.cleaned is not None and (r.flagged.kind == "large_dividend").any()
    g = make_market().frame
    g.loc[g.index[100:], ["close", "adj_close"]] *= 0.55            # -45% overnight, no event
    r2 = run(cfg, g)
    assert (r2.flagged.kind == "large_return").any()
    assert r2.flagged[r2.flagged.kind == "large_return"].detail.iloc[0] == "unexplained"


def test_ohlc_and_stale_flags(cfg):
    f = make_market().frame
    f.loc[f.index[40], "high"] = f.loc[f.index[40], "close"] * 0.9
    f.loc[f.index[80:90], ["close", "adj_close"]] = float(f["close"].iloc[80])
    r = run(cfg, f)
    assert r.report["ohlc_inconsistent_days"] >= 1 and r.report["max_stale_run"] >= 10
    assert {"ohlc_inconsistent", "stale_prices"} <= set(r.flagged.kind)


def test_convention_is_chosen_per_ticker(cfg):
    r1 = run(cfg, make_market(dividends={60: 2.0, 140: 2.0}, convention="prev_close",
                              daily_vol=0.0, ex_day_move=0.05).frame)
    r2 = run(cfg, make_market(dividends={60: 2.0, 140: 2.0}, convention="ex_close",
                              daily_vol=0.0, ex_day_move=0.05).frame)
    assert r1.report["adjustment_convention"] == "prev_close"
    assert r2.report["adjustment_convention"] == "ex_close"
    assert r1.report["adjustment_breaks"] == 0 and r2.report["adjustment_breaks"] == 0


def test_split_ticker_cleans_through_with_no_findings(cfg):
    m = make_market(dividends={60: 1.0, 180: 1.0}, splits={120: 2.0}, ex_day_move=0.01)
    r = run(cfg, m.frame)
    assert r.cleaned is not None and r.report["n_split_events"] == 1 and r.report["split_findings"] == 0
    assert r.report["adjustment_breaks"] == 0


# ---------------- panel + output ----------------
def build_clean(cfg):
    p = panel(cfg)
    p["^VIX"] = make_market(seed=9).frame.assign(close=lambda x: 15 + x["close"] * 0)
    return cl.clean_panel(p, missing_files=[], cfg=cfg)


def test_universe_tickers_not_supplied_are_reported_missing(cfg):
    res = build_clean(cfg)
    assert set(res.included) == {"SPY", "IVV", "XOM"}
    ex = res.exclusions.set_index("ticker")["reasons"]
    assert (ex == "missing_raw_file").sum() == len(ex) and "JPM" in ex.index
    assert res.quality.set_index("ticker").loc["JPM", "included"] == False  # noqa: E712


def test_wide_tables_share_one_calendar_and_have_no_nan_for_clean_data(cfg):
    res = build_clean(cfg)
    for frame in (res.adj_close, res.close, res.dividends, res.splits, res.volume, res.filled_mask):
        assert frame.index.equals(res.calendar)
    assert not res.adj_close.isna().any().any()
    assert not res.filled_mask.any().any()
    assert res.context["^VIX"].notna().all()


def test_exclusion_of_one_ticker_does_not_alter_others(cfg):
    p = panel(cfg)
    bad = p["XOM"].copy()
    bad.loc[bad.index[50:70], ["close", "adj_close"]] = np.nan
    a = cl.clean_panel(p, [], cfg)
    b = cl.clean_panel({**p, "XOM": bad}, [], cfg)
    assert "XOM" in a.included and "XOM" not in b.included
    pd.testing.assert_series_equal(a.adj_close["IVV"], b.adj_close["IVV"])


def test_save_processed_writes_manifest_and_reloads_identically(cfg, tmp_path):
    res = build_clean(cfg)
    m = cl.save_processed(res, cfg, tmp_path, raw_manifest={"config_fingerprint": "abc", "created_utc": "t"})
    out = tmp_path / cfg["paths"]["processed_dir"]
    back = pd.read_csv(out / "prices_adj_close.csv", index_col="Date", parse_dates=True)
    pd.testing.assert_frame_equal(back, res.adj_close, check_freq=False, check_exact=False, rtol=1e-12)
    disk = json.loads((out / "processed_manifest.json").read_text())
    assert disk["n_included"] == 3 and disk["raw_config_fingerprint"] == "abc"
    assert disk["files"]["prices_adj_close.csv"]["sha256"] == dl.sha256_file(out / "prices_adj_close.csv")
    assert (tmp_path / cfg["paths"]["tables_dir"] / "quality_by_ticker.csv").exists()
    assert m["processing_fingerprint"] == cl.processing_fingerprint(cfg)


def test_processing_fingerprint_changes_with_cleaning_rules(cfg):
    base = cl.processing_fingerprint(cfg)
    c2 = copy.deepcopy(cfg)
    c2["data"]["max_ffill_days"] = 5
    assert cl.processing_fingerprint(c2) != base
