"""Walk-forward windows and spin-off eligibility of pairs (synthetic calendars and events only)."""
from __future__ import annotations

import pandas as pd
import pytest

from statarb.config import get_universe_tickers, load_config
from statarb.selection import windows as wf

CAL = pd.bdate_range("2009-01-02", "2025-12-31")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def events(*items):
    return pd.DataFrame([{"ticker": t, "date": pd.Timestamp(d), "kind": k} for t, d, k in items],
                        columns=["ticker", "date", "kind"])


def test_candidate_pairs_full_universe_and_restricted(cfg):
    assert len(wf.candidate_pairs(cfg)) == 181
    inc = [t for t in get_universe_tickers(cfg) if t != "VOO"]
    p = wf.candidate_pairs(cfg, inc)
    assert len(p) == 175 and "VOO" not in set(p.ticker_a) | set(p.ticker_b)
    assert (p["ticker_a"] != p["ticker_b"]).all()


@pytest.mark.parametrize("inside", [False, True])
def test_windows_tile_periods_and_use_configured_lengths(cfg, inside):
    w = wf.walk_forward_windows(CAL, cfg, inside)
    fw, tw = cfg["selection"]["formation_window_days"], cfg["selection"]["trading_window_days"]
    for period, g in w.groupby("period"):
        p0, p1 = pd.Timestamp(cfg["periods"][period]["start"]), pd.Timestamp(cfg["periods"][period]["end"])
        assert g["trading_start"].min() >= p0 and g["trading_end"].max() <= p1       # nothing crosses a boundary
        assert (g["n_trading_days"].iloc[:-1] == tw).all() and g["n_trading_days"].iloc[-1] <= tw
        assert (g["trading_start"].iloc[1:].values > g["trading_end"].iloc[:-1].values).all()   # no overlap
    a = w[w["available"]]
    n_form = [len(CAL[(CAL >= f0) & (CAL <= f1)]) for f0, f1 in zip(a["formation_start"], a["formation_end"])]
    assert set(n_form) == {fw}                                                         # exactly 504 sessions
    assert (a["formation_end"] < a["trading_start"]).all()                              # causal
    if inside:
        assert w["available"].all()
        for _, r in w.iterrows():
            assert r["formation_start"] >= pd.Timestamp(cfg["periods"][r["period"]]["start"])


def test_lookback_windows_without_full_history_are_marked_unavailable_not_padded(cfg):
    w = wf.walk_forward_windows(CAL, cfg, False)
    bad = w[~w["available"]]
    assert len(bad) == 2 and bad["formation_start"].isna().all() and (bad["period"] == "train").all()
    assert w[w["available"]]["formation_start"].min() >= CAL[0]


def one_window(cfg):
    w = wf.walk_forward_windows(CAL, cfg, False)
    return w[w["available"]].iloc[[3]].reset_index(drop=True)


def test_pair_excluded_iff_either_ticker_has_spinoff_inside_formation_window_inclusive(cfg):
    w = one_window(cfg)
    f0, f1, t0 = w.loc[0, "formation_start"], w.loc[0, "formation_end"], w.loc[0, "trading_start"]
    pairs = pd.DataFrame([{"group": "g", "ticker_a": "AAA", "ticker_b": "BBB"},
                          {"group": "g", "ticker_a": "CCC", "ticker_b": "DDD"}])
    cases = [
        (f0, False), (f1, False),                                   # inclusive boundaries: excluded
        (CAL[CAL.get_loc(f0) - 1], True), (t0, True),               # day before formation / trading window: eligible
        (CAL[CAL.get_loc(f0) + 200], False),
    ]
    for d, eligible in cases:
        for ticker in ("AAA", "BBB"):                               # either leg
            el = wf.spinoff_eligibility(w, pairs, events((ticker, d, "spinoff_like")))
            e = el.set_index("ticker_a")["eligible"]
            assert bool(e["AAA"]) is eligible and bool(e["CCC"]) is True      # unrelated pair unaffected
    el = wf.spinoff_eligibility(w, pairs, events(("AAA", f0, "spinoff_like")))
    assert el.loc[el.ticker_a == "AAA", "blocking_events"].iloc[0] == f"AAA@{f0.date()}"


def test_genuine_splits_and_other_kinds_never_block(cfg):
    w = one_window(cfg)
    pairs = pd.DataFrame([{"group": "g", "ticker_a": "AAA", "ticker_b": "BBB"}])
    mid = w.loc[0, "formation_start"] + pd.Timedelta(days=200)
    el = wf.spinoff_eligibility(w, pairs, events(("AAA", mid, "genuine_split")))
    assert el["eligible"].all() and not el["spinoff_in_formation"].any()


def test_rule_can_be_switched_off_but_still_reported(cfg):
    w = one_window(cfg)
    pairs = pd.DataFrame([{"group": "g", "ticker_a": "AAA", "ticker_b": "BBB"}])
    d = w.loc[0, "formation_start"] + pd.Timedelta(days=100)
    el = wf.spinoff_eligibility(w, pairs, events(("BBB", d, "spinoff_like")), apply_rule=False)
    assert el["eligible"].all() and el["spinoff_in_formation"].all()


def test_event_in_trading_window_only_leaves_pair_eligible_for_that_window(cfg):
    # windows ENTIRELY before or after an event remain eligible; an event after the formation window does not block it
    w = wf.walk_forward_windows(CAL, cfg, False)
    w = w[w["available"]].iloc[[3, 4]].reset_index(drop=True)
    d = w.loc[0, "trading_start"] + pd.Timedelta(days=30)             # inside window 3's trading span = window 4's formation
    pairs = pd.DataFrame([{"group": "g", "ticker_a": "AAA", "ticker_b": "BBB"}])
    el = wf.spinoff_eligibility(w, pairs, events(("AAA", d, "spinoff_like"))).set_index("window_id")["eligible"]
    assert bool(el[w.loc[0, "window_id"]]) is True and bool(el[w.loc[1, "window_id"]]) is False


def test_summary_counts_are_internally_consistent(cfg):
    w = wf.walk_forward_windows(CAL, cfg, False)
    pairs = pd.DataFrame([{"group": "g", "ticker_a": "AAA", "ticker_b": "BBB"},
                          {"group": "g", "ticker_a": "AAA", "ticker_b": "CCC"},
                          {"group": "g", "ticker_a": "BBB", "ticker_b": "CCC"}])
    ev = events(("AAA", "2014-06-02", "spinoff_like"))
    el = wf.spinoff_eligibility(w, pairs, ev)
    s = wf.summarise_exclusions(el, w)
    tot = s["total"].iloc[0]
    n_win_hit = int(((w["formation_start"] <= "2014-06-02") & (w["formation_end"] >= "2014-06-02")).sum())
    n_av = int(w["available"].sum())
    assert tot["available_windows"] == n_av and tot["unavailable_windows"] == int((~w["available"]).sum()) == 2
    assert tot["pair_windows_excluded"] == 2 * n_win_hit == int((~el["eligible"]).sum())   # AAA is in 2 of 3 pairs
    assert tot["windows_with_exclusions"] == n_win_hit and tot["distinct_pairs_ever_excluded"] == 2
    assert tot["pair_window_slots"] == 3 * n_av
    assert s["per_period"]["pair_windows_excluded"].sum() == tot["pair_windows_excluded"]
    assert s["by_ticker"].set_index("ticker").loc["AAA", "pair_windows_excluded"] == tot["pair_windows_excluded"]


def test_empty_inputs_do_not_crash(cfg):
    w = wf.walk_forward_windows(pd.bdate_range("2012-01-02", periods=10), cfg, False)
    s = wf.summarise_exclusions(wf.spinoff_eligibility(w, wf.candidate_pairs(cfg, []), events()), w)
    assert s["total"].iloc[0]["pair_windows_excluded"] == 0
