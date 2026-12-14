"""Stricter dividend-unit assessment and the unverified-ticker sensitivity (synthetic data only)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from statarb.config import ConfigError, load_config, validate_config
from statarb.data import clean as cl
from statarb.data import corporate_actions as ca
from statarb.data import dividend_units as du
from statarb.selection import sensitivity as sens
from statarb.selection import windows as wf
from synthetic import make_market

P = du.DEFAULTS
IDX = pd.bdate_range("2012-01-02", periods=2000)
EV = 1000


def series(mode: str, k: float = 3.0, amounts=(0.38, 0.40, 0.42, 0.44, 0.46), seed=1, ev=EV, post_scale=1.0):
    """Dividends and splits. ``mode``: scaled (stored in adjusted units), unscaled (stored in traded units)."""
    rng = np.random.default_rng(seed)
    div, spl = pd.Series(0.0, IDX), pd.Series(0.0, IDX)
    spl.iloc[ev] = k
    pay = np.arange(20, len(IDX), 63)
    actual = rng.choice(amounts, len(pay))                       # traded-unit amounts before the event
    for d, a in zip(pay, actual):
        if d < ev:
            div.iloc[d] = a / k if mode == "scaled" else a
        else:
            div.iloc[d] = round(a / k, 2) * post_scale           # post-event dividends are in actual units
    close = pd.Series(30.0 * np.exp(np.cumsum(np.random.default_rng(seed + 9).normal(0, 0.01, len(IDX)))), IDX)
    return close, div, spl


# ------------------------------------------------------------------ M1
def test_round_amount_test_calls_scaled_unscaled_and_refuses_when_unclear():
    _, d, s = series("scaled")
    pre = d.iloc[:EV][d.iloc[:EV] > 0].to_numpy()
    r = du.round_amount_test(pre, 3.0, P)
    assert r["verdict"] == "scaled" and r["strong"]
    _, d, s = series("unscaled", k=1.324)                       # spin-off-like factor: x1.324 destroys roundness
    pre = d.iloc[:EV][d.iloc[:EV] > 0].to_numpy()
    assert du.round_amount_test(pre, 1.324, P)["verdict"] == "unscaled"
    # integer factor: unscaled cent amounts times 3 are still round cents, so M1 CANNOT verify "unscaled" (documented limit)
    _, d3, _ = series("unscaled", k=3.0)
    assert du.round_amount_test(d3.iloc[:EV][d3.iloc[:EV] > 0].to_numpy(), 3.0, P)["verdict"] == "ambiguous"
    rng = np.random.default_rng(3)
    junk = rng.uniform(0.1, 0.5, 30)                             # ETF-like non-round payouts
    r = du.round_amount_test(junk, 3.0, P)
    assert r["verdict"] == "ambiguous" and not r["strong"]


def test_round_amount_test_is_ambiguous_when_both_hypotheses_look_round():
    d = np.round(np.random.default_rng(2).uniform(0.2, 0.6, 30), 1) * 1.0   # x2 of a 0.1 grid is still round
    assert du.round_amount_test(d, 2.0, P)["verdict"] == "ambiguous"


# ------------------------------------------------------------------ M2
def test_continuity_distinguishes_scaled_from_unscaled_across_a_genuine_split():
    for mode, want in (("scaled", "scaled"), ("unscaled", "unscaled")):
        _, d, s = series(mode)
        assert du.continuity_test(d, IDX[EV], 3.0, P)["verdict"] == want


def test_continuity_not_applicable_for_small_ratios_and_short_history():
    _, d, s = series("scaled", k=1.3)
    assert du.continuity_test(d, IDX[EV], 1.3, P)["verdict"] == "not_applicable"
    _, d, s = series("scaled", ev=1990)
    assert du.continuity_test(d, IDX[1990], 3.0, P)["verdict"] == "not_applicable"
    _, d, s = series("scaled", ev=100)
    assert du.continuity_test(d, IDX[100], 3.0, P)["verdict"] == "not_applicable"


def test_continuity_is_never_scored_at_a_spinoff():
    # ratio 2.084 (an ABT-like spin-off) with a dividend that was halved at the event: must NOT look like a unit error
    close, d, s = series("scaled", k=2.0842, post_scale=0.5)
    a = du.assess_ticker("X", close, d, s, None, {**P, "integer_ratio_tolerance": 1e-4})
    assert (a["m2_verdict"] == "not_applicable").all()


# ------------------------------------------------------------------ combination rules
def test_segment_call_scoring_and_m3_does_not_score():
    strong = {"verdict": "scaled", "strong": True}
    weak = {"verdict": "scaled", "strong": False}
    na = {"verdict": "not_applicable"}
    assert du.segment_call(strong, na)[0] == "scaled"
    assert du.segment_call(weak, na)[0] == "insufficient"                      # a single weak vote is not enough
    assert du.segment_call(weak, {"verdict": "scaled"})[0] == "scaled"          # two concordant methods are
    assert du.segment_call(strong, {"verdict": "unscaled"})[0] == "conflict"
    assert du.segment_call({"verdict": "ambiguous", "strong": False}, na)[0] == "insufficient"
    # an M3 unscaled lean, however strong, cannot create a conflict or a verification
    assert du.segment_call(strong, na, {"verdict": "unscaled"})[0] == "scaled"
    assert du.segment_call({"verdict": "ambiguous", "strong": False}, na, {"verdict": "unscaled"})[0] == "insufficient"


@pytest.mark.parametrize("calls,n_ev,n_div,want", [
    ([], 0, 0, du.NO_ADJUSTMENT),
    ([], 1, 0, du.NO_DIVIDENDS),
    ([], 1, 5, du.UNVERIFIED),
    (["scaled"], 1, 20, du.VERIFIED_SCALED),
    (["scaled", "scaled"], 2, 20, du.VERIFIED_SCALED),
    (["unscaled"], 1, 20, du.VERIFIED_UNSCALED),
    (["scaled", "insufficient"], 2, 20, du.UNVERIFIED),                          # partial evidence is not verification
    (["insufficient"], 1, 20, du.UNVERIFIED),
    (["scaled", "unscaled"], 2, 20, du.INCONSISTENT),
    (["conflict"], 1, 20, du.INCONSISTENT),
])
def test_ticker_classification_never_forces_ambiguity(calls, n_ev, n_div, want):
    assert du.classify_ticker(calls, n_ev, n_div) == want


def test_assess_ticker_end_to_end():
    for mode, k, want in (("scaled", 3.0, du.VERIFIED_SCALED), ("unscaled", 1.324, du.VERIFIED_UNSCALED)):
        close, d, s = series(mode, k=k)
        a = du.assess_ticker("X", close, d, s, None, P)
        assert du.classify_ticker(list(a["segment_call"]), 1, 10) == want
    close, d, s = series("scaled", amounts=tuple(np.round(np.linspace(0.3011, 0.5093, 25), 4)))   # non-round payouts
    a = du.assess_ticker("X", close, d, s, None, P)
    assert du.classify_ticker(list(a["segment_call"]), 1, 10) == du.UNVERIFIED


def test_contradictory_evidence_is_inconsistent_not_forced():
    # dividends round only after x3 (M1: scaled, strong) but the annual total falls to a third at the split (M2: unscaled)
    close, d, s = series("scaled", k=3.0, post_scale=1 / 3)
    a = du.assess_ticker("X", close, d, s, None, P)
    row = a.iloc[0]
    assert row["m1_verdict"] == "scaled" and row["m2_verdict"] == "unscaled" and row["segment_call"] == "conflict"
    assert du.classify_ticker(list(a["segment_call"]), 1, 10) == du.INCONSISTENT


# ------------------------------------------------------------------ pipeline
def _cfg():
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(start_date="2021-01-04", end_date="2021-12-31", calendar_reference="SPY")
    return cfg


def _frames(extra=None):
    f = {"SPY": make_market(seed=1, dividends={100: 1.0}, ex_day_move=0.01).frame,
         "IVV": make_market(seed=2, dividends={100: 1.0}, ex_day_move=0.01).frame}
    f.update(extra or {})
    return f


def test_pipeline_records_strict_class_keeps_first_pass_flags_and_yahoo_data():
    cfg = _cfg()
    rng = np.random.default_rng(4)
    base = make_market(seed=3, dividends={60: 0.5}, ex_day_move=0.01).frame
    idx = base.index
    x = base.copy()
    spl = pd.Series(0.0, idx)
    spl.iloc[230] = 2.0
    div = pd.Series(0.0, idx)
    div.iloc[[10, 63, 126, 189]] = rng.uniform(0.31, 0.49, 4)           # non-round: cannot be verified
    x["stock_splits"], x["dividends"] = spl, div
    traded = x["close"].copy()
    traded.iloc[230:] = traded.iloc[230:] / 2.0                          # the real price halves; Close stays continuous
    x["close"] = traded / ca.cumulative_factor(idx, spl)
    x["adj_close"] = ca.rebuilt_adj_close(x["close"], div, spl, scale_dividends=False)
    res = cl.clean_panel(_frames({"XOM": x}), [], cfg)
    q = res.quality.set_index("ticker")
    assert q.loc["XOM", "dividend_units_assessment"] == du.UNVERIFIED
    assert q.loc["XOM", "dividend_units_status"] in ("unverified", "untested_few_dividends", "indeterminate")  # first pass preserved
    assert q.loc["XOM", "signal_source"] == "yahoo_adj_close"                                              # never rebuilt on ambiguity
    kinds = set(res.flagged.loc[res.flagged["ticker"] == "XOM", "kind"])
    assert "dividend_units_strict_unverified" in kinds
    pd.testing.assert_series_equal(res.adj_close["XOM"], x["adj_close"], check_freq=False, check_names=False)
    assert q.loc["SPY", "dividend_units_assessment"] == du.NO_ADJUSTMENT


def _long_t_like(n=1000, ev=800, f=1.324):
    """T-like ticker with enough dividends (>= 12 before the event) for the strict binomial test."""
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(start_date="2015-01-05", end_date="2018-12-31", calendar_reference="SPY")
    mk = lambda seed, **kw: make_market(n=n, start="2015-01-05", seed=seed, ex_day_move=0.01, **kw).frame
    base = mk(3)
    idx = base.index
    rng = np.random.default_rng(2)
    traded = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.008, n))), idx)
    traded.iloc[ev:] = traded.iloc[ev:] / f
    spl = pd.Series(0.0, idx)
    spl.iloc[ev] = f
    close = traded / ca.cumulative_factor(idx, spl)
    actual = pd.Series(0.0, idx)
    pos = np.arange(10, ev, 63)
    actual.iloc[pos] = rng.choice([0.41, 0.42, 0.44], len(pos))
    x = base.copy()
    x["close"], x["stock_splits"], x["dividends"] = close, spl, actual
    x["open"], x["high"], x["low"] = close, close * 1.001, close * 0.999
    x["adj_close"] = ca.rebuilt_adj_close(close, actual, spl, scale_dividends=False)
    return cfg, {"SPY": mk(1, dividends={100: 1.0}), "IVV": mk(2, dividends={100: 1.0}), "T": x}


def test_t_like_ticker_is_verified_unscaled_with_both_series_kept():
    cfg, frames = _long_t_like()
    res = cl.clean_panel(frames, [], cfg)
    q = res.quality.set_index("ticker")
    assert q.loc["T", "dividend_units_assessment"] == du.VERIFIED_UNSCALED
    assert q.loc["T", "signal_source"] == "rebuilt_from_close_and_rescaled_dividends"
    assert not res.adj_close["T"].equals(res.signal_adj_close["T"])      # both available, different, separately labelled
    pd.testing.assert_series_equal(res.adj_close["T"], frames["T"]["adj_close"], check_freq=False, check_names=False)


def test_first_pass_rebuild_without_strict_evidence_is_kept_but_flagged_unverified():
    # only 4 dividends: the first pass rebuilds (approved rule), the strict test cannot verify it and says so
    from test_corporate_actions import _t_like_cfg_and_frames
    cfg, frames, *_ = _t_like_cfg_and_frames()
    res = cl.clean_panel(frames, [], cfg)
    q = res.quality.set_index("ticker")
    assert q.loc["T", "dividend_units_status"] == "unscaled_rebuilt"
    assert q.loc["T", "dividend_units_assessment"] == du.UNVERIFIED
    assert "dividend_units_strict_unverified" in set(res.flagged.loc[res.flagged["ticker"] == "T", "kind"])


# ------------------------------------------------------------------ config
def test_config_requires_lookback_and_ordered_assessment_thresholds():
    cfg = load_config()
    assert cfg["selection"]["formation_window_convention"] == "lookback"
    c = copy.deepcopy(cfg)
    c["selection"]["formation_window_convention"] = "inside"
    with pytest.raises(ConfigError, match="lookback"):
        validate_config(c)
    c = copy.deepcopy(cfg)
    c["corporate_actions"]["unit_assessment"]["grid_p_strong"] = 0.5
    with pytest.raises(ConfigError, match="grid_p_strong"):
        validate_config(c)


# ------------------------------------------------------------------ sensitivity
CAL = pd.bdate_range("2009-01-02", "2025-12-31")


@pytest.fixture(scope="module")
def sens_setup():
    cfg = load_config()
    rng = np.random.default_rng(0)
    names = ["AAA", "BBB", "CCC", "DDD"]
    common = rng.normal(0, 0.01, len(CAL))
    px = pd.DataFrame({n: 100 * np.exp(np.cumsum(common + rng.normal(0, 0.004, len(CAL)))) for n in names}, index=CAL)
    pairs = pd.DataFrame([{"group": "g", "ticker_a": a, "ticker_b": b} for i, a in enumerate(names) for b in names[i + 1:]])
    w = wf.walk_forward_windows(CAL, cfg, False)
    ev = pd.DataFrame(columns=["ticker", "date", "kind"])
    return cfg, px, pairs, w, ev


def test_excluding_unverified_tickers_removes_exactly_their_pairs(sens_setup):
    cfg, px, pairs, w, ev = sens_setup
    pt = sens.pair_table(w, pairs, ev, px, 0.5, ["DDD"])
    c = sens.compare_universes(pt)
    n_win = int(w["available"].sum())
    t = c["total"].iloc[0]
    assert t["candidate_all"] == 6 * n_win and t["candidate_excl"] == 3 * n_win        # 3 of 6 pairs contain DDD
    assert t["eligible_lost"] == t["eligible_all"] - t["eligible_excl"] == 3 * n_win
    assert (c["per_window"]["screened_excl"] <= c["per_window"]["screened_all"]).all()
    assert c["per_period"]["screened_all"].sum() == t["screened_all"]
    assert set(pt.loc[pt["involves_unverified"], "ticker_b"]) == {"DDD"}


def test_correlation_screen_uses_only_the_formation_window(sens_setup):
    cfg, px, pairs, w, ev = sens_setup
    base = sens.pair_table(w, pairs, ev, px, 0.5, [])
    wid = w[w["available"]].iloc[5]
    future = px.copy()
    future.loc[future.index > wid["formation_end"], "AAA"] *= np.random.default_rng(1).uniform(0.5, 2, int((future.index > wid["formation_end"]).sum()))
    alt = sens.pair_table(w, pairs, ev, future, 0.5, [])
    a = base[base["window_id"] == wid["window_id"]].reset_index(drop=True)
    b = alt[alt["window_id"] == wid["window_id"]].reset_index(drop=True)
    pd.testing.assert_series_equal(a["formation_corr"], b["formation_corr"])         # nothing after formation_end was read


def test_spinoff_rule_and_screen_compose(sens_setup):
    cfg, px, pairs, w, _ = sens_setup
    f0 = w[w["available"]].iloc[5]["formation_start"]
    ev = pd.DataFrame([{"ticker": "AAA", "date": f0 + pd.Timedelta(days=30), "kind": "spinoff_like"}])
    pt = sens.pair_table(w, pairs, ev, px, 0.5, [])
    hit = pt[pt["spinoff_in_formation"]]
    assert not hit["eligible"].any() and not hit["passes_screen"].any()
    assert set(hit["ticker_a"]) | set(hit["ticker_b"]) >= {"AAA"}


def test_unverified_set_uses_included_tickers_and_strict_classes():
    q = pd.DataFrame({"ticker": ["A", "B", "C", "D", "E"], "included": [True, True, True, False, True],
                      "dividend_units_assessment": [du.UNVERIFIED, du.VERIFIED_SCALED, du.INCONSISTENT, du.UNVERIFIED, du.NO_DIVIDENDS]})
    assert sens.unverified_tickers(q) == ["A", "C"]


def test_hypothetical_exposure_is_signed_and_labelled_not_evidence():
    from test_corporate_actions import unit_economy
    e = unit_economy(unscaled=True)
    close = pd.DataFrame({"Z": e["close"]})
    out = sens.hypothetical_exposure(["Z"], close, pd.DataFrame({"Z": e["raw_div"]}), pd.DataFrame({"Z": e["splits"]}))
    assert out.loc[0, "hypothetical_overstatement_bp_per_year"] > 0
    assert 0 < out.loc[0, "share_of_days_before_last_event"] < 1


def test_empty_sensitivity_inputs_do_not_crash(sens_setup):
    cfg, px, pairs, w, ev = sens_setup
    pt = sens.pair_table(w, pairs.iloc[0:0], ev, px, 0.5, [])
    assert sens.compare_universes(pt)["total"].iloc[0]["candidate_all"] == 0
