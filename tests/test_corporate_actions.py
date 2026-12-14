"""Spin-offs are not splits: classification, traded-price reconstruction, ledger guard, dividend units.

All data here are synthetic, built from explicit economics (true traded prices first, Yahoo-style
back-adjusted columns derived from them), so results are checked against an independent oracle.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from statarb.config import ConfigError, load_config, validate_config
from statarb.data import clean as cl
from statarb.data import corporate_actions as ca
from statarb.data import reconcile as rc
from synthetic import make_market

IDX = pd.bdate_range("2021-01-04", periods=300)


# ---------------------------------------------------------------- spin-off economy
def spinoff_economy(ex_pos=150, r=0.5, s_ex=40.0, g=0.0, k_decimals=None, seed=0, parent_after=0.0, spun_after=0.0):
    """True traded prices of a parent and of a spun-off security, plus Yahoo-style columns.

    Parent: P[ex] = P[ex-1] * (1 + g) - r * S[ex]  (market move g plus the distributed value).
    Yahoo factor k = P[ex-1] / P[ex] (published rounded to ``k_decimals``), Close = traded / F.
    ``parent_after`` / ``spun_after`` add a drift after the ex-date to make the two securities diverge.
    """
    rng = np.random.default_rng(seed)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(IDX))))
    s = np.full(len(IDX), np.nan)
    s[ex_pos:] = s_ex * np.exp(np.cumsum(rng.normal(0, 0.012, len(IDX) - ex_pos)))
    p[ex_pos] = p[ex_pos - 1] * (1 + g) - r * s[ex_pos]
    for i in range(ex_pos + 1, len(IDX)):
        p[i] = p[i - 1] * np.exp(rng.normal(0, 0.008) + parent_after)
        s[i] = s[i - 1] * np.exp(rng.normal(0, 0.012) + spun_after)
    traded = pd.Series(p, IDX)
    spun = pd.Series(s, IDX)
    k = float(traded.iloc[ex_pos - 1] / traded.iloc[ex_pos])
    if k_decimals is not None:
        k = round(k, k_decimals)
    splits = pd.Series(0.0, IDX)
    splits.iloc[ex_pos] = k
    f = ca.cumulative_factor(IDX, splits)
    close = traded / f
    return dict(traded=traded, spun=spun, close=close, splits=splits, k=k, ex=IDX[ex_pos], r=r, pos=ex_pos)


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("k", [2.0, 3.0, 4.0, 7.0, 10.0, 0.5, 0.25, 0.125, 0.1, 0.333333333, 1 / 3])
def test_integer_ratio_and_reciprocal_are_genuine_splits(k):
    ev = ca.classify_events(pd.Series([k], index=[IDX[5]]))
    assert ev["kind"].iloc[0] == ca.GENUINE and np.isnan(ev["value_fraction"].iloc[0])


@pytest.mark.parametrize("k", [1.324, 2.0842, 1.312, 1.402, 1.196, 1.231, 1.042, 1.0017, 1.061, 1.5])
def test_fractional_factors_are_spinoff_like_never_splits(k):
    # 1.5 (a real 3:2 split) is classified spinoff_like by rule; none exists in this data (documented)
    ev = ca.classify_events(pd.Series([k], index=[IDX[5]]))
    assert ev["kind"].iloc[0] == ca.SPINOFF
    assert ev["value_fraction"].iloc[0] == pytest.approx(1 - 1 / k)


def test_classification_ignores_zero_and_one_and_reports_precision():
    s = pd.Series([0.0, 1.0, 1.324, 0.0, 2.0842], index=IDX[:5])
    ev = ca.classify_events(s)
    assert list(ev["date"]) == [IDX[2], IDX[4]]
    assert list(ev["factor_decimals"]) == [3, 4]
    assert ev["factor_rel_error"].iloc[0] == pytest.approx(0.0005 / 1.324)


# ---------------------------------------------------------------- reconstruction
def test_genuine_splits_reconstruct_the_traded_price_exactly():
    rng = np.random.default_rng(1)
    traded = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), IDX)
    splits = pd.Series(0.0, IDX)
    splits.iloc[100], splits.iloc[200] = 4.0, 0.1
    close = traded / ca.cumulative_factor(IDX, splits)
    ev = ca.classify_events(splits)
    out = ca.reconstruct_traded_close(close, splits, ev)
    assert (out["traded_close"] / traded - 1).abs().max() < 1e-12
    assert (out["rel_error_bound"] == 0).all()
    assert set(out["reliability"][:100]) == {"exact_split_only"}
    assert set(out["reliability"][200:]) == {"as_reported"}


def test_spinoff_reconstruction_is_an_estimate_within_the_precision_bound():
    eco = spinoff_economy(k_decimals=3)
    out = ca.reconstruct_traded_close(eco["close"], eco["splits"], ca.classify_events(eco["splits"]))
    pre = out.iloc[: eco["pos"]]
    # Close was derived with the ROUNDED k (what Yahoo publishes), so Close * F is then exact; the
    # error arises when comparing to prices built from the unrounded economics:
    exact_k = float(eco["traded"].iloc[eco["pos"] - 1] / eco["traded"].iloc[eco["pos"]])
    published_close = eco["traded"] / pd.Series(np.where(IDX < eco["ex"], exact_k, 1.0), IDX)
    rebuilt = published_close * pd.Series(np.where(IDX < eco["ex"], eco["k"], 1.0), IDX)
    rel_err = (rebuilt / eco["traded"] - 1).abs()[: eco["pos"]]
    assert rel_err.max() > 0                                  # genuinely an estimate
    assert (rel_err <= pre["rel_error_bound"] + 1e-12).all()  # but bounded by the factor's precision
    assert set(pre["reliability"]) == {"estimated_spinoff"}
    assert set(out["reliability"][eco["pos"]:]) == {"as_reported"}


# ---------------------------------------------------------------- accounting oracle
def adjusted_unit_error(eco, entry_pos, exit_pos, n_real=100.0):
    """Adjusted-unit ledger P&L (fixed adjusted shares) minus the real-world P&L of a long."""
    close, traded, spun, r = eco["close"], eco["traded"], eco["spun"], eco["r"]
    e, x = IDX[entry_pos], IDX[exit_pos]
    n_adj = n_real * float(traded.loc[e] / close.loc[e])
    ledger = n_adj * float(close.loc[x] - close.loc[e])
    truth = n_real * float(traded.loc[x] - traded.loc[e]) + (n_real * r * float(spun.loc[x]) if exit_pos >= eco["pos"] else 0.0)   # keeps parent AND spun-off shares
    return ledger - truth, truth, ledger


def test_adjusted_unit_ledger_is_wrong_across_a_spinoff_by_distributed_value_times_relative_return():
    eco = spinoff_economy(g=0.0, parent_after=0.002, spun_after=-0.003)
    pos, r = eco["pos"], eco["r"]
    entry, exit_ = pos - 10, pos + 40
    err, truth, ledger = adjusted_unit_error(eco, entry, exit_)
    s_ex = float(eco["spun"].iloc[pos])
    dist_value = 100.0 * r * s_ex                                   # distributed value on 100 real shares
    r_parent = float(eco["traded"].iloc[exit_] / eco["traded"].iloc[pos]) - 1
    r_spun = float(eco["spun"].iloc[exit_] / s_ex) - 1
    # with a zero ex-day market move the factor is exactly the distributed value over the ex price
    assert err == pytest.approx(dist_value * (r_parent - r_spun), rel=1e-9)
    assert abs(err) > 0.01 * abs(truth)                             # material, not rounding noise


def test_short_across_a_spinoff_has_the_mirrored_error():
    # a short owes the parent shares AND the distributed shares: truth and ledger error are both negated
    eco = spinoff_economy(g=0.0, parent_after=0.002, spun_after=-0.003)
    pos = eco["pos"]
    e_long, t_long, _ = adjusted_unit_error(eco, pos - 10, pos + 40, n_real=100.0)
    e_short, t_short, _ = adjusted_unit_error(eco, pos - 10, pos + 40, n_real=-100.0)
    assert e_short == pytest.approx(-e_long) and t_short == pytest.approx(-t_long)
    assert abs(e_short) > 0


def test_no_error_when_no_spinoff_is_crossed():
    eco = spinoff_economy()
    pos = eco["pos"]
    # exit at the close before the ex-date: Close and traded price differ by the constant factor only
    err, _, _ = adjusted_unit_error(eco, pos - 40, pos - 1)
    assert err == pytest.approx(0.0, abs=1e-9)
    # entered at the ex-date close, the spun-off shares are not owned: the parent ledger is exact
    n = 100.0
    truth = n * float(eco["traded"].iloc[pos + 50] - eco["traded"].iloc[pos])
    ledger = n * float(eco["close"].iloc[pos + 50] - eco["close"].iloc[pos])
    assert ledger == pytest.approx(truth, rel=1e-12)


# ---------------------------------------------------------------- guard
@pytest.mark.parametrize("entry_off,exit_off,crosses", [
    (-1, 0, True),     # held at the close before the ex-date, exit ON the ex-date: exposed to the event
    (-10, 20, True),
    (0, 20, False),    # entered at the ex-date close: no exposure
    (-30, -1, False),  # exited at the close before
    (3, 9, False),
])
def test_guard_uses_the_entitlement_window(entry_off, exit_off, crosses):
    eco = spinoff_economy()
    pos = eco["pos"]
    close = eco["close"]
    div = pd.Series(0.0, IDX)
    call = lambda: rc.ledger_position_pnl(close, div, 10.0, IDX[pos + entry_off], IDX[pos + exit_off], spinoff_dates=[eco["ex"]])
    if crosses:
        with pytest.raises(ca.SpinoffCrossingError, match="not computable"):
            call()
    else:
        assert call().shares == 10.0
    assert ca.crosses_spinoff(IDX[pos + entry_off], IDX[pos + exit_off], [eco["ex"]]) is crosses


def test_guard_covers_shorts_and_reconcile_position_and_is_optional():
    eco = spinoff_economy()
    close, div = eco["close"], pd.Series(0.0, IDX)
    adj = close.copy()
    pos = eco["pos"]
    for shares in (50.0, -50.0):
        with pytest.raises(ca.SpinoffCrossingError):
            rc.reconcile_position(close, div, adj, shares, IDX[pos - 5], IDX[pos + 5], spinoff_dates=[eco["ex"]])
    # without ex-dates supplied the old behaviour is unchanged (existing callers keep working)
    assert rc.ledger_position_pnl(close, div, 10.0, IDX[pos - 5], IDX[pos + 5]).shares == 10.0


def test_trading_masks_flatten_and_blackout():
    m = ca.spinoff_trading_masks(IDX, [IDX[100]], flatten_lead_days=1, entry_blackout_days=5)
    assert list(IDX[m["must_be_flat"]]) == [IDX[99]]
    assert list(IDX[m["no_entry"]]) == list(IDX[95:100])
    assert not m["no_entry"].loc[IDX[100]]               # entry at the ex-date close is allowed
    m2 = ca.spinoff_trading_masks(IDX, [IDX[100]], flatten_lead_days=3, entry_blackout_days=3)
    assert list(IDX[m2["must_be_flat"]]) == list(IDX[97:100])


def test_a_policy_compliant_position_never_trips_the_guard():
    m = ca.spinoff_trading_masks(IDX, [IDX[100]], 1, 5)
    close, div = pd.Series(100.0, IDX), pd.Series(0.0, IDX)
    # long exits at close 99 (flat required there) and a new one opens at 100 (not blocked)
    rc.ledger_position_pnl(close, div, 1.0, IDX[80], IDX[99], [IDX[100]])
    rc.ledger_position_pnl(close, div, 1.0, IDX[100], IDX[130], [IDX[100]])
    assert m["must_be_flat"].loc[IDX[99]] and not m["no_entry"].loc[IDX[100]]


# ---------------------------------------------------------------- dividend units
def dividend_series(scaled: bool, f: float = 1.324, n: int = 24, seed=3, amounts=(0.33, 0.35, 0.41, 0.42, 0.44, 0.46, 0.48, 0.50)):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n * 63)
    splits = pd.Series(0.0, idx)
    splits.iloc[-5] = f                                     # event near the end: all dividends have F = f
    div = pd.Series(0.0, idx)
    actual = rng.choice(amounts, n)
    div.iloc[np.arange(n) * 63 + 10] = actual / f if scaled else actual
    return div, splits


def test_scaled_dividends_are_consistent_and_unscaled_are_flagged():
    d_ok, s_ok = dividend_series(scaled=True)
    d_bad, s_bad = dividend_series(scaled=False)
    ok, bad = ca.dividend_scale_check(d_ok, s_ok), ca.dividend_scale_check(d_bad, s_bad)
    assert ca.dividend_scale_summary(ok) == "scaled_consistent"
    assert ca.dividend_scale_summary(bad) == "unscaled_inconsistent"


def test_dividend_check_is_indeterminate_or_untested_when_it_cannot_decide():
    d, s = dividend_series(scaled=False, f=2.0)             # x2 keeps cents round: both look round
    assert ca.dividend_scale_summary(ca.dividend_scale_check(d, s)) == "indeterminate"
    d3, s3 = dividend_series(scaled=True, n=3)
    assert ca.dividend_scale_summary(ca.dividend_scale_check(d3, s3)) == "not_tested"
    assert ca.dividend_scale_summary(ca.dividend_scale_check(pd.Series(0.0, IDX), pd.Series(0.0, IDX))) == "not_tested"


def test_rebuilt_total_return_matches_the_traded_price_total_return():
    # true economics: traded prices and actual dividends; Yahoo Close is back-adjusted by F
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2015-01-02", periods=500)
    traded = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))), idx)
    actual = pd.Series(0.0, idx)
    actual.iloc[np.arange(30, 500, 63)] = 0.41
    splits = pd.Series(0.0, idx)
    splits.iloc[400] = 1.324
    traded.iloc[400:] = traded.iloc[400:] / 1.324       # the ex-date price drop; Close stays continuous
    f = ca.cumulative_factor(idx, splits)
    close = traded / f
    truth = np.log(traded / traded.shift(1)).fillna(0) - np.log((1 - actual / traded.shift(1)).fillna(1.0))
    rebuilt = ca.rebuilt_tr_log_returns(close, actual, splits, scale_dividends=True)
    assert (rebuilt - truth).drop(idx[400]).abs().max() < 1e-12   # day 400 is the distribution itself
    # taking the unscaled dividends as given (what Adj Close does for T) overstates the return
    given = ca.rebuilt_tr_log_returns(close, actual, splits, scale_dividends=False)
    assert (given - rebuilt).sum() > 0 and (given - rebuilt).min() >= -1e-15
    imp = ca.adj_close_overstatement(close, actual, splits)
    assert imp.annual_bp > 0 and imp.max_window_bp >= imp.mean_window_bp > 0


# ---------------------------------------------------------------- config
def test_config_has_corporate_actions_policy_and_rejects_silent_substitution():
    cfg = load_config()
    assert cfg["corporate_actions"]["spinoff_policy"] == "flatten_before_ex"
    for key, bad in (("dividend_inconsistency_action", "substitute"), ("record_forced_exits", False), ("traded_price", "adjusted"),
                     ("spinoff_policy", "ignore"), ("entry_blackout_days", 0), ("integer_ratio_tolerance", 0.5)):
        c = copy.deepcopy(cfg)
        c["corporate_actions"][key] = bad
        with pytest.raises(ConfigError):
            validate_config(c)
    c = copy.deepcopy(cfg)
    c["corporate_actions"]["flatten_lead_days"] = 9
    with pytest.raises(ConfigError, match="entry_blackout_days"):
        validate_config(c)


# ---------------------------------------------------------------- pipeline integration
def test_pipeline_flags_spinoffs_and_leaves_genuine_splits_alone():
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(start_date="2021-01-04", end_date="2021-12-31", calendar_reference="SPY")
    kw = dict(ex_day_move=0.01)
    frames = {"SPY": make_market(seed=1, dividends={100: 1.0}, splits={80: 2.0}, **kw).frame,
              "IVV": make_market(seed=2, dividends={100: 1.0}, **kw).frame,
              "XOM": make_market(seed=3, dividends={60: 0.5, 160: 0.5}, splits={120: 1.324}, **kw).frame}
    res = cl.clean_panel(frames, [], cfg)
    q = res.quality.set_index("ticker")
    assert bool(q.loc["XOM", "spinoff_affected"]) and q.loc["XOM", "n_spinoff_like"] == 1
    assert not bool(q.loc["SPY", "spinoff_affected"]) and q.loc["SPY", "n_genuine_splits"] == 1
    ev = res.corporate_events.set_index("ticker")
    assert ev.loc["XOM", "kind"] == ca.SPINOFF and ev.loc["SPY", "kind"] == ca.GENUINE
    assert (res.flagged["kind"] == "spinoff_like_event").sum() == 1
    rel = res.traded_reliability
    assert set(rel["XOM"].iloc[:119]) == {"estimated_spinoff"} and set(rel["XOM"].iloc[120:]) == {"as_reported"}
    assert "estimated_spinoff" not in set(rel["SPY"]) and set(rel["IVV"]) == {"as_reported"}
    assert (res.traded_close["IVV"] == res.close["IVV"]).all()


# ---------------------------------------------------------------- T-style rebuild (approved) ----------------
def unit_economy(unscaled: bool, n=520, ev=400, f=1.324, seed=11):
    """True traded prices and actual dividends -> the Yahoo-style columns, with correct or defective dividend units."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-02", periods=n)
    traded = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    traded.iloc[ev:] = traded.iloc[ev:] / f                       # ex-date drop; Close continuous
    actual = pd.Series(0.0, idx)
    actual.iloc[np.arange(20, n, 63)] = np.tile([0.41, 0.42, 0.41, 0.43, 0.44, 0.42, 0.45, 0.46], 2)[: len(np.arange(20, n, 63))]
    splits = pd.Series(0.0, idx)
    splits.iloc[ev] = f
    F = ca.cumulative_factor(idx, splits)
    close = traded / F
    raw_div = actual if unscaled else actual / F                    # defect: dividends left in traded units
    # true total-return index in Close units: close_t * prod_{j>t} (1 - D_j / P_{j-1}) (units cancel in the ratio)
    step = (1 - actual / traded.shift(1)).fillna(1.0)
    step[idx[ev]] = 1.0 if actual.iloc[ev] == 0 else step[idx[ev]]
    truth = close * step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return dict(idx=idx, close=close, splits=splits, raw_div=raw_div, actual=actual, truth=truth, F=F)


def test_rebuilt_adj_close_equals_the_true_total_return_index_when_dividends_are_rescaled():
    e = unit_economy(unscaled=True)
    rebuilt = ca.rebuilt_adj_close(e["close"], e["raw_div"], e["splits"], scale_dividends=True)
    assert (rebuilt / e["truth"] - 1).abs().max() < 1e-12


def test_yahoo_formula_on_correct_units_is_already_right_and_rescaling_would_be_wrong():
    e = unit_economy(unscaled=False)
    ok = ca.rebuilt_adj_close(e["close"], e["raw_div"], e["splits"], scale_dividends=False)
    assert (ok / e["truth"] - 1).abs().max() < 1e-12                 # control ticker: Yahoo already right
    wrong = ca.rebuilt_adj_close(e["close"], e["raw_div"], e["splits"], scale_dividends=True)
    assert (wrong / e["truth"] - 1).abs().max() > 1e-4              # rescaling a consistent ticker would damage it


def test_defective_units_overstate_the_total_return_by_the_rebuild_difference():
    e = unit_economy(unscaled=True)
    yahoo_like = ca.rebuilt_adj_close(e["close"], e["raw_div"], e["splits"], scale_dividends=False)
    # Yahoo's adjusted series gains more than the true one over the pre-event span
    pre = e["idx"][:400]
    gain_y = np.log(yahoo_like.loc[pre[-1]] / yahoo_like.loc[pre[0]])
    gain_t = np.log(e["truth"].loc[pre[-1]] / e["truth"].loc[pre[0]])
    assert gain_y > gain_t
    # Yahoo's level is lower at the start (it back-adjusts by too much) and the two agree at the end
    d = np.log(yahoo_like / e["truth"])
    assert d.iloc[-1] == pytest.approx(0, abs=1e-12) and d.iloc[0] < -0.005


def test_justification_requires_unanimous_unscaled_evidence():
    mk = lambda *v: pd.DataFrame({"verdict": list(v)})
    assert ca.rebuild_justified(mk("unscaled_inconsistent", "not_tested"))
    assert not ca.rebuild_justified(mk("unscaled_inconsistent", "scaled_consistent"))
    assert not ca.rebuild_justified(mk("unscaled_inconsistent", "indeterminate"))
    assert not ca.rebuild_justified(mk("not_tested")) and not ca.rebuild_justified(mk())


@pytest.mark.parametrize("n_ev,verdict,just,expected", [
    (0, "indeterminate", False, "no_adjustment_applied"),
    (2, "scaled_consistent", False, "verified_scaled"),
    (1, "unscaled_inconsistent", True, "unscaled_rebuilt"),
    (1, "unscaled_inconsistent", False, "unscaled_unreconstructable"),
    (1, "indeterminate", False, "unverified"),
    (1, "not_tested", False, "untested_few_dividends"),
])
def test_status_never_promotes_indeterminate_to_verified(n_ev, verdict, just, expected):
    assert ca.dividend_units_status(n_ev, verdict, just) == expected


def _t_like_cfg_and_frames(action="rebuild_separate", two_segments=False):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(start_date="2021-01-04", end_date="2021-12-31", calendar_reference="SPY")
    cfg["corporate_actions"]["dividend_inconsistency_action"] = action
    base = make_market(seed=3, dividends={60: 0.5}, ex_day_move=0.01).frame
    idx = base.index
    rng = np.random.default_rng(2)
    n, ev, f = len(idx), 240, 1.324
    traded = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.008, n))), idx)
    traded.iloc[ev:] = traded.iloc[ev:] / f
    spl = pd.Series(0.0, idx)
    spl.iloc[ev] = f
    F = ca.cumulative_factor(idx, spl)
    close = traded / F
    actual = pd.Series(0.0, idx)
    actual.iloc[[10, 73, 136, 199]] = [0.41, 0.42, 0.41, 0.44]
    x = base.copy()
    x["close"], x["stock_splits"], x["dividends"] = close, spl, actual              # defect: unscaled dividends
    x["open"], x["high"], x["low"] = close, close * 1.001, close * 0.999
    x["adj_close"] = ca.rebuilt_adj_close(close, actual, spl, scale_dividends=False)    # what Yahoo publishes
    frames = {"SPY": make_market(seed=1, dividends={100: 1.0}, ex_day_move=0.01).frame,
              "IVV": make_market(seed=2, dividends={100: 1.0}, ex_day_move=0.01).frame, "T": x}
    return cfg, frames, spl, close, actual


def test_pipeline_rebuilds_signal_series_separately_and_leaves_yahoo_untouched():
    cfg, frames, spl, close, actual = _t_like_cfg_and_frames()
    res = cl.clean_panel(frames, [], cfg)
    q = res.quality.set_index("ticker")
    assert q.loc["T", "dividend_units_status"] == "unscaled_rebuilt"
    assert q.loc["T", "signal_source"] == "rebuilt_from_close_and_rescaled_dividends"
    assert q.loc["SPY", "signal_source"] == "yahoo_adj_close"
    pd.testing.assert_series_equal(res.adj_close["T"], frames["T"]["adj_close"], check_freq=False, check_names=False)  # Yahoo unchanged
    want = ca.rebuilt_adj_close(close, actual, spl, scale_dividends=True)
    assert (res.signal_adj_close["T"] / want - 1).abs().max() < 1e-12
    assert (res.signal_adj_close["T"] > res.adj_close["T"]).iloc[:199].all()          # Yahoo's level was too low (too much back-adjustment) = return overstated
    assert (res.signal_adj_close["SPY"] == res.adj_close["SPY"]).all()
    assert (res.flagged["kind"] == "dividend_units_inconsistent").sum() == 1


def test_flag_only_mode_keeps_yahoo_adj_close_as_the_signal_series():
    cfg, frames, *_ = _t_like_cfg_and_frames(action="flag")
    res = cl.clean_panel(frames, [], cfg)
    assert res.quality.set_index("ticker").loc["T", "signal_source"] == "yahoo_adj_close"
    assert (res.signal_adj_close["T"] == res.adj_close["T"]).all()


def test_indeterminate_dividends_are_flagged_unverified_not_verified():
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(start_date="2021-01-04", end_date="2021-12-31", calendar_reference="SPY")
    frames = {"SPY": make_market(seed=1, dividends={100: 1.0}, ex_day_move=0.01).frame,
              "IVV": make_market(seed=2, dividends={100: 1.0}, ex_day_move=0.01).frame,
              "XOM": make_market(seed=3, dividends={20: 0.5, 80: 0.5, 140: 0.5, 200: 0.5}, splits={230: 2.0},
                                 ex_day_move=0.01).frame}
    res = cl.clean_panel(frames, [], cfg)
    st = res.quality.set_index("ticker")["dividend_units_status"]
    assert st["XOM"] in ("unverified", "verified_scaled", "untested_few_dividends")   # whatever the test finds ...
    assert st["XOM"] != "unscaled_rebuilt"                                             # ... never silently rebuilt
    if st["XOM"] == "unverified":
        assert ((res.flagged["ticker"] == "XOM") & (res.flagged["kind"] == "dividend_units_unverified")).any()


def test_forced_exit_schedule_is_logged_with_a_separate_reason():
    fs = ca.forced_exit_schedule(IDX, [IDX[100], IDX[200]], flatten_lead_days=1)
    assert list(fs["reason"]) == ["forced_spinoff"] * 2
    assert list(fs["flat_at_close"]) == [IDX[99], IDX[199]] and list(fs["exit_signal_date"]) == [IDX[98], IDX[198]]
    assert (fs["exit_signal_date"] < fs["flat_at_close"]).all() and (fs["flat_at_close"] < fs["ex_date"]).all()
