"""Synthetic reconciliation tests: dividends, short dividend liabilities, splits.

Core questions answered here:
  1. Does the Close-based ledger reproduce the adjusted-price (total-return) P&L?
  2. Does a short pay the dividend, with the right sign and timing?
  3. Are splits handled exactly once, and is a second adjustment detectable?
  4. Are dividends counted exactly once, and is double counting detectable?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statarb.data import reconcile as rc
from synthetic import make_market, real_world_pnl

CONVENTIONS = ["prev_close", "ex_close"]
EX = 100                       # day number of the main ex-dividend date
DIV = 1.0                      # $1 on a ~$100 stock (about 100 bp)


def mk(convention="prev_close", **kw):
    kw.setdefault("dividends", {EX: DIV})
    kw.setdefault("ex_day_move", 0.015)      # stock moves on the ex-date, as real stocks do
    return make_market(convention=convention, **kw)


# ---------------------------------------------------------------------------
# 1. The identity itself
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("conv", CONVENTIONS)
def test_identity_holds_for_consistent_data(conv):
    m = mk(conv, dividends={40: 0.8, 100: 1.0, 180: 1.2}, splits={140: 2.0}, ex_day_move=-0.03)
    f = m.frame
    res = rc.reconciliation_residual(f.close, f.dividends, f.adj_close, conv).dropna()
    assert res.abs().max() < 1e-12
    assert rc.classify_residual_breaks(f.close, f.dividends, f.stock_splits, f.adj_close, 1.0, conv).empty


def test_adj_close_return_equals_close_return_away_from_events():
    f = mk().frame
    r_adj = np.log(f.adj_close / f.adj_close.shift(1))
    r_close = np.log(f.close / f.close.shift(1))
    off = ~f.index.isin([f.index[EX]])
    assert np.allclose(r_adj[off].dropna(), r_close[off].dropna(), atol=1e-12)


def test_wrong_convention_gap_is_second_order_and_detected_by_fit():
    # Data built with prev_close; judged under ex_close the residual is ~ move x yield: small but real.
    m = make_market(dividends={60: 1.0, 120: 1.0, 180: 1.0}, convention="prev_close",
                    daily_vol=0.0, ex_day_move=0.05, seed=3)
    f = m.frame
    wrong = rc.reconciliation_residual(f.close, f.dividends, f.adj_close, "ex_close").dropna()
    right = rc.reconciliation_residual(f.close, f.dividends, f.adj_close, "prev_close").dropna()
    assert right.abs().max() < 1e-12
    gap_bps = wrong.abs().max() * 1e4
    assert 1.0 < gap_bps < 10.0                  # 5% move x ~1% yield = ~5 bp: visible, but under tolerance
    fit = rc.fit_adjustment_convention(f.close, f.dividends, f.adj_close)
    assert fit["preferred"] == "prev_close" and fit["n_dividend_days"] == 3
    assert fit["rms_bps_prev_close"] < 1e-6 < fit["rms_bps_ex_close"]


def test_fit_prefers_ex_close_when_data_follow_it():
    m = make_market(dividends={60: 2.0, 120: 2.0}, convention="ex_close", daily_vol=0.0,
                    ex_day_move=0.05, seed=4)
    f = m.frame
    fit = rc.fit_adjustment_convention(f.close, f.dividends, f.adj_close)
    assert fit["rms_bps_ex_close"] < 1e-6 < fit["rms_bps_prev_close"]
    assert fit["preferred"] == "ex_close"


def test_fit_with_no_dividends_defaults_to_prev_close():
    f = make_market(dividends={}).frame
    fit = rc.fit_adjustment_convention(f.close, f.dividends, f.adj_close)
    assert fit["n_dividend_days"] == 0 and fit["preferred"] == "prev_close"


def test_unknown_convention_rejected():
    f = mk().frame
    with pytest.raises(ValueError):
        rc.implied_tr_log_returns(f.close, f.dividends, "bogus")


# ---------------------------------------------------------------------------
# 2. Long dividend
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("conv", CONVENTIONS)
def test_long_dividend_reconciles(conv):
    m = mk(conv)
    f, idx = m.frame, m.index
    shares, entry, exit_ = 500.0, idx[50], idx[150]
    r = rc.reconcile_position(f.close, f.dividends, f.adj_close, shares, entry, exit_, convention=conv)

    assert r.ledger.dividends_counted == 1
    assert r.ledger.dividend_cash == pytest.approx(shares * DIV)
    assert r.ledger.price_pnl == pytest.approx(shares * (f.close[exit_] - f.close[entry]))
    assert abs(r.reinvested_vs_tr_bps) < 1e-8 and r.within_tolerance      # data consistent
    assert abs(r.explained_gap_bps) < 1e-8                                # cash + effect == TR


@pytest.mark.parametrize("conv", CONVENTIONS)
def test_cash_vs_total_return_gap_matches_analytic_formula(conv):
    m = mk(conv)
    f, idx = m.frame, m.index
    shares, entry, exit_ = 500.0, idx[50], idx[150]
    r = rc.reconcile_position(f.close, f.dividends, f.adj_close, shares, entry, exit_, convention=conv)
    c_exit, c_prev, c_ex = f.close[exit_], f.close.iloc[EX - 1], f.close.iloc[EX]
    if conv == "prev_close":
        expected = shares * DIV * (c_exit / (c_prev - DIV) - 1.0)
    else:
        expected = shares * DIV * (c_exit / c_ex - 1.0)
    assert r.reinvestment_effect == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Short dividend liability
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("conv", CONVENTIONS)
def test_short_pays_dividend_with_correct_sign(conv):
    m = mk(conv)
    f, idx = m.frame, m.index
    entry, exit_ = idx[50], idx[150]
    long = rc.reconcile_position(f.close, f.dividends, f.adj_close, +500.0, entry, exit_, convention=conv)
    short = rc.reconcile_position(f.close, f.dividends, f.adj_close, -500.0, entry, exit_, convention=conv)

    assert short.ledger.dividend_cash == pytest.approx(-500.0 * DIV) and short.ledger.dividend_cash < 0
    assert short.ledger.total == pytest.approx(-long.ledger.total)      # exact mirror image
    assert short.total_return_pnl == pytest.approx(-long.total_return_pnl)
    assert abs(short.reinvested_vs_tr_bps) < 1e-8 and abs(short.explained_gap_bps) < 1e-8


def test_short_dividend_is_the_cost_missing_from_a_price_only_ledger():
    m = mk()
    f, idx = m.frame, m.index
    entry, exit_ = idx[50], idx[150]
    short = rc.ledger_position_pnl(f.close, f.dividends, -500.0, entry, exit_)
    tr = rc.total_return_position_pnl(f.adj_close, short.entry_notional, entry, exit_)
    price_only_gap = (short.price_pnl - tr) / abs(short.entry_notional) * 1e4
    with_div_gap = (short.total - tr) / abs(short.entry_notional) * 1e4
    assert abs(price_only_gap) > 50            # ignoring the short's liability misstates P&L by ~100 bp
    assert abs(with_div_gap) < 5               # including it reconciles to the total-return P&L


def test_market_neutral_pair_dividend_flows():
    """Long A (pays a dividend), short B (pays a different one): each leg reconciles; net is the sum."""
    a = make_market(seed=11, dividends={100: 1.0})
    b = make_market(seed=12, dividends={100: 0.5})
    entry, exit_ = a.index[60], a.index[140]
    la = rc.reconcile_position(a.frame.close, a.frame.dividends, a.frame.adj_close, +300.0, entry, exit_)
    sb = rc.reconcile_position(b.frame.close, b.frame.dividends, b.frame.adj_close, -400.0, entry, exit_)
    assert la.within_tolerance and sb.within_tolerance
    assert la.ledger.dividend_cash + sb.ledger.dividend_cash == pytest.approx(300 * 1.0 - 400 * 0.5)


# ---------------------------------------------------------------------------
# 4. Ex-date timing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("conv", CONVENTIONS)
@pytest.mark.parametrize("entry_day,exit_day,expected_count", [
    (EX - 1, EX + 20, 1),    # bought the close before ex-date: entitled
    (EX, EX + 20, 0),        # bought at the ex-date close: not entitled
    (EX - 20, EX, 1),        # sold at the ex-date close: still entitled (held at d-1 close)
    (EX - 20, EX - 1, 0),    # sold before ex-date: not entitled
    (EX + 1, EX + 30, 0),    # entirely after
])
def test_dividend_entitlement_boundaries(conv, entry_day, exit_day, expected_count):
    m = mk(conv)
    f, idx = m.frame, m.index
    r = rc.reconcile_position(f.close, f.dividends, f.adj_close, 100.0, idx[entry_day], idx[exit_day],
                              convention=conv)
    assert r.ledger.dividends_counted == expected_count
    assert r.within_tolerance, "total-return P&L must include the dividend exactly when the ledger does"


# ---------------------------------------------------------------------------
# 5. No double counting of dividends
# ---------------------------------------------------------------------------
def test_adding_explicit_dividends_to_total_return_pnl_double_counts():
    m = mk()
    f, idx = m.frame, m.index
    entry, exit_ = idx[50], idx[150]
    ledger = rc.ledger_position_pnl(f.close, f.dividends, 500.0, entry, exit_)
    tr = rc.total_return_position_pnl(f.adj_close, ledger.entry_notional, entry, exit_)
    double_counted = tr + ledger.dividend_cash
    err_bps = 1e4 * (double_counted - ledger.total) / abs(ledger.entry_notional)
    assert tr == pytest.approx(ledger.total, abs=0.001 * abs(ledger.entry_notional))   # single basis OK
    assert err_bps == pytest.approx(1e4 * DIV / f.close.iloc[EX - 1], rel=0.1)          # ~ one dividend yield


def test_dividend_adjusted_twice_in_adj_close_is_flagged():
    m = mk()
    f = m.frame.copy()
    # Apply the dividend back-adjustment a second time to the history before the ex-date.
    factor = 1.0 - f.dividends.iloc[EX] / f.close.iloc[EX - 1]
    adj2 = f.adj_close.copy()
    adj2.iloc[:EX] = adj2.iloc[:EX] * factor
    breaks = rc.classify_residual_breaks(f.close, f.dividends, f.stock_splits, adj2, tolerance_bps=10.0)
    assert len(breaks) == 1 and breaks.kind.iloc[0] == "dividend_day"
    assert abs(breaks.residual_bps.iloc[0]) == pytest.approx(1e4 * -np.log(factor), rel=0.05)
    r = rc.reconcile_position(f.close, f.dividends, adj2, 100.0, f.index[50], f.index[150])
    assert not r.within_tolerance


def test_missing_dividend_record_is_flagged_as_non_event_day():
    m = mk()
    f = m.frame
    no_div = f.dividends * 0.0                       # Adj Close adjusted, Dividends column empty
    breaks = rc.classify_residual_breaks(f.close, no_div, f.stock_splits, f.adj_close, tolerance_bps=10.0)
    assert len(breaks) == 1 and breaks.kind.iloc[0] == "non_event_day"
    assert abs(breaks.residual_bps.iloc[0]) == pytest.approx(1e4 * DIV / f.close.iloc[EX - 1], rel=0.1)
    r = rc.reconcile_position(f.close, no_div, f.adj_close, 100.0, f.index[50], f.index[150])
    assert not r.within_tolerance


# ---------------------------------------------------------------------------
# 6. Splits: handled exactly once
# ---------------------------------------------------------------------------
SPLITS = [2.0, 1.5, 4.0, 0.5, 0.1]        # 2:1, 3:2, 4:1, 1:2 reverse, 1:10 reverse
SPLIT_DAY = 120


@pytest.mark.parametrize("k", SPLITS)
@pytest.mark.parametrize("conv", CONVENTIONS)
@pytest.mark.parametrize("side", [+1.0, -1.0])
def test_ledger_in_adjusted_units_matches_real_world_across_split(k, conv, side):
    """Dividends before AND after a split; positions held through it."""
    m = make_market(dividends={60: 1.0, 180: 1.0}, splits={SPLIT_DAY: k}, convention=conv, p0=100.0)
    f, idx = m.frame, m.index
    entry, exit_ = idx[50], idx[200]
    real_shares = side * 200.0
    shares_adj = real_shares * m.split_after.loc[entry]          # real shares -> today's share units
    oracle = real_world_pnl(m, real_shares, entry, exit_)
    led = rc.ledger_position_pnl(f.close, f.dividends, shares_adj, entry, exit_)
    assert led.total == pytest.approx(oracle, rel=1e-9, abs=1e-6)
    assert led.dividends_counted == 2
    r = rc.reconcile_position(f.close, f.dividends, f.adj_close, shares_adj, entry, exit_, convention=conv)
    assert r.within_tolerance and abs(r.explained_gap_bps) < 1e-7


@pytest.mark.parametrize("k", SPLITS)
def test_position_opened_after_split_needs_no_conversion(k):
    m = make_market(dividends={180: 1.0}, splits={SPLIT_DAY: k})
    f, idx = m.frame, m.index
    entry, exit_ = idx[130], idx[220]
    assert m.split_after.loc[entry] == 1.0
    led = rc.ledger_position_pnl(f.close, f.dividends, 300.0, entry, exit_)
    assert led.total == pytest.approx(real_world_pnl(m, 300.0, entry, exit_), rel=1e-9)


def test_split_and_dividend_on_the_same_day():
    m = make_market(dividends={SPLIT_DAY: 0.6}, splits={SPLIT_DAY: 2.0})
    f, idx = m.frame, m.index
    entry, exit_ = idx[100], idx[160]
    shares_adj = 100.0 * m.split_after.loc[entry]
    led = rc.ledger_position_pnl(f.close, f.dividends, shares_adj, entry, exit_)
    assert led.total == pytest.approx(real_world_pnl(m, 100.0, entry, exit_), rel=1e-9)
    assert rc.reconcile_position(f.close, f.dividends, f.adj_close, shares_adj, entry, exit_).within_tolerance


@pytest.mark.parametrize("k", SPLITS)
def test_correctly_adjusted_split_series_passes_checks(k):
    f = make_market(splits={SPLIT_DAY: k}).frame
    assert rc.check_splits(f.close, f.stock_splits).empty


@pytest.mark.parametrize("k", [2.0, 4.0, 0.1])
def test_double_split_adjustment_is_detected_and_would_misstate_pnl(k):
    m = make_market(dividends={60: 1.0, 180: 1.0}, splits={SPLIT_DAY: k})
    f, idx = m.frame, m.index
    s = m.split_after
    close2, div2 = f.close / s, f.dividends / s                    # split factor applied a SECOND time
    findings = rc.check_splits(close2, f.stock_splits)
    assert findings.kind.tolist() == ["declared_split_double_adjusted"]

    entry, exit_ = idx[50], idx[200]
    shares_adj = 200.0 * s.loc[entry]
    oracle = real_world_pnl(m, 200.0, entry, exit_)
    bad = rc.ledger_position_pnl(close2, div2, shares_adj, entry, exit_).total
    assert abs(bad - oracle) > 0.05 * abs(shares_adj * f.close.loc[entry])     # materially wrong

    breaks = rc.classify_residual_breaks(close2, div2, f.stock_splits, f.adj_close, tolerance_bps=10.0)
    assert (breaks.kind == "split_day").any()


@pytest.mark.parametrize("k", [2.0, 4.0, 0.1])
def test_unadjusted_close_is_detected(k):
    m = make_market(dividends={60: 1.0, 180: 1.0}, splits={SPLIT_DAY: k})
    f = m.frame
    findings = rc.check_splits(m.real_price, f.stock_splits)       # raw, never split-adjusted
    assert findings.kind.tolist() == ["declared_split_not_adjusted"]
    breaks = rc.classify_residual_breaks(m.real_price, m.real_dividend, f.stock_splits, f.adj_close, 10.0)
    assert (breaks.kind == "split_day").any()


def test_dividends_not_split_adjusted_are_detected_by_reconciliation():
    """Close is split-adjusted but Dividends are still in pre-split units (a second kind of split error)."""
    m = make_market(dividends={60: 1.0}, splits={SPLIT_DAY: 4.0})
    f = m.frame
    bad_div = m.real_dividend                                      # not divided by the later split ratio
    breaks = rc.classify_residual_breaks(f.close, bad_div, f.stock_splits, f.adj_close, 10.0)
    assert len(breaks) == 1 and breaks.kind.iloc[0] == "dividend_day"


def test_undeclared_split_like_move_is_flagged_not_dropped():
    f = make_market(splits={}).frame
    close = f.close.copy()
    close.iloc[150:] = close.iloc[150:] / 2.0                       # looks like an unrecorded 2:1 split
    findings = rc.check_splits(close, f.stock_splits)
    assert findings.kind.tolist() == ["possible_undeclared_split"]
    assert findings.split_ratio.iloc[0] == 2.0


def test_genuine_crash_is_not_mistaken_for_a_split():
    f = make_market(splits={}).frame
    close = f.close.copy()
    close.iloc[150:] = close.iloc[150:] * 0.70                      # -30% crash, not a common ratio
    assert rc.check_splits(close, f.stock_splits).empty


# ---------------------------------------------------------------------------
# 7. Input validation
# ---------------------------------------------------------------------------
def test_ledger_rejects_non_trading_dates_and_bad_order():
    f = mk().frame
    with pytest.raises(KeyError):
        rc.ledger_position_pnl(f.close, f.dividends, 1.0, pd.Timestamp("2021-01-02"), f.index[10])
    with pytest.raises(ValueError):
        rc.ledger_position_pnl(f.close, f.dividends, 1.0, f.index[20], f.index[10])


def test_cumulative_gap_is_zero_for_consistent_data_and_large_for_double_adjusted():
    m = mk(dividends={40: 1.0, 100: 1.0, 180: 1.0})
    f = m.frame
    good = rc.cumulative_gap_bps(rc.reconciliation_residual(f.close, f.dividends, f.adj_close))
    assert abs(good) < 1e-6
    adj2 = f.adj_close.copy()
    factor = 1.0 - f.dividends.iloc[100] / f.close.iloc[99]
    adj2.iloc[:100] *= factor
    bad = rc.cumulative_gap_bps(rc.reconciliation_residual(f.close, f.dividends, adj2))
    assert abs(bad) > 50


# ---------------------------------------------------------------------------
# 8. Fractional "splits" (spin-off / distribution factors seen in real Yahoo data)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1.0017, 1.042, 1.061, 0.95])
def test_small_ratio_declared_split_is_indeterminate_not_an_error(k):
    f = make_market(splits={SPLIT_DAY: k}, ex_day_move=0.0).frame
    out = rc.check_splits(f.close, f.stock_splits)
    assert out.kind.tolist() == ["declared_split_small_ratio"]
    assert not out.kind.str.contains("adjusted").any()


def test_small_ratio_event_with_a_real_price_move_is_not_called_double_adjusted():
    # Regression: OXY 2014-12-01 (k = 1.042, genuine +3.8% day) was labelled double-adjusted.
    m = make_market(splits={SPLIT_DAY: 1.042}, ex_day_move=0.0)
    close = m.frame.close.copy()
    close.iloc[SPLIT_DAY:] = close.iloc[SPLIT_DAY:] * 1.038
    out = rc.check_splits(close, m.frame.stock_splits)
    assert out.kind.tolist() == ["declared_split_small_ratio"]


def test_fractional_factor_still_reconciles_in_adjusted_units():
    m = make_market(dividends={60: 1.0, 180: 1.0}, splits={SPLIT_DAY: 1.31}, ex_day_move=0.01)
    f, idx = m.frame, m.index
    entry, exit_ = idx[50], idx[200]
    shares_adj = 100.0 * m.split_after.loc[entry]
    r = rc.reconcile_position(f.close, f.dividends, f.adj_close, shares_adj, entry, exit_)
    assert r.within_tolerance and abs(r.explained_gap_bps) < 1e-7
