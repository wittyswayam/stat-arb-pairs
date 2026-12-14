"""Closure-pass behavioural tests for the remaining audit test gaps (sizing, equity drift, equality boundaries, X-ticker
blackout, MA-type flagging, R_G, turnover, beta on invested sessions, gross / single-name / net / slot limits).

Every test runs the real engine / reporting / metrics code on synthetic panels and asserts behaviour, never source text.
Expected values are derived by hand in the comments, independently of the code under test.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statarb.backtest import reporting
from statarb.backtest.engine import PairSpec, run_account
from statarb.backtest.phase4_run import compute_metrics
from p4_synth import base_cfg, make_inputs

REPO = Path(__file__).resolve().parents[1]
N = 200


def prices(**kw):
    return {k: np.full(N, float(v)) if np.isscalar(v) else np.asarray(v, float) for k, v in kw.items()}


# ---------------------------------------------------------------- round-down fractional-share sizing (D14a) ----------
@pytest.mark.parametrize("py, expected_n", [
    (30.0, 1666),       # 50_000 / 30 = 1666.67 -> 1666 (round-to-nearest would give 1667)
    (33.34, 1499),      # 1499.70 -> 1499 (nearest 1500)
    (50.01, 999),       # 999.80 -> 999 (nearest 1000)
    (50.0, 1000),       # exactly integral: no loss of a share
    (49.99, 1000),      # 1000.20 -> 1000
])
def test_share_count_is_rounded_down_never_to_nearest(py, expected_n):
    r = run_account(make_inputs(z_by_idx={50: -2.5}, price=prices(YY=py, XX=100.0)))
    ly, lx = r["positions"][0].legs
    assert ly.n_traded == expected_n and lx.n_traded == 500                      # X leg: 50_000/100 = 500 exactly
    assert abs(ly.q) * ly.e_price <= 50_000 + 1e-6                                # never above the target notional


def test_rounding_uses_traded_close_and_panel_quantity_keeps_the_realised_ratio():
    n = N
    close = prices(YY=30.0, XX=100.0)
    inp = make_inputs(z_by_idx={50: -2.5}, price=close)
    inp.traded_close["YY"] = 33.0                                    # traded close differs from the split-adjusted Close
    ly = run_account(inp)["positions"][0].legs[0]
    assert ly.n_traded == math.floor(50_000 / 33.0) == 1515            # rounded on the TRADED price
    assert ly.q == pytest.approx(1515 * 33.0 / 30.0)                   # panel units: n x traded/Close = 1666.5
    assert ly.q * 30.0 == pytest.approx(1515 * 33.0) and ly.q * 30.0 <= 50_000


# ---------------------------------------------------------------- sizing from CURRENT equity after drift (D14) --------
@pytest.mark.parametrize("py_after, eq_lo, eq_hi, expected_ny, expected_nx", [
    (120.0, 1_008_000, 1_010_400, 420, 504),     # equity ~ 1,009,880 after +10,000: 0.05 x eq / 120 = 420.8 ; 0.05 x eq / 100 = 504.9
    (80.0, 989_000, 990_500, 618, 494),          # equity ~ 989,890 after -10,000: 49,494 / 80 = 618.7 ; 49,494 / 100 = 494.9
])
def test_second_entry_is_sized_from_current_equity_not_initial_capital(py_after, eq_lo, eq_hi, expected_ny, expected_nx):
    y = np.where(np.arange(N) < 54, 100.0, py_after)                    # YY moves while the first trade is open
    inp = make_inputs(z_by_idx={50: -2.5, 56: 0.2, 80: -2.5}, price=prices(YY=y, XX=100.0), beta=1.0)
    r = run_account(inp)
    assert len(r["positions"]) == 2 and r["positions"][0].closed_idx == 57
    L = r["ledger"].set_index("idx")
    eq80 = float(L.loc[80, "equity"])
    assert eq_lo <= eq80 < eq_hi and L.loc[80, "n_pairs"] == 0                 # flat at the second signal close
    ly, lx = r["positions"][1].legs
    assert (ly.n_traded, lx.n_traded) == (expected_ny, expected_nx)
    # what initial-capital sizing would have given differs
    assert ly.n_traded != math.floor(50_000 / py_after)
    assert ly.n_traded == math.floor(0.05 * eq80 / py_after + 1e-12)


# ---------------------------------------------------------------- equality boundaries (entry, target, stop, min notional) ----
def test_entry_threshold_equality_enters_both_directions_and_just_inside_does_not():
    r = run_account(make_inputs(z_by_idx={50: -2.0}))
    assert len(r["positions"]) == 1 and r["positions"][0].direction == 1 and r["positions"][0].legs[0].q > 0      # z == -entry_z
    r = run_account(make_inputs(z_by_idx={50: 2.0}))
    p = r["positions"][0]
    assert p.direction == -1 and p.legs[0].q < 0 and p.legs[1].q > 0                                              # z == +entry_z
    for z in (-1.9999999999, 1.9999999999):
        assert run_account(make_inputs(z_by_idx={50: z}))["positions"] == []


def test_target_threshold_equality_exits_and_just_outside_does_not():
    p = run_account(make_inputs(z_by_idx={50: -2.5, 56: 0.5}))["positions"][0]                  # |z| == exit_z
    assert p.exit_reason == "target" and p.closed_idx == 57
    p = run_account(make_inputs(z_by_idx={50: -2.5, 56: -0.5}))["positions"][0]
    assert p.exit_reason == "target" and p.closed_idx == 57
    p = run_account(make_inputs(z_by_idx={50: -2.5, 56: 0.5000000001}))["positions"][0]          # just outside the band
    assert p.exit_reason == "time_stop"


def test_stop_threshold_equality_stops_and_just_inside_does_not():
    for z in (4.0, -4.0):
        p = run_account(make_inputs(z_by_idx={50: -2.5, 56: z}))["positions"][0]
        assert p.exit_reason == "stop" and p.closed_idx == 57
    p = run_account(make_inputs(z_by_idx={50: -2.5, 56: 3.9999999999}))["positions"][0]
    assert p.exit_reason == "time_stop"


def test_min_trade_notional_equality_is_allowed_and_one_cent_below_is_skipped():
    px = prices(YY=50.0, XX=50.0)                                      # 50_000 / 50 = 1000 shares: notional exactly 50_000
    r = run_account(make_inputs(z_by_idx={50: -2.5}, price=px, cfg=base_cfg(sizing__min_trade_notional=50_000.0)))
    assert len(r["positions"]) == 1
    r = run_account(make_inputs(z_by_idx={50: -2.5}, price=px, cfg=base_cfg(sizing__min_trade_notional=50_000.01)))
    assert r["positions"] == [] and r["counters"].get("skip_min_notional") == 1


# ---------------------------------------------------------------- gross / single-name / net / 10-slot limits -----------
@pytest.mark.parametrize("key, value, beta, ok, reason", [
    ("max_gross_exposure_fraction", 0.10, 1.0, True, None),                 # gross exactly 100_000 / 1_000_000
    ("max_gross_exposure_fraction", 0.0999, 1.0, False, "limit_gross"),
    ("max_single_name_gross_fraction", 0.05, 1.0, True, None),             # each name 50_000 / 1_000_000 exactly
    ("max_single_name_gross_fraction", 0.0499, 1.0, False, "limit_single_name"),
    ("max_net_exposure_fraction", 0.02, 1.5, True, None),                  # 400 x 100 long - 600 x 100 short = -20_000
    ("max_net_exposure_fraction", 0.0199, 1.5, False, "limit_net"),
])
def test_limit_boundaries_at_equality_pass_and_just_below_reject(key, value, beta, ok, reason):
    cfg = base_cfg(**{f"sizing__{key}": value})
    r = run_account(make_inputs(z_by_idx={50: -2.5}, beta=beta, cfg=cfg))
    assert (len(r["positions"]) == 1) is ok
    if reason:
        assert r["counters"].get(reason) == 1 and r["positions"] == []


def _many_pairs(k, **cfg_over):
    pairs = tuple(PairSpec(f"Y{j}|X{j}", f"Y{j}", f"X{j}", 0.0, 1.0, j) for j in range(1, k + 1))
    tk = tuple(t for p in pairs for t in (p.ticker_y, p.ticker_x))
    inp = make_inputs(tickers=tk, pairs=pairs, z_by_idx={50: -2.5}, cfg=base_cfg(**cfg_over) if cfg_over else None)
    for p in pairs[1:]:
        inp.z_override[(p.ticker_y, p.ticker_x)] = inp.z_override[("Y1", "X1")]
    return inp


def test_ten_slots_fill_exactly_to_100pct_gross_and_the_eleventh_is_rejected_for_slots():
    r = run_account(_many_pairs(11))
    assert len(r["positions"]) == 10                                       # gross = 10 x 100_000 = 100 % of equity: allowed
    assert r["counters"].get("limit_max_pairs") == 1
    rej = r["events"].query("type=='limit_max_pairs'").iloc[0]
    assert rej["pair_id"] == "Y11|X11"                                      # lowest-ranked pair is the one left out
    L = r["ledger"].set_index("idx")
    assert L.loc[51, "n_pairs"] == 10 and L.loc[51, "gross"] == pytest.approx(1_000_000.0)
    assert {p.pair_id for p in r["positions"]} == {f"Y{j}|X{j}" for j in range(1, 11)}


def test_gross_cap_rejects_an_eleventh_pair_when_the_slot_limit_is_raised():
    r = run_account(_many_pairs(11, sizing__max_simultaneous_pairs=11))
    assert len(r["positions"]) == 10 and r["counters"].get("limit_gross") == 1 and not r["counters"].get("limit_max_pairs")


def test_a_freed_slot_is_reusable_after_an_exit():
    inp = _many_pairs(11)
    inp.z_override[("Y1", "X1")].iloc[56] = 0.2                            # first pair exits at 57; the 11th signals later
    inp.z_override[("Y11", "X11")] = inp.z_override[("Y11", "X11")].copy()
    inp.z_override[("Y11", "X11")].iloc[70] = -2.5
    r = run_account(inp)
    assert r["counters"].get("limit_max_pairs") == 1                       # rejected at the first signal: all 10 slots were taken
    assert r["events"].query("type=='limit_max_pairs'").iloc[0]["idx"] == 50
    late = [p for p in r["positions"] if p.pair_id == "Y11|X11"]
    assert len(late) == 1 and late[0].e_idx == 71                          # signalled again at 70 once the slots were free


# ---------------------------------------------------------------- X-ticker-only spin-off blackout (C5 / D9) -------------
@pytest.mark.parametrize("sig, allowed", [(73, True), (74, False), (78, False), (79, True)])
def test_blackout_is_triggered_by_the_x_ticker_alone(sig, allowed):
    r = run_account(make_inputs(z_by_idx={sig: -2.5}, spinoff_ex={"XX": [80]}))                  # only the X leg's ticker has an ex-date
    assert (len(r["positions"]) == 1) is allowed
    if not allowed:
        assert r["counters"].get("spinoff_blackout") == 1 and r["positions"] == []
    assert r["status"] == "completed"


def test_an_unrelated_tickers_spinoff_never_blocks_the_pair():
    inp = make_inputs(tickers=("YY", "XX", "ZZ"), z_by_idx={74: -2.5}, spinoff_ex={"ZZ": [80]})   # ZZ is in the panel, not in the pair
    r = run_account(inp)
    assert len(r["positions"]) == 1 and not r["counters"].get("spinoff_blackout")


# ---------------------------------------------------------------- MA-type dividend evidence flagging (D14d) -------------
def _status(rows):
    return pd.DataFrame(rows, columns=["ticker", "dividend_units_status", "dividend_units_assessment"])


def test_flagging_rule_covers_status_unverified_and_assessment_insufficient_evidence_independently():
    t = _status([
        ("MA", "verified_scaled", "unverified_insufficient_evidence"),     # MA-type: status looks fine, evidence does not
        ("XLK", "unverified", "unverified_insufficient_evidence"),
        ("UV", "unverified", "verified_scaled"),                           # status alone flags
        ("NA", "unverified", np.nan),
        ("FEW", "untested_few_dividends", "unverified_insufficient_evidence"),
        ("V", "verified_scaled", "verified_scaled"),
        ("RB", "unscaled_rebuilt", "verified_unscaled_reconstructable"),
        ("SPY", "no_adjustment_applied", "no_adjustment_applied"),
        ("NODIV", "untested_few_dividends", "no_dividends_in_adjusted_history"),
        ("VN", "verified_scaled", np.nan),
    ])
    assert reporting.flagged_tickers(t) == {"MA", "XLK", "UV", "NA", "FEW"}


def test_real_frozen_status_table_flags_ma_but_not_v():
    t = pd.read_csv(REPO / "results/tables/phase2_dividend_units_status.csv")
    f = reporting.flagged_tickers(t)
    assert {"MA", "XLK", "XLY", "XLU"} <= f and "V" not in f and "SPY" not in f
    assert set(t.loc[t["ticker"] == "MA", "dividend_units_status"]) == {"verified_scaled"}          # MA is flagged by assessment only


def test_ma_type_leg_dividends_are_reported_in_the_flagged_split_and_the_other_leg_is_not():
    # pair (MA long, V short) held across ex-dates MA 60 (0.5/sh) and V 61 (0.3/sh); 500 shares each leg
    inp = make_inputs(tickers=("MA", "V"), z_by_idx={50: -2.5, 70: 0.2}, divs={("MA", 60): 0.5, ("V", 61): 0.3})
    r = run_account(inp)
    flagged = reporting.flagged_tickers(_status([("MA", "verified_scaled", "unverified_insufficient_evidence"),
                                                 ("V", "verified_scaled", "verified_scaled")]))
    legs = reporting.leg_table(r, inp.cal, flagged)
    ma, v = legs[legs.ticker == "MA"].iloc[0], legs[legs.ticker == "V"].iloc[0]
    assert bool(ma["flagged_dividend_ticker"]) and not bool(v["flagged_dividend_ticker"])
    assert ma["dividend_cash"] == pytest.approx(500 * 0.5) and v["dividend_cash"] == pytest.approx(-500 * 0.3)     # long receives, short owes
    rep = reporting.flagged_dividend_report(legs)
    assert list(rep["ticker"]) == ["MA"] and rep.iloc[0]["ex_dates"] == str(inp.cal[60].date())
    split = reporting.dividend_split(legs)
    assert split["flagged"] == pytest.approx(250.0) and split["other"] == pytest.approx(-150.0)
    trades = reporting.trade_table(r, legs, inp.cal)
    assert bool(trades.iloc[0]["flagged_dividend_ticker_leg"])
    # a flagged ticker with no ex-date inside the holding period produces no report row
    inp2 = make_inputs(tickers=("MA", "V"), z_by_idx={50: -2.5, 70: 0.2}, divs={("MA", 90): 0.5})
    r2 = run_account(inp2)
    assert reporting.flagged_dividend_report(reporting.leg_table(r2, inp2.cal, flagged)).empty


# ---------------------------------------------------------------- metrics: R_G, turnover, beta on invested sessions -----
def _metrics(inp, spy=None):
    res = run_account(inp)
    assert res["status"] == "completed"
    legs = reporting.leg_table(res, inp.cal, set())
    rep = {"legs": legs, "trades": reporting.trade_table(res, legs, inp.cal), "flagged": None}
    adj = pd.DataFrame({"SPY": spy if spy is not None else np.full(N, 100.0), "YY": 100.0, "XX": 100.0}, index=inp.cal)
    ex = {"adj": adj, "wtab": pd.DataFrame({"window_id": ["w0"]}), "uni_tickers": ["YY", "XX"]}
    return res, compute_metrics(res, inp, ex, rep, inp.cfg)


def _hand_scenario():
    """YY long 500 sh @100 (fill idx 51), XX short 500 sh @100; YY jumps to 110 at idx 54; exit signal 56, fill 57.
    Price pnl +5_000; costs 5.5 bp: entry 100_000 x 5.5e-4 = 55.00, exit (55_000 + 50_000) x 5.5e-4 = 57.75;
    borrow on the 50_000 XX short, ACT/365 at 50 bp, over the calendar days from idx 51 to idx 57."""
    y = np.where(np.arange(N) < 54, 100.0, 110.0)
    inp = make_inputs(z_by_idx={50: -2.5, 56: 0.2}, price=prices(YY=y, XX=100.0))
    days = (inp.cal[57] - inp.cal[51]).days
    pnl = 5_000.0 - 55.0 - 57.75 - 50_000 * 0.005 * days / 365.0
    return inp, pnl


def test_R_G_matches_hand_computation_of_pnl_per_prior_session_gross_dollar():
    inp, pnl = _hand_scenario()
    res, m = _metrics(inp)
    assert res["ledger"]["equity"].iloc[-1] - 1_000_000.0 == pytest.approx(pnl, abs=1e-6)       # the hand-derived pnl is right
    # prior-session gross: sessions 52,53,54 see 100_000 (idx 51..53); 55,56,57 see 105_000 (idx 54..56); idx 58 sees 0
    gross_prior_sum = 3 * 100_000 + 3 * 105_000
    d = m["spans"]["all_periods"]["capital_efficiency_diagnostics"]
    assert d["R_G_pnl_per_gross_dollar_session"] == pytest.approx(pnl / gross_prior_sum, rel=1e-9)
    assert d["R_G_annualised_x252"] == pytest.approx(252 * pnl / gross_prior_sum, rel=1e-9)
    assert d["fraction_invested"] == pytest.approx(6 / N)                                         # n_pairs > 0 at idx 51..56
    assert d["max_open_pairs"] == 1 and 0.1030 < d["max_gross_frac"] < 0.1045                      # 105_000 / ~1_005_000
    # "invested sessions" are the sessions with PRIOR-session gross > 0: idx 52..57 (idx 57 is the exit session, gross 0 at its close)
    L = res["ledger"].set_index("idx")
    want = np.mean([100_000 / L.loc[52, "equity"], 100_000 / L.loc[53, "equity"], 105_000 / L.loc[54, "equity"],
                    105_000 / L.loc[55, "equity"], 105_000 / L.loc[56, "equity"], 0.0])
    assert d["avg_gross_frac_invested_sessions"] == pytest.approx(want, rel=1e-9)
    assert d["avg_gross_frac"] == pytest.approx(L["gross_frac"].mean()) and d["avg_gross_frac"] == pytest.approx(
        np.mean([100_000 / L.loc[k, "equity"] for k in (51, 52, 53)] + [105_000 / L.loc[k, "equity"] for k in (54, 55, 56)]) * 6 / N, rel=1e-9)


def test_R_G_is_nan_when_never_invested():
    inp = make_inputs()                                                                           # no signals, no trades
    res = run_account(inp)
    legs = reporting.leg_table(res, inp.cal, set())
    rep = {"legs": legs, "trades": reporting.trade_table(res, legs, inp.cal), "flagged": None}
    adj = pd.DataFrame({"SPY": np.full(N, 100.0), "YY": 100.0, "XX": 100.0}, index=inp.cal)
    m = compute_metrics(res, inp, {"adj": adj, "wtab": pd.DataFrame({"window_id": ["w0"]}), "uni_tickers": ["YY", "XX"]}, rep, inp.cfg)
    d = m["spans"]["all_periods"]["capital_efficiency_diagnostics"]
    assert math.isnan(d["R_G_pnl_per_gross_dollar_session"]) and d["fraction_invested"] == 0.0 and "turnover_annualised" not in m["spans"]["all_periods"]


def test_turnover_matches_hand_computation_entry_plus_exit_notional_over_mean_equity_per_year():
    inp, _ = _hand_scenario()
    res, m = _metrics(inp)
    traded = (500 * 100 + 500 * 110) + (500 * 100 + 500 * 100)            # YY entry+exit, XX entry+exit = 205_000
    mean_eq = float(res["ledger"]["equity"].mean())
    years = N / 252
    assert m["spans"]["all_periods"]["turnover_annualised"] == pytest.approx(traded / mean_eq / years, rel=1e-9)
    assert 0.95 < m["spans"]["all_periods"]["turnover_annualised"] / (205_000 / 1_000_000 / years) < 1.0   # mean equity slightly above 1e6


def test_beta_on_invested_sessions_uses_only_sessions_with_prior_gross_and_differs_from_all_sessions():
    i = np.arange(N)
    y = 100.0 + 3.0 * np.sin(i / 3.0)                                                           # YY wiggles while held
    spy = 100.0 * np.cumprod(1.0 + 0.01 * np.random.default_rng(3).standard_normal(N))
    inp = make_inputs(z_by_idx={50: -2.5}, price=prices(YY=y, XX=100.0))                        # held 51..111 (time stop)
    res, m = _metrics(inp, spy=spy)
    p = res["positions"][0]
    assert p.e_idx == 51 and p.closed_idx == 111
    eq = res["ledger"]["equity"].reset_index(drop=True)
    r = eq.pct_change()
    r.iloc[0] = eq.iloc[0] / 1_000_000.0 - 1.0
    m_ret = pd.Series(spy).pct_change().fillna(0.0)
    inv = np.zeros(N, bool)
    inv[52:112] = True                                                                          # prior-session gross > 0 : idx 52..111
    b_inv = np.polyfit(m_ret[inv], r[inv], 1)[0]
    b_all = np.polyfit(m_ret, r, 1)[0]
    d = m["spans"]["all_periods"]
    assert d["beta_to_spy_invested_sessions"]["n"] == 60 and d["beta_to_spy_all_sessions"]["n"] == N
    assert d["beta_to_spy_invested_sessions"]["beta"] == pytest.approx(b_inv, rel=1e-8)
    assert d["beta_to_spy_all_sessions"]["beta"] == pytest.approx(b_all, rel=1e-8)
    assert abs(b_inv - b_all) > 1e-4                                                            # the two really are different numbers
