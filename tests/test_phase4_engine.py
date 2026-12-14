"""T3-T7 acceptance tests on synthetic panels (state machine, account, borrow, dividends, orphans, suspension)."""
import numpy as np
import pandas as pd
import pytest

from statarb.backtest.costs import borrow_charge
from statarb.backtest.engine import PairSpec, WindowSpec, run_account
from statarb.backtest.reporting import flagged_dividend_report, leg_table, trade_table
from statarb.strategy import rules
from p4_synth import base_cfg, make_inputs


def pos0(res):
    return res["positions"][0]


def identity_ok(res):
    L = res["ledger"]
    comp = L["pnl_price"] + L["pnl_div"] + L["pnl_cost"] + L["pnl_borrow"]
    np.testing.assert_allclose(L["d_equity"].to_numpy(), comp.to_numpy(), atol=1e-6)


# ---- T3: timing, time stop, precedence, flatten ------------------------------------------------------------------
def test_time_stop_signal_age59_fill_age60():
    r = run_account(make_inputs(z_by_idx={50: -2.5}))
    p = pos0(r)
    assert p.e_idx == 51 and p.exit_reason == "time_stop"
    sig = r["events"].query("type=='exit_signal'").iloc[0]
    assert sig["idx"] == 51 + 59 and sig["age"] == 59
    assert p.closed_idx == 51 + 60 and p.closed_idx - p.e_idx == 60
    identity_ok(r)


@pytest.mark.parametrize("sig_idx,age", [(51 + 58, 58), (51 + 59, 59)])
def test_other_exit_at_ages_58_59_fills_next_session(sig_idx, age):
    r = run_account(make_inputs(z_by_idx={50: -2.5, sig_idx: 0.2}))
    p = pos0(r)
    assert p.exit_reason == "target" and p.closed_idx == sig_idx + 1


def test_age_zero_signal_allowed_and_stop_before_time_stop():
    r = run_account(make_inputs(z_by_idx={50: -2.5, 51: 4.5}))      # stop at the entry fill session (age 0)
    assert pos0(r).exit_reason == "stop" and pos0(r).closed_idx == 52
    r = run_account(make_inputs(z_by_idx={50: -2.5, 70: -4.2}))
    assert pos0(r).closed_idx == 71 and pos0(r).closed_idx - pos0(r).e_idx == 20


def test_precedence_stop_beats_target_never_both_and_time_stop_lowest():
    assert rules.resolve_reason({"time_stop", "target", "stop"}) == "stop"
    assert rules.resolve_reason({"time_stop", "target"}) == "target"
    assert rules.resolve_reason({"period_flatten", "stop"}) == "period_flatten"
    assert rules.resolve_reason({"forced_spinoff", "period_flatten", "stop"}) == "forced_spinoff"
    assert rules.resolve_reason(set()) is None


def test_period_flatten_supersedes_time_stop_and_entry_boundaries():
    # period_last = 100: entry fill 51, would time-stop at 111 -> flatten signal 99, fill 100
    r = run_account(make_inputs(z_by_idx={50: -2.5}, period_last=100, win=(0, 150)))
    p = pos0(r)
    assert p.exit_reason == "period_flatten" and p.closed_idx == 100
    # entry signal 98 -> fill 99 (= period_last - 1) allowed; signal 99 lapses
    r = run_account(make_inputs(z_by_idx={98: -2.5}, period_last=100))
    assert pos0(r).e_idx == 99 and pos0(r).closed_idx == 100
    r = run_account(make_inputs(z_by_idx={99: -2.5}, period_last=100))
    assert not r["positions"] and r["counters"].get("fill_after_last_entry_day") == 1


def test_flatten_coincides_with_time_stop_reason_is_flatten():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, period_last=111, win=(0, 150)))   # e+60 == period_last
    assert pos0(r).exit_reason == "period_flatten" and pos0(r).closed_idx == 111


def test_window_end_lapse_and_exits_not_blocked_by_window():
    r = run_account(make_inputs(z_by_idx={80: -2.5}, win=(0, 80)))                     # fill 81 outside the window
    assert not r["positions"] and r["counters"].get("fill_outside_window") == 1
    r = run_account(make_inputs(z_by_idx={79: -2.5}, win=(0, 80)))                     # fill 80 inside; exit runs past window
    assert pos0(r).e_idx == 80 and pos0(r).closed_idx == 80 + 60


def test_cooldown_counts_sessions_from_stop_exit_fill():
    for k, expect in ((5, False), (6, True)):
        r = run_account(make_inputs(z_by_idx={50: -2.5, 60: 4.5, 71 + 0: 0.0}, ))
        stop_fill = pos0(r).closed_idx
        assert stop_fill == 61
        inp = make_inputs(z_by_idx={50: -2.5, 60: 4.5, stop_fill + k: -2.5})
        r2 = run_account(inp)
        assert (len(r2["positions"]) == 2) is expect


def test_no_signal_before_tau0_and_pair_not_reentered_while_held():
    r = run_account(make_inputs(z_by_idx={5: -2.5}, win=(10, 150)))
    assert not r["positions"]
    r = run_account(make_inputs(z_by_idx={50: -2.5, 52: -2.5}))
    assert len(r["positions"]) == 1 and r["counters"].get("already_held", 0) >= 1


# ---- T3: spin-off ----------------------------------------------------------------------------------------------------
def test_spinoff_signal_ex_minus_2_fill_ex_minus_1_nothing_open_on_ex_date():
    ex = 80
    inp = make_inputs(z_by_idx={50: -2.5}, spinoff_ex={"YY": [ex]})
    r = run_account(inp)
    p = pos0(r)
    assert p.exit_reason == "forced_spinoff" and p.closed_idx == ex - 1
    sig = r["events"].query("type=='exit_signal'").iloc[0]
    assert sig["idx"] == ex - 2
    assert r["ledger"].set_index("idx").loc[ex, "n_pairs"] == 0 and r["status"] == "completed"
    assert rules.forced_exit_indices(ex) == (ex - 2, ex - 1)


def test_spinoff_either_legs_ticker_triggers():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, spinoff_ex={"XX": [80]}))
    assert pos0(r).exit_reason == "forced_spinoff" and pos0(r).closed_idx == 79


@pytest.mark.parametrize("sig,allowed", [(73, True), (74, False), (78, False), (79, True)])
def test_entry_blackout_fill_ex5_to_ex1_blocked_ex_date_fill_allowed(sig, allowed):
    ex = 80                                  # blackout fills 75..79 -> signals 74..78 blocked; signal 79 fills on ex-date
    r = run_account(make_inputs(z_by_idx={sig: -2.5}, spinoff_ex={"YY": [ex]}))
    assert (len(r["positions"]) == 1) is allowed
    if not allowed:
        assert r["counters"].get("spinoff_blackout") == 1


def test_signal_at_ex_minus_1_would_cross_and_is_a_hard_stop():
    # a position still open at the ex-date (forced exit disabled by an empty schedule) raises the hard stop
    inp = make_inputs(z_by_idx={50: -2.5})
    inp.spinoff_ex_idx = {}                   # schedule not known to the forced-exit logic ...
    inp2 = make_inputs(z_by_idx={50: -2.5})
    inp2.spinoff_ex_idx = {"YY": [80]}
    ok = run_account(inp2)
    assert ok["status"] == "completed"
    import statarb.strategy.rules as R
    # simulate a misread rule (signal at ex-1): fill lands on the ex-date -> position open across it
    orig = R.forced_exit_indices
    try:
        R.forced_exit_indices = lambda ex_idx, lead=1: (ex_idx - 1, ex_idx)
        bad = run_account(inp2)
    finally:
        R.forced_exit_indices = orig
    assert bad["status"] == "halted_incomplete"


# ---- T5: borrow --------------------------------------------------------------------------------------------------------
def test_borrow_documented_weekend_example_to_the_cent():
    a, b = borrow_charge(100_000, 50.0, 1), borrow_charge(101_000, 50.0, 3)
    assert round(a, 4) == 1.3699 and round(b, 4) == 4.1507 and round(a + b, 4) == 5.5205


def test_borrow_lifecycle_thursday_entry_monday_exit_no_charge_before_or_after():
    cal0 = pd.bdate_range("2020-01-01", periods=10)       # Wed 01-01, Thu 01-02, Fri 01-03, Mon 01-06
    yy = np.full(10, 100.0); yy[2] = 101.0; yy[3] = 99.0
    inp = make_inputs(n=10, price={"YY": yy}, z_by_idx={0: 2.5, 2: 0.3}, win=(0, 8), period_last=9)
    r = run_account(inp)
    p = pos0(r)
    assert cal0[p.e_idx].day_name() == "Thursday" and cal0[p.closed_idx].day_name() == "Monday"
    shorts = [l for l in p.legs if l.q < 0][0]
    q = abs(shorts.q)
    expect = q * 100.0 * 0.005 * 1 / 365 + q * 101.0 * 0.005 * 3 / 365
    assert shorts.borrow == pytest.approx(expect)
    L = r["ledger"].set_index("idx")
    assert L.loc[p.e_idx, "pnl_borrow"] == 0 and L.loc[p.closed_idx + 1, "pnl_borrow"] == 0
    assert [l.borrow for l in p.legs if l.q > 0] == [0.0]
    identity_ok(r)


def test_costs_booked_per_leg_per_fill_5p5bp():
    r = run_account(make_inputs(z_by_idx={50: -2.5, 55: 0.1}))
    p = pos0(r)
    for l in p.legs:
        assert l.commission == pytest.approx(abs(l.q * l.e_price) * 0.5e-4 + abs(l.q * l.x_price) * 0.5e-4)
        assert l.slippage == pytest.approx(abs(l.q * l.e_price) * 5e-4 + abs(l.q * l.x_price) * 5e-4)


# ---- T6: dividends leg-level -------------------------------------------------------------------------------------------
def test_dividends_long_received_short_owed_ex_date_boundaries():
    divs = {("XX", 51): 9.0, ("XX", 60): 0.5, ("XX", 61): 0.25, ("YY", 60): 0.4, ("YY", 62): 7.0}
    r = run_account(make_inputs(z_by_idx={50: 2.5, 60: 0.2}, divs=divs))      # short spread: short YY, long XX; entry 51, exit 61
    p = pos0(r)
    assert p.closed_idx == 61
    lx = [l for l in p.legs if l.ticker == "XX"][0]
    ly = [l for l in p.legs if l.ticker == "YY"][0]
    assert sum(c for _, c in lx.div_events) == pytest.approx(lx.q * (0.5 + 0.25))   # ex on entry day (51) excluded; ex on exit day (61) included
    assert sum(c for _, c in ly.div_events) == pytest.approx(ly.q * 0.4) and ly.q < 0
    identity_ok(r)


def test_orphan_period_dividends_use_leg_own_exit_and_open_legs_reported():
    divs = {("XX", 62): 1.0, ("XX", 63): 2.0}
    inp = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, divs=divs, missing={"XX": [61, 62]})
    r = run_account(inp)
    cal = inp.cal
    legs = leg_table(r, cal, flagged={"XX"})
    lx = legs[legs.ticker == "XX"].iloc[0]
    assert lx["exit_idx"] == 63 and lx["orphan"] and lx["n_ex_dates"] == 2
    assert lx["dividend_cash_orphan_period"] == pytest.approx(lx["dividend_cash"])      # both ex-dates after the intended exit (61)
    rep = flagged_dividend_report(legs)
    assert len(rep) == 1 and rep.iloc[0]["ticker"] == "XX"
    # incomplete run: open orphan leg is reported with its accrued dividends up to the last processed session
    inp2 = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, divs={("XX", 62): 1.0}, missing={"XX": [61, 62, 63]})
    r2 = run_account(inp2)
    assert r2["status"] == "incomplete_unresolved_orphan"
    lg2 = leg_table(r2, inp2.cal, flagged={"XX"})
    ox = lg2[lg2.ticker == "XX"].iloc[0]
    assert ox["open_leg_run_incomplete"] and ox["dividend_cash"] != 0
    assert flagged_dividend_report(lg2).iloc[0]["note"] == "open leg, run incomplete"


# ---- T7: missing prices, orphans, K = 3, suspension -------------------------------------------------------------
def test_orphan_resolved_on_third_session_valid_close_is_processed():
    inp = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61, 62]})
    r = run_account(inp)
    p = pos0(r)
    assert r["status"] == "completed_with_resolved_orphan_events"
    assert p.orphan_event and not p.open
    assert [l.x_idx for l in p.legs if l.ticker == "YY"] == [61]       # independent leg exit
    assert [l.x_idx for l in p.legs if l.ticker == "XX"] == [63]       # orphan leg fills at the first real close
    assert max(l.stale_marks_total for l in p.legs) == 2               # at most two stale marks
    identity_ok(r)


def test_k3_third_consecutive_missing_session_halts_not_liquidates():
    inp = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61, 62, 63]})
    r = run_account(inp)
    assert r["status"] == "incomplete_unresolved_orphan" and r["halted_at"] == 63
    assert any(l.open for l in pos0(r).legs)                           # nothing resolved or liquidated by the halt


def test_m1_third_missing_session_halts_before_a_third_stale_mark_is_recorded():
    """Audit ruling m1: at most two stale marks; the K-th missing session creates no stale event and no stale ledger mark."""
    inp = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61, 62, 63]})
    r = run_account(inp)
    ev, L = r["events"], r["ledger"]
    stale_ev = ev[ev["type"] == "stale_mark"]
    assert list(stale_ev["idx"]) == [61, 62] and list(stale_ev["consecutive"]) == [1, 2]          # exactly two marks
    assert r["counters"].get("stale_mark") == 2 and max(l.stale_marks_total for l in pos0(r).legs) == 2
    hs = ev[ev["type"] == "hard_stop"]
    assert len(hs) == 1 and hs.iloc[0]["idx"] == 63 and r["halted_at"] == 63
    assert list(L.loc[L["stale"], "idx"]) == [61, 62]                                              # no stale-flagged row at 63
    assert 63 not in set(L["idx"]) and L["idx"].iloc[-1] == 62                                    # ledger ends at the last processed session
    assert not (ev["consecutive"].fillna(0) >= 3).any()
    identity_ok(r)


def test_m1_non_orphan_stale_leg_third_missing_session_also_halts_before_third_mark():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, missing={"XX": [55, 56, 57]}))
    assert r["status"] == "halted_incomplete" and r["halted_at"] == 57
    assert list(r["events"].query("type=='stale_mark'")["consecutive"]) == [1, 2]
    assert r["ledger"]["idx"].iloc[-1] == 56 and list(r["ledger"].query("stale")["idx"]) == [55, 56]
    identity_ok(r)


def test_m1_valid_close_on_the_third_session_is_processed_normally_orphan_and_non_orphan():
    # orphan leg: missing 61, 62, valid 63 -> filled at 63, two stale marks, no halt, ledger row for 63 exists and is clean
    r = run_account(make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61, 62]}))
    assert r["status"] == "completed_with_resolved_orphan_events" and r["halted_at"] is None
    lx = [l for l in pos0(r).legs if l.ticker == "XX"][0]
    assert lx.x_idx == 63 and lx.stale_marks_total == 2
    row = r["ledger"].set_index("idx").loc[63]
    assert not row["stale"] and not row["orphan"]
    # non-orphan stale leg: missing 55, 56, valid 57 -> no halt, counter reset, normal ledger row
    r2 = run_account(make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [55, 56]}))
    assert r2["status"] == "completed_with_resolved_orphan_events" and r2["halted_at"] is None
    assert list(r2["events"].query("type=='stale_mark'")["consecutive"]) == [1, 2]
    assert not r2["ledger"].set_index("idx").loc[57, "stale"]
    assert pos0(r2).exit_reason == "target" and not pos0(r2).open
    identity_ok(r2)


def test_m1_after_a_valid_close_the_missing_run_counter_restarts():
    # 2 missing, valid, 2 missing again: never three consecutive -> no halt
    r = run_account(make_inputs(z_by_idx={50: -2.5}, missing={"XX": [55, 56, 58, 59]}))
    assert r["halted_at"] is None and r["counters"].get("stale_mark") == 4
    assert list(r["events"].query("type=='stale_mark'")["consecutive"]) == [1, 2, 1, 2]


def test_stale_mark_never_used_as_fill_price_and_z_undefined():
    inp = make_inputs(z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61]})
    r = run_account(inp)
    lx = [l for l in pos0(r).legs if l.ticker == "XX"][0]
    assert lx.x_idx == 62 and lx.stale_marks_total == 1 and lx.x_price == 100.0


def test_entries_suspended_account_wide_while_orphan_or_stale_mark_exists():
    pairs = (PairSpec("YY|XX", "YY", "XX", 0.0, 1.0, 1), PairSpec("AA|BB", "AA", "BB", 0.0, 1.0, 2))
    inp = make_inputs(tickers=("YY", "XX", "AA", "BB"), pairs=pairs, z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61, 62]})
    s = pd.Series(1.0, index=inp.cal); s.iloc[62] = -2.5; s.iloc[63] = -2.5
    inp.z_override[("AA", "BB")] = s                              # AA|BB signals at 62 (during orphan) and 63 (cleared)
    r = run_account(inp)
    ev = r["events"]
    assert (ev["type"] == "entries_suspended_orphan").sum() >= 1
    entered = [p for p in r["positions"] if p.pair_id == "AA|BB"]
    assert len(entered) == 1 and entered[0].e_idx == 64            # signal at 63 (orphan resolved at 63): allowed
    assert r["counters"].get("entries_suspended_orphan", 0) >= 1
    # exits, borrow, dividends and retries continued: the orphan leg was resolved
    assert pos0(r).orphan_event and not pos0(r).open
    identity_ok(r)


def test_pending_entry_cancelled_when_orphan_appears_at_fill():
    pairs = (PairSpec("YY|XX", "YY", "XX", 0.0, 1.0, 1), PairSpec("AA|BB", "AA", "BB", 0.0, 1.0, 2))
    inp = make_inputs(tickers=("YY", "XX", "AA", "BB"), pairs=pairs, z_by_idx={50: -2.5, 60: 0.2}, missing={"XX": [61]})
    s = pd.Series(1.0, index=inp.cal); s.iloc[60] = -2.5
    inp.z_override[("AA", "BB")] = s                              # entry order at 60, fill at 61 when XX orphan appears
    r = run_account(inp)
    assert not [p for p in r["positions"] if p.pair_id == "AA|BB"]
    assert (r["events"].query("type=='entries_suspended_orphan'")["stage"] == "fill").any()


def test_forced_and_flatten_exit_missing_price_is_hard_stop():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, spinoff_ex={"YY": [80]}, missing={"XX": [79]}))
    assert r["status"] == "halted_incomplete"
    r = run_account(make_inputs(z_by_idx={50: -2.5}, period_last=100, win=(0, 150), missing={"YY": [100]}))
    assert r["status"] == "halted_incomplete"


def test_entry_fill_missing_price_cancels_whole_entry():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, missing={"XX": [51]}))
    assert not r["positions"] and r["counters"].get("entry_fill_unavailable") == 1


def test_unresolved_orphan_at_period_end_blocks_completed():
    inp = make_inputs(z_by_idx={50: -2.5}, period_last=100, win=(0, 150), missing={"XX": [100]})
    r = run_account(inp)
    assert r["status"] in ("halted_incomplete", "incomplete_unresolved_orphan")


# ---- T4: limits and accounting -----------------------------------------------------------------------------------------
def test_sizing_rounded_traded_shares_and_realised_ratio():
    r = run_account(make_inputs(z_by_idx={50: -2.5}, beta=1.5))
    p = pos0(r)
    ly, lx = p.legs
    assert ly.n_traded == int(100_000 / 2.5 / 100) and lx.n_traded == int(1.5 * 40_000 / 100)
    assert abs(ly.q) * 100 <= 40_000 and abs(lx.q) * 100 <= 60_000


def test_net_cap_rejects_third_same_direction_high_beta_pair_using_rounded_quantities():
    # one beta=2.3 long-spread pair has net -3.94% of equity; two = -7.9% (allowed); a third would be -11.8% > 10%
    pairs = tuple(PairSpec(f"Y{k}|X{k}", f"Y{k}", f"X{k}", 0.0, 2.3, k) for k in (1, 2, 3))
    tk = tuple(t for p in pairs for t in (p.ticker_y, p.ticker_x))
    inp = make_inputs(tickers=tk, pairs=pairs, z_by_idx={50: -2.5})
    for p in pairs[1:]:
        inp.z_override[(p.ticker_y, p.ticker_x)] = inp.z_override[("Y1", "X1")]
    r = run_account(inp)
    assert len(r["positions"]) == 2 and r["counters"].get("limit_net") == 1


def test_ticker_in_use_and_slot_limits():
    pairs = (PairSpec("YY|XX", "YY", "XX", 0.0, 1.0, 1), PairSpec("YY|BB", "YY", "BB", 0.0, 1.0, 2))
    inp = make_inputs(tickers=("YY", "XX", "BB"), pairs=pairs, z_by_idx={50: -2.5})
    inp.z_override[("YY", "BB")] = inp.z_override[("YY", "XX")]
    r = run_account(inp)
    assert len(r["positions"]) == 1 and r["counters"].get("ticker_in_use_by_open_position") == 1


def test_accounting_identity_and_equity_continuity_across_period_boundary():
    inp = make_inputs(z_by_idx={50: -2.5, 56: 0.2, 120: 2.4}, win=(0, 190), period_last=199,
                      divs={("XX", 54): 0.3, ("YY", 125): 0.2},
                      price={"YY": 100 + np.sin(np.arange(200) / 5.0), "XX": 100 + np.cos(np.arange(200) / 7.0)})
    r = run_account(inp)
    identity_ok(r)
    L = r["ledger"]
    assert abs(L["equity"].iloc[-1] - (L["cash"].iloc[-1])) < 1e-9 and r["status"] == "completed"
    tr = trade_table(r, leg_table(r, inp.cal, set()), inp.cal)
    assert tr["net_pnl"].sum() == pytest.approx(L["equity"].iloc[-1] - 1_000_000.0, abs=1e-6)


def test_determinism_two_identical_runs_equal():
    a = run_account(make_inputs(z_by_idx={50: -2.5, 56: 0.2}))
    b = run_account(make_inputs(z_by_idx={50: -2.5, 56: 0.2}))
    pd.testing.assert_frame_equal(a["ledger"], b["ledger"])
    pd.testing.assert_frame_equal(a["events"], b["events"])


def test_zero_trade_path_and_window_without_pairs():
    r = run_account(make_inputs(windows=[WindowSpec("w0", "train", 0, 150, ())]))
    assert r["status"] == "completed" and not r["positions"]
    assert (r["ledger"]["equity"] == 1_000_000.0).all()
