from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from engine_c import run_account, rolling_definition
from runner import alternative, leave_out, schedule_random
from p4_synth import make_inputs, base_cfg
from statarb.backtest.engine import WindowSpec, run_account as frozen

def test_default_is_full_account_parity():
    inp=make_inputs(z_by_idx={0:3,2:0,10:-3,11:5,20:3},spinoff_ex={"YY":[30]},divs={("XX",22):1})
    a,b=frozen(inp),run_account(inp)
    pd.testing.assert_frame_equal(a["ledger"],b["ledger"])
    pd.testing.assert_frame_equal(a["events"],b["events"])
    assert a["status"]==b["status"]=="completed"

def test_lag2_entry_exit_prices_and_pending_reservation():
    n=30
    inp=make_inputs(n=n,win=(0,27),z_by_idx={0:3,1:3,3:0},price={"YY":100+np.arange(n),"XX":100+np.arange(n)/2})
    r=run_account(inp,lag=2)
    assert r["status"]=="completed" and len(r["positions"])==1
    p=r["positions"][0]
    assert (p.signal_idx,p.e_idx,p.closed_idx,p.exit_reason)==(0,2,5,"target")
    assert [l.e_price for l in p.legs]==[102,101]
    assert [l.x_price for l in p.legs]==[105,102.5]
    assert p.legs[0].n_traded==500  # signal-close price, not the later fill price
    assert (r["events"].type=="already_held").any()

def test_lag2_time_stop_exit_at_age_60():
    r=run_account(make_inputs(z_by_idx={0:3}),lag=2)
    p=r["positions"][0]
    assert (p.e_idx,p.closed_idx,p.exit_reason)==(2,62,"time_stop")

def test_lag2_pending_target_cannot_break_flatten_deadline():
    r=run_account(make_inputs(n=12,win=(0,11),z_by_idx={0:3,10:0}),lag=2)
    p=r["positions"][0]
    assert (p.closed_idx,p.exit_reason)==(11,"period_flatten")

def test_lag2_spin_off_deadline_and_blackout_use_actual_fill():
    r=run_account(make_inputs(n=30,win=(0,28),z_by_idx={0:3,16:3},spinoff_ex={"YY":[20]}),lag=2)
    p=r["positions"][0]
    assert r["status"]=="completed" and len(r["positions"])==1
    assert (p.closed_idx,p.exit_reason)==(19,"forced_spinoff")
    # Independent signal during the fill blackout must not enter.
    r=run_account(make_inputs(n=30,win=(0,28),z_by_idx={16:3},spinoff_ex={"YY":[20]}),lag=2)
    assert not r["positions"] and "spinoff_blackout" in set(r["events"].type)

def test_lag2_exit_orphan_retries_at_next_available_close():
    inp=make_inputs(n=30,win=(0,28),z_by_idx={0:3,3:0},missing={"YY":[5]})
    r=run_account(inp,lag=2)
    p=r["positions"][0]
    assert p.intended_exit_idx==5 and p.closed_idx==6
    assert {x.type for x in r["events"].itertuples()} >= {"orphan_created","orphan_resolved"}

def test_lag2_never_enters_after_end_of_window():
    r=run_account(make_inputs(n=20,win=(0,10),z_by_idx={9:3,10:3}),lag=2)
    assert not r["positions"] and set(r["events"].type)=={"fill_outside_window"}

def test_deselection_and_reselection_use_next_close_and_preserve_capacity():
    inp=make_inputs(n=30,win=(0,8),z_by_idx={0:3})
    w=inp.windows[0]
    n=WindowSpec("w1","train",9,18,())
    r=run_account(replace(inp,windows=[w,n]),close_deselected=True)
    p=r["positions"][0]
    assert (p.closed_idx,p.exit_reason)==(10,"deselected")
    r=run_account(replace(inp,windows=[w,replace(n,pairs=w.pairs)]),close_deselected=True)
    p=r["positions"][0]
    assert (p.closed_idx,p.exit_reason)==(20,"deselected")

def test_rolling_is_causal_and_historical_coefficients_are_frozen_at_signal():
    n=180
    x=np.arange(n)*.003+4; y=.5+1.15*x+np.sin(np.arange(n)*.2)*.01
    inp=make_inputs(n=n,win=(126,170),price={"YY":np.exp(y),"XX":np.exp(x)})
    p=inp.windows[0].pairs[0]
    fit,z=rolling_definition(inp,p,140,126)
    assert fit.beta==pytest.approx(np.polyfit(x[14:140],y[14:140],1)[0])
    assert np.isfinite(z)
    changed=inp.signal.copy()
    changed.iloc[140:,0]*=1.5
    future=replace(inp,signal=changed)
    fit2,z2=rolling_definition(future,p,140,126)
    assert fit==fit2 and z2!=z
    changed.iloc[140,0]=inp.signal.iloc[140,0]
    assert rolling_definition(future,p,140,126)==(fit,z)

def test_leave_out_filters_assignments_without_backfill():
    inp=make_inputs()
    p=inp.windows[0].pairs[0]
    assert leave_out(inp.windows,pair=p.pair_id)[0].pairs==()
    assert leave_out(inp.windows,window="w0")[0].pairs==()
    assert inp.windows[0].pairs==(p,)

def test_alternative_gates_rerank_and_do_not_treat_missing_data_as_pass():
    inp=make_inputs()
    columns=["universe","window_id","pair_id","ticker_y","ticker_x","p_adj_bonferroni2","eligible","ols_alpha_3a","ols_beta_3a"]
    ef=pd.DataFrame([("primary","w0","A|B","A","B",.01,True,0.,1.),
                     ("primary","w0","A|C","A","C",.02,True,0.,1.),
                     ("primary","w0","C|D","C","D",.03,False,0.,1.)],columns=columns)
    jo=ef.iloc[:,:3].assign(status="ok",rank0_rejected_95=[False,True,True])
    kp=ef.iloc[:,:3].assign(kpss_status=["ok","missing","ok"],kpss_statistic=.1,kpss_crit_5=.4)
    cfg={"selection":{"max_pairs":20,"max_pairs_per_ticker":1}}
    assert [p.pair_id for p in alternative(inp.windows,ef,jo,kp,cfg,"johansen")[0].pairs]==["A|C"]
    assert alternative(inp.windows,ef,jo,kp,cfg,"johansen_kpss")[0].pairs==()

def test_random_timing_reproducibility_scope_and_direction_matching():
    inp=make_inputs(n=100,win=(0,90),spinoff_ex={"YY":[25]})
    trades=pd.DataFrame({"window_id":["w0"]*4,"pair_id":["YY|XX"]*4,"entry_idx":[3,4,5,6],
        "direction":["long_spread","short_spread","short_spread","short_spread"]})
    a=schedule_random(inp,trades,0); b=schedule_random(inp,trades,1)
    assert a==schedule_random(inp,trades,0) and a!=b
    assert sorted(a[1].values())==[-1,-1,-1,1]
    assert all(0<=idx+1<=90 and idx+1 not in range(20,25) for _,_,idx in a[1])
    r=run_account(inp,random_entries=a[1])
    assert all((p.window_id,p.pair_id,p.signal_idx) in a[1] for p in r["positions"])
