import numpy as np
import pandas as pd
import pytest
from p4_synth import make_inputs
from engine_open import run_account
from runner_open import account_audit

def test_distinct_open_fills_signal_close_sizing_and_close_marks():
    n=12
    inp=make_inputs(n=n,win=(0,10),z_by_idx={0:3,2:0})
    op=inp.close.copy()
    op.loc[op.index[1],"YY"]=101.
    op.loc[op.index[3],"YY"]=99.
    r=run_account(inp,op)
    p=r["positions"][0]
    assert p.legs[0].n_traded==500
    assert (p.signal_idx,p.e_idx,p.closed_idx)==(0,1,3)
    assert (p.legs[0].e_price,p.legs[0].x_price)==(101,99)
    assert r["ledger"].pnl_price.iloc[[1,3]].to_list()==[500.,500.]
    audit=account_audit(r,inp,op)
    assert audit["max_abs_daily_cash_pnl_residual"]<1e-8

def test_open_entry_not_using_unknown_current_close():
    n=12
    inp=make_inputs(n=n,win=(0,10),z_by_idx={0:3,2:0},missing={"YY":[1]})
    op=inp.close.fillna(100.)
    r=run_account(inp,op)
    assert r["positions"][0].e_idx==1
    assert "stale_mark" in set(r["events"].type)
    assert account_audit(r,inp,op)["max_abs_daily_cash_pnl_residual"]<1e-8

def test_missing_open_not_replaced_by_known_close_and_orphan_is_retried():
    inp=make_inputs(n=12,win=(0,10),z_by_idx={0:3,2:0,6:-3})
    op=inp.close.copy()
    op.loc[op.index[[3,7]],"YY"]=np.nan
    r=run_account(inp,op)
    assert len(r["positions"])==1
    p=r["positions"][0]
    assert (p.intended_exit_idx,p.closed_idx)==(3,4)
    assert set(r["events"].type)>={"orphan_created","orphan_resolved","entry_fill_unavailable"}
    assert account_audit(r,inp,op)["max_abs_daily_cash_pnl_residual"]<1e-8

def test_dividends_belong_to_prior_holders_not_open_buyer():
    inp=make_inputs(n=12,win=(0,10),z_by_idx={0:-3,2:0},divs={("YY",1):2.,("YY",3):3.})
    op=inp.close.copy()
    r=run_account(inp,op)
    leg=r["positions"][0].legs[0]
    assert leg.div_events==[(3,1500.)]
    assert r["positions"][0].legs[1].borrow>0
    assert account_audit(r,inp,op)["max_abs_daily_cash_pnl_residual"]<1e-8

def test_spin_exit_due_before_ex_date_even_with_different_open_prices():
    inp=make_inputs(n=12,win=(0,10),z_by_idx={0:3},spinoff_ex={"YY":[9]})
    op=inp.close.copy(); op.loc[op.index[8],"YY"]=98.
    r=run_account(inp,op)
    p=r["positions"][0]
    assert r["status"]=="completed"
    assert (p.closed_idx,p.exit_reason,p.legs[0].x_price)==(8,"forced_spinoff",98.)
    op.loc[op.index[8],"YY"]=np.nan
    assert run_account(inp,op)["status"]=="halted_incomplete"

def test_open_grid_must_align_exactly():
    inp=make_inputs(n=12,win=(0,10))
    with pytest.raises(ValueError,match="account grid"):
        run_account(inp,inp.close.iloc[1:].copy())
