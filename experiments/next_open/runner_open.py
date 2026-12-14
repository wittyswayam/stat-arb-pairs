"""Frozen OHLC next-open runner; output isolated from all inherited cases."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
from filelock import FileLock

from engine_open import run_account
from statarb.backtest.phase4_run import build_reports, compute_metrics, load_inputs, _jsonable
from statarb.config import load_config
from statarb.data.clean import load_raw_frame
from statarb.experiments.phase6 import load_spec, restrict, sha
from statarb.strategy.phase4_config import load_phase4_config

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/stage_c"))
from runner import identities, RUNTIME

OUTPUTS={"opening_panel.csv","data_quality.json","account_audit.json","ledger_daily.csv",
         "events.csv","trades.csv","legs.csv","flagged.csv","close_vendor_reconciliation.csv","metrics.json"}

def opening_from_raw(inp, root):
    d=root/"data/raw/yahoo"
    path=d/"manifest.json"
    proc=root/"data/processed/processed_manifest.json"
    mask=root/"data/processed/filled_mask.csv"
    m=json.loads(path.read_text())
    pm=json.loads(proc.read_text())
    if (m["config_fingerprint"],m["created_utc"],m["source"])!=(pm["raw_config_fingerprint"],pm["raw_download_time_utc"],"yahoo"):
        raise RuntimeError("raw price vintage does not match processed close series")
    verified={str(p.relative_to(root)):sha(p) for p in (path,proc,mask)}
    rows={r["ticker"]:r for r in m["tickers"]}
    cand=sorted({tk for w in inp.windows for p in w.pairs for tk in (p.ticker_x,p.ticker_y)})
    filled=pd.read_csv(mask,index_col=0,parse_dates=True).reindex(inp.cal)
    if filled[cand].isna().any().any(): raise RuntimeError("incomplete filled-value mask")
    out=pd.DataFrame(np.nan,index=inp.cal,columns=inp.close.columns)
    evidence={}
    for tk in cand:
        rec=rows[tk]; f=d/rec["file"]
        digest=sha(f)
        if digest!=rec["sha256"]: raise RuntimeError(f"raw hash mismatch: {tk}")
        verified[str(f.relative_to(root))]=digest
        df=load_raw_frame(f).reindex(inp.cal)
        c=inp.close[tk]
        matched=c.notna() & ~filled[tk].astype(bool)
        if not matched.any(): raise RuntimeError(f"no authentic close overlaps: {tk}")
        if not np.allclose(df.close[matched],c[matched],atol=1e-10,rtol=1e-12):
            raise RuntimeError(f"raw vs processed unfilled close mismatch: {tk}")
        o=df.open; hi=df.high; lo=df.low
        valid=np.isfinite(o)&np.isfinite(hi)&np.isfinite(lo)&o.gt(0)&lo.gt(0)&hi.ge(lo)&o.ge(lo)&o.le(hi)&matched
        if not valid.any(): raise RuntimeError(f"no valid opens for required ticker {tk}")
        out[tk]=o.where(valid)
        evidence[tk]=dict(raw_sha256=digest,matched_close_rows=int(matched.sum()),valid_open_rows=int(valid.sum()),
                          unmatched_open_rows=int((matched&~valid).sum()),max_abs_close_difference=float((df.close[matched]-c[matched]).abs().max()))
    return out,verified,evidence

def account_audit(res, inp, opening):
    ledger=res["ledger"]
    if set(ledger.period)-{"train","validation"} or (ledger.idx>inp.end_idx).any():
        raise RuntimeError("holdout leakage in opening arm")
    expected_equity=ledger.pnl_price+ledger.pnl_div+ledger.pnl_cost+ledger.pnl_borrow
    residual=float((ledger.d_equity-expected_equity).abs().max())
    if residual>1e-7: raise RuntimeError("open account fails daily cash-P&L identity")
    last_eq=float(ledger.equity.iloc[-1])
    movements=0.; count=0
    for p in res["positions"]:
        assert p.e_idx==p.signal_idx+1
        for l in p.legs:
            assert l.e_price==opening[l.ticker].iat[l.e_idx]
            assert l.x_idx is None or l.x_price==opening[l.ticker].iat[l.x_idx]
            endpoint=l.mark if l.x_idx is None else l.x_price
            movements += l.q*(endpoint-l.e_price)+sum(cash for _,cash in l.div_events)-l.commission-l.slippage-l.borrow
            count+=1
    diff=abs(last_eq-res["initial_capital"]-movements)
    if res["status"] in {"completed","completed_with_resolved_orphan_events","reconciliation_failed"} and diff>1e-7:
        raise RuntimeError("open account max leg cash-P&L residual")
    return dict(max_abs_daily_cash_pnl_residual=residual,abs_leg_to_equity_residual=diff,verified_leg_fills=count,
                close_vendor_reconciliation_is_separate=True)

def main(universe):
    root=ROOT
    spec=load_spec(root)
    c4=root/"config/phase4.yaml"
    if sha(c4)!=spec["baseline_sha256"]: raise RuntimeError("frozen baseline configuration changed")
    cfg=load_phase4_config(c4,load_config(root/"config/config.yaml"))
    baseline=identities(root,cfg,universe)
    inp,ex=restrict(*load_inputs(root,universe,cfg),cfg)
    n=inp.end_idx+1
    inp=replace(inp,cal=inp.cal[:n],**{attr:getattr(inp,attr).iloc[:n] for attr in ("close","signal","dividends","traded_close","traded_reliability")})
    ex=ex|{k:ex[k].iloc[:n] for k in ("adj","close","div")}|{"spin":{k:[i for i in v if i<n] for k,v in ex["spin"].items()}}
    opening,raw_hash,evidence=opening_from_raw(inp,root)
    sources={str(p.relative_to(root)):sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))+[Path(__file__).parent/"DESIGN.md"]}
    provenance=dict(universe=universe,scenario="next_session_open",scope="train_validation_only",source_sha256=baseline|raw_hash|sources,runtime=RUNTIME)
    out=root/"results/phase6/stage_c_open"/universe/"next_session_open"
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out.parent/".next_session_open.lock"),timeout=10):
        if out.exists():
            m=json.loads((out/"manifest.json").read_text())
            if (any(m.get(k)!=v for k,v in provenance.items()) or set(m["output_sha256"])!=OUTPUTS or
                set(p.name for p in out.iterdir())!=OUTPUTS|{"manifest.json"} or any(sha(out/k)!=h for k,h in m["output_sha256"].items())):
                raise RuntimeError("existing opening checkpoint differs")
            print(universe,m["status"],"verified existing",flush=True)
            return
        res=run_account(inp,opening)
        audit=account_audit(res,inp,opening)
        rep=build_reports(res,inp,ex,root,cfg)
        metrics=compute_metrics(res,inp,ex,rep,cfg)
        metrics["evaluation_note"]="Next-session Open exploratory sensitivity only. Vendor close consistency and next-open accounting are separate checks."
        if set(metrics["spans"])-{"train","validation","all_periods"}: raise RuntimeError("holdout metrics")
        stage=Path(tempfile.mkdtemp(prefix=".open_",dir=out.parent))
        try:
            for name,frame in {"ledger_daily":res["ledger"],"events":res["events"],"trades":rep["trades"],"legs":rep["legs"],
                  "flagged":rep["flagged"],"close_vendor_reconciliation":rep["recon"]}.items():
                frame.to_csv(stage/(name+".csv"),index=False)
            opening.to_csv(stage/"opening_panel.csv",index=True,index_label="Date")
            for name,obj in {"metrics":metrics,"data_quality":evidence,"account_audit":audit}.items():
                (stage/(name+".json")).write_text(json.dumps(_jsonable(obj),indent=2,allow_nan=False)+"\n")
            assert set(p.name for p in stage.iterdir())==OUTPUTS
            current=identities(root,cfg,universe)|{k:sha(root/k) for k in raw_hash|sources}
            if current!=provenance["source_sha256"]: raise RuntimeError("data or code changed during execution")
            (stage/"manifest.json").write_text(json.dumps(provenance|dict(status=res["status"],halt_detail=res["halt_detail"],
                  config=cfg,output_sha256={p.name:sha(p) for p in sorted(stage.iterdir())}),indent=2,allow_nan=False)+"\n")
            os.rename(stage,out)
        finally:
            if stage.exists(): shutil.rmtree(stage)
    print(universe,res["status"],len(evidence),audit,flush=True)
if __name__=="__main__":
    p=ArgumentParser(description=__doc__); p.add_argument("universe",choices=("primary","expanded")); main(p.parse_args().universe)
