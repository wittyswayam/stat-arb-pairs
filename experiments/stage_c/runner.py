"""Exploratory Stage C, isolated output. Run as: PYTHONPATH=src python experiments/stage_c/runner.py primary."""
from argparse import ArgumentParser
from dataclasses import replace
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import json
import os
import platform
import shutil
import tempfile

import numpy as np
import pandas as pd
from filelock import FileLock

from engine_c import run_account as run_variant
from statarb.backtest.engine import run_account, PairSpec
from statarb.backtest.phase4_run import build_reports, compute_metrics, load_inputs, _jsonable
from statarb.config import load_config
from statarb.experiments.phase6 import load_spec, restrict, sha, snapshot
from statarb.selection.pool import build_pool
from statarb.strategy import rules
from statarb.strategy.phase4_config import load_phase4_config

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).parent
KEY = ["universe", "window_id", "pair_id"]
SPANS = {"train","validation"}
BASE_ENGINE = "49ba91c035c2c1226243c89dae240b8ccc358cbdbca9a1e8f4c08d0eb4acb8e5"
SLIP_GRID = tuple(i*2.5 for i in range(13))
RANDOM_DRAWS = 32
U_CODES = {"primary":0, "expanded":1}
RUNTIME = {"python":platform.python_version(), **{p:version(p) for p in ("numpy","pandas","statsmodels","scipy","filelock")}}

def extra_sources(root):
    paths = {}
    for folder, names in {"phase3a":("johansen_results.csv", "spread_diagnostics.csv"), "phase3b":("economic_filters.csv",)}.items():
        manifest = root/"results"/folder/"run_manifest.json"
        m = json.loads(manifest.read_text())
        paths[str(manifest.relative_to(root))] = sha(manifest)
        for n in names:
            p = manifest.with_name(n)
            value = sha(p)
            if value != m["output_sha256"][n]:
                raise RuntimeError(f"source differs from frozen manifest: {n}")
            paths[str(p.relative_to(root))] = value
    return paths

def identities(root, base, universe):
    a = root/"results/phase6/stage_a"/universe/"baseline"
    b = root/"results/phase6/stage_b"/universe/"random_0000"/"manifest.json"
    files = [a/"manifest.json",a/"trades.csv",b,*sorted(POLICY.glob("*.py")),POLICY/"DESIGN.md"]
    anchors = json.loads((a/"manifest.json").read_text())
    for name in ("trades.csv","ledger_daily.csv","events.csv","legs.csv","metrics.json"):
        if sha(a/name) != anchors["output_sha256"][name]:
            raise RuntimeError(f"Stage A baseline hash mismatch: {name}")
        files.append(a/name)
    current = snapshot(root, base)
    if current["src/statarb/backtest/engine.py"] != BASE_ENGINE:
        raise RuntimeError("Frozen engine changed")
    ctrl = json.loads(b.read_text())
    if ctrl["runtime"] != RUNTIME or any(ctrl["input_sha256"].get(k)!=h for k,h in current.items()):
        raise RuntimeError("Execution runtime or frozen source does not match verified Stage B")
    return current | extra_sources(root) | {str(p.relative_to(root)):sha(p) for p in files}

def alternative(windows, ef, jo, kp, cfg, gate):
    candidate=ef[ef["eligible"].eq(True)].merge(jo[KEY+["status","rank0_rejected_95"]],on=KEY,how="left",validate="one_to_one")
    candidate=candidate[candidate["status"].eq("ok") & candidate["rank0_rejected_95"].eq(True)]
    if gate=="johansen_kpss":
        candidate=candidate.merge(kp[KEY+["kpss_status","kpss_statistic","kpss_crit_5"]],on=KEY,how="left",validate="one_to_one")
        candidate=candidate[candidate.kpss_status.eq("ok") & np.isfinite(candidate.kpss_statistic)
                            & np.isfinite(candidate.kpss_crit_5) & candidate.kpss_statistic.le(candidate.kpss_crit_5)]
    out=[]
    for w in windows:
        eligible=candidate[candidate.window_id.eq(w.window_id)]
        pool,_=build_pool(eligible,cfg["selection"]["max_pairs"],cfg["selection"]["max_pairs_per_ticker"])
        rows=pool[["pair_id","pool_rank"]].merge(eligible,on="pair_id",how="left",validate="one_to_one")
        out.append(replace(w,pairs=tuple(PairSpec(r.pair_id,r.ticker_y,r.ticker_x,float(r.ols_alpha_3a),float(r.ols_beta_3a),int(r.pool_rank))
                                         for r in rows.itertuples())))
    return out

def leave_out(windows, pair=None, window=None):
    if (pair is None)==(window is None):
        raise ValueError("specify one pair or one window")
    return [replace(w,pairs=() if w.window_id==window else tuple(p for p in w.pairs if p.pair_id!=pair)) for w in windows]

def schedule_random(inp, trades, draw):
    seed=[42,U_CODES[inp.universe],6,draw]
    rng=np.random.default_rng(np.random.SeedSequence(seed))
    last={p.name:p.last_idx for p in inp.periods}
    cfg=inp.cfg["corporate_actions"]
    schedule={}; assignments=[]
    for w in inp.windows:
        for p in sorted(w.pairs,key=lambda p:p.pair_id):
            frozen=trades[trades.window_id.eq(w.window_id) & trades.pair_id.eq(p.pair_id)].sort_values("entry_idx")
            if frozen.empty: continue
            directions=np.array([{"long_spread":1,"short_spread":-1}[d] for d in frozen.direction],dtype=int)
            blackouts={i for tk in (p.ticker_y,p.ticker_x) for ex in inp.spinoff_ex_idx.get(tk,())
                       for i in rules.entry_fill_blackout(ex,int(cfg["entry_blackout_days"]),int(cfg["flatten_lead_days"]))}
            available=[i for i in range(w.start_idx,min(w.end_idx,last[w.period]-1))
                       if i+1 not in blackouts]
            n=min(len(available),len(directions))
            dates=np.sort(rng.choice(available,size=n,replace=False)).tolist()
            dirs=rng.permutation(directions)[:n].tolist()
            schedule.update({(w.window_id,p.pair_id,i):d for i,d in zip(dates,dirs,strict=True)})
            assignments.append(dict(window=w.window_id,pair=p.pair_id,period=w.period,eligible_dates=len(available),
                                    target=len(directions),scheduled=[dict(signal_idx=i,direction=d) for i,d in zip(dates,dirs,strict=True)]))
    return seed,schedule,assignments

def make_cases(inp, root, source_cfg):
    u=inp.universe
    yield "baseline_parity", "parity", inp, {}, {}
    yield "lag2_close", "execution", inp, {"lag":2}, {}
    yield "rolling_126_entry_freeze", "hedge", inp, {"rolling":126}, {}
    yield "close_at_next_execution_if_deselected", "deselection", inp, {"close_deselected":True}, {}
    ef=pd.read_csv(root/"results/phase3b/economic_filters.csv").query("universe == @u and period in @SPANS")
    jo=pd.read_csv(root/"results/phase3a/johansen_results.csv").query("universe == @u and period in @SPANS")
    kp=pd.read_csv(root/"results/phase3a/spread_diagnostics.csv").query("universe == @u and period in @SPANS")
    for gate in ("johansen","johansen_kpss"):
        ws=alternative(inp.windows,ef,jo,kp,source_cfg,gate)
        yield "selection_"+gate, "selection", replace(inp,windows=ws), {}, {"gate":gate}
    for b in SLIP_GRID:
        cfg=deepcopy(inp.cfg); cfg["costs"]["slippage_bps_per_side"]=b
        yield f"slippage_{b:04.1f}bp", "slippage", replace(inp,cfg=cfg), {}, {"slippage_bps":b}
    for pair in sorted({p.pair_id for w in inp.windows for p in w.pairs}):
        slug=pair.replace("|","__")
        yield f"omit_pair_{slug}", "leave_pair", replace(inp,windows=leave_out(inp.windows,pair=pair)), {}, {"omitted":pair}
    for w in inp.windows:
        if w.pairs:
            yield f"omit_window_{w.window_id}", "leave_window", replace(inp,windows=leave_out(inp.windows,window=w.window_id)), {}, {"omitted":w.window_id}
    trades=pd.read_csv(root/"results/phase6/stage_a"/u/"baseline/trades.csv")
    if set(trades.period)-SPANS: raise RuntimeError("invalid conditioning period")
    for draw in range(RANDOM_DRAWS):
        seed,schedule,assign=schedule_random(inp,trades,draw)
        yield f"random_entry_{draw:02d}", "random_timing", inp, {"random_entries":schedule}, {"seed":seed,"assignments":assign}

def csv_bytes(frame):
    return frame.to_csv(index=False).encode()

def stage_one(root, name, kind, inp, extras, options, meta, identity, base):
    out=root/"results/phase6/stage_c"/inp.universe/name
    out.parent.mkdir(parents=True,exist_ok=True)
    identity_fields=dict(universe=inp.universe,scenario=name,kind=kind,scope="train_validation_only",source_sha256=identity,runtime=RUNTIME)
    expected={"ledger_daily.csv","events.csv","trades.csv","legs.csv","flagged.csv","recon.csv","metrics.json"}
    with FileLock(str(out.parent/f".{name}.lock"),timeout=10):
        if out.exists():
            m=json.loads((out/"manifest.json").read_text())
            if (any(m.get(k)!=v for k,v in identity_fields.items()) or set(m["output_sha256"])!=expected or
                    {p.name for p in out.iterdir()}!=expected|{"manifest.json"} or
                    any(sha(out/n)!=h for n,h in m["output_sha256"].items())):
                raise RuntimeError(f"invalid or changed Stage C checkpoint {name}")
            return m["status"]
        if any(p.name not in SPANS for p in inp.periods) or any(w.period not in SPANS or w.end_idx>inp.end_idx for w in inp.windows):
            raise RuntimeError("non-train/validation EngineInputs")
        res=(run_variant(inp,**options) if kind in {"parity","execution","hedge","deselection","random_timing"} else run_account(inp))
        rep=build_reports(res,inp,extras,root,inp.cfg)
        metrics=compute_metrics(res,inp,extras,rep,inp.cfg)
        metrics["evaluation_note"]="Exploratory Stage C; train/validation only; descriptive and not for tuning."
        if set(res["ledger"].period)-SPANS or (res["ledger"].idx>inp.end_idx).any() or set(metrics["spans"])-SPANS-{"all_periods"}:
            raise RuntimeError("holdout leakage in Stage C")
        frames={"ledger_daily":res["ledger"],"events":res["events"],**{k:rep[k] for k in ("trades","legs","flagged","recon")}}
        if kind=="parity":
            a=root/"results/phase6/stage_a"/inp.universe/"baseline"
            for k,frame in frames.items():
                pd.testing.assert_frame_equal(pd.read_csv(a/(k+".csv")),pd.read_csv(__import__("io").StringIO(frame.to_csv(index=False))),
                                              check_exact=False,atol=1e-8,rtol=1e-10)
            def same(a,b):
                if isinstance(a,dict): return isinstance(b,dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
                if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
                if isinstance(a,float) and isinstance(b,(float,int)): return np.isclose(a,b,rtol=1e-10,atol=1e-8)
                return a==b
            frozen=json.loads((a/"metrics.json").read_text())
            del frozen["evaluation_note"]
            assert same(frozen,{k:v for k,v in _jsonable(metrics).items() if k!="evaluation_note"})
            if res["status"]!="completed": raise RuntimeError("baseline parity not completed")
        stage=Path(tempfile.mkdtemp(prefix=f".{name}_",dir=out.parent))
        try:
            for k,f in frames.items(): (stage/(k+".csv")).write_bytes(csv_bytes(f))
            (stage/"metrics.json").write_text(json.dumps(_jsonable(metrics),indent=2,allow_nan=False)+"\n")
            if identities(root,base,inp.universe)!=identity: raise RuntimeError("frozen inputs or Stage C source changed")
            assignment=[dict(window=w.window_id,period=w.period,pairs=[vars(p) for p in w.pairs]) for w in inp.windows if w.pairs]
            m=identity_fields|dict(status=res["status"],halt_detail=res["halt_detail"],config=inp.cfg,
                windows=assignment,extras=meta,options={k:v for k,v in options.items() if k!="random_entries"},
                output_sha256={p.name:sha(p) for p in sorted(stage.iterdir())})
            (stage/"manifest.json").write_text(json.dumps(_jsonable(m),indent=2,allow_nan=False)+"\n")
            os.rename(stage,out)
        finally:
            if stage.exists(): shutil.rmtree(stage)
    return res["status"]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("universe",choices=tuple(U_CODES))
    p.add_argument("--parity-only",action="store_true")
    args=p.parse_args()
    root=ROOT
    spec=load_spec(root)
    c4=root/"config/phase4.yaml"
    if sha(c4)!=spec["baseline_sha256"]: raise RuntimeError("frozen baseline configuration changed")
    cfg=load_config(root/"config/config.yaml")
    base=load_phase4_config(c4,cfg)
    identity=identities(root,base,args.universe)
    inp,ex=restrict(*load_inputs(root,args.universe,base),base)
    # Truncate every panel before handing it to the Stage C account, including rolling/benchmark inputs.
    n=inp.end_idx+1
    inp=replace(inp,cal=inp.cal[:n],**{attr:getattr(inp,attr).iloc[:n] for attr in ("close","signal","dividends","traded_close","traded_reliability")})
    ex=ex|{k:ex[k].iloc[:n] for k in ("adj","close","div")}|{"spin":{k:[i for i in v if i<n] for k,v in ex["spin"].items()}}
    for name,kind,arm,opts,meta in make_cases(inp,root,cfg):
        status=stage_one(root,name,kind,arm,ex,opts,meta,identity,base)
        print(args.universe,name,status,flush=True)
        if args.parity_only: break
if __name__=="__main__": main()
