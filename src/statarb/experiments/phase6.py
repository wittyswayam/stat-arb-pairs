"""Frozen Phase 6 Stage A runner; no Phase 4 publication or test-period execution."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import os
import tempfile
import shutil
import yaml
import pandas as pd
from statarb.config import load_config
from statarb.strategy.phase4_config import load_phase4_config
from statarb.backtest.phase4_run import load_inputs, input_files, build_reports, compute_metrics, _jsonable
from statarb.backtest.engine import run_account

SPEC_HASH = '1ec563929e8632c022506d78d9e3b29b38dbedc5a5c781e075947e9ce37d07d2'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_spec(root):
    p = root / 'config/phase6.yaml'
    if sha(p) != SPEC_HASH:
        raise ValueError('Phase 6 specification differs from frozen revision 1')
    return yaml.safe_load(p.read_text())

def scenario_config(base, spec, scenario_id):
    arm = next(s for s in spec['scenarios'] if s['id'] == scenario_id)
    cfg = deepcopy(base)
    for key, value in arm['overrides'].items():
        section, field = key.split('.')
        cfg[section][field] = value
    return cfg

def restrict(inp, extras, cfg):
    periods = [p for p in inp.periods if p.name in ('train', 'validation')]
    end = periods[-1].last_idx
    windows = [w for w in inp.windows if w.period in ('train', 'validation')]
    if any(w.end_idx > end for w in windows):
        raise ValueError('window exceeds validation boundary')
    ex = dict(extras, wtab=extras['wtab'][extras['wtab']['period'].isin(['train','validation'])])
    return replace(inp, cfg=cfg, periods=periods, windows=windows, end_idx=end), ex

def snapshot(root, cfg):
    paths = set(input_files(root, cfg).values())
    paths.update(root / p for p in ('config/phase6.yaml','config/phase4.yaml.sha256','results/phase3b/run_manifest.json','data/processed/volume.csv'))
    paths.update((root / 'src').rglob('*.py'))
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths)}

def run_stage_a(root, universe, scenario_id):
    root = Path(root).resolve()
    spec = load_spec(root)
    if universe not in spec['universes']:
        raise ValueError('unknown universe')
    base_path = root / 'config/config.yaml'
    manifest = json.loads((root / 'results/phase3b/run_manifest.json').read_text())
    if sha(base_path) != manifest['inputs_sha256_after']['config/config.yaml']:
        raise ValueError('base configuration provenance mismatch')
    base = load_phase4_config(root / 'config/phase4.yaml', load_config(base_path))
    if sha(root / 'config/phase4.yaml') != spec['baseline_sha256']:
        raise ValueError('baseline hash mismatch')
    cfg = scenario_config(base, spec, scenario_id)
    out = root / 'results/phase6/stage_a' / universe / scenario_id
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    before = snapshot(root, base)
    inp, ex = restrict(*load_inputs(root, universe, base), cfg)
    res = run_account(inp)
    rep = build_reports(res, inp, ex, root, cfg)
    metrics = compute_metrics(res, inp, ex, rep, cfg)
    metrics['evaluation_note'] = 'Exploratory train/validation only; no parameter selection or profitability claim.'
    if 'test' in metrics['spans'] or (res['ledger']['idx'] > inp.end_idx).any():
        raise RuntimeError('test-period execution detected')
    stage = Path(tempfile.mkdtemp(prefix='.stage_', dir=out.parent))
    try:
        for name, frame in {'ledger_daily':res['ledger'], 'events':res['events'], **{k:rep[k] for k in ('trades','legs','flagged','recon')}}.items():
            frame.to_csv(stage / (name+'.csv'), index=False)
        (stage/'metrics.json').write_text(json.dumps(_jsonable(metrics), indent=2))
        after = snapshot(root, base)
        if before != after:
            raise RuntimeError('inputs or code changed')
        record = dict(universe=universe, scenario=scenario_id, status=res['status'], config=cfg, inputs_and_code_sha256=before, output_sha256={p.name:sha(p) for p in stage.iterdir()})
        (stage/'manifest.json').write_text(json.dumps(_jsonable(record), indent=2))
        os.rename(stage, out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return out
