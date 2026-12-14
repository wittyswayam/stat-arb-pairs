from pathlib import Path
from types import SimpleNamespace
import pytest
from statarb.experiments.phase6 import load_spec, scenario_config, restrict
from statarb.backtest.engine import PeriodSpec, WindowSpec

ROOT = Path(__file__).resolve().parents[1]

def test_frozen_spec_and_isolation():
    spec = load_spec(ROOT)
    assert len(spec['scenarios']) == len({s['id'] for s in spec['scenarios']}) == 28
    base = {'signal': {'entry_z': 2.0}}
    assert scenario_config(base, spec, 'entry_z_1.5')['signal']['entry_z'] == 1.5
    assert base['signal']['entry_z'] == 2.0

def test_modified_spec_refused(tmp_path):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/phase6.yaml').write_text('scope: changed')
    with pytest.raises(ValueError):
        load_spec(tmp_path)
