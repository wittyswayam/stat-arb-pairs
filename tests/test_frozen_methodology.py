"""The dividend-unit classification methodology is frozen (approved). Any change to it must be a new, explicit decision."""
import hashlib
import json
from pathlib import Path

from statarb.config import load_config

ROOT = Path(__file__).resolve().parents[1]
FROZEN = json.loads((ROOT / "config" / "frozen_methodology.json").read_text())


def test_classifier_source_unchanged():
    h = hashlib.sha256((ROOT / FROZEN["file"]).read_bytes()).hexdigest()
    assert h == FROZEN["sha256"]


def test_parameters_unchanged():
    cfg = load_config(ROOT / "config" / "config.yaml")
    assert cfg["corporate_actions"]["unit_assessment"] == FROZEN["unit_assessment"]
    assert cfg["corporate_actions"]["independent_validation"] == FROZEN["independent_validation"]
    assert cfg["corporate_actions"]["unit_assessment"]["frozen"] is True


def test_r2_record_matches_r2_source_and_r1_is_still_the_default():
    import hashlib
    import inspect
    import json
    from pathlib import Path
    from statarb.data import clean
    root = Path(__file__).resolve().parents[1]
    rec = json.loads((root / "config" / "frozen_methodology_r2.json").read_text())
    assert rec["status"].startswith("PROPOSED")
    for f, h in rec["files"].items():
        assert hashlib.sha256((root / f).read_bytes()).hexdigest() == h
    assert rec["baseline_sha256"] == json.loads((root / "config" / "frozen_methodology.json").read_text())["sha256"]
    assert inspect.signature(clean.clean_panel).parameters["classifier_revision"].default == "r1"
    assert inspect.signature(clean.process_ticker).parameters["classifier_revision"].default == "r1"
