"""Regression guards: Phase 4 must not alter frozen Phase 1-3 artefacts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def test_frozen_dividend_units_and_config_and_pool_unchanged():
    assert sha("src/statarb/data/dividend_units.py") == "0f7a4af107a0883abcccd3a5211197c047a0fa765c2d54ec954b6662628f36c0"
    man = json.loads((ROOT / "results/phase3b/run_manifest.json").read_text())
    assert sha("config/config.yaml") == man["inputs_sha256_after"]["config/config.yaml"]
    assert sha("results/phase3b/candidate_pool.csv") == man["candidate_pool_sha256"]


def test_phase4_does_not_import_or_modify_selection_or_dividend_classifier():
    for p in (ROOT / "src/statarb").glob("backtest/*.py"):
        t = p.read_text()
        assert "dividend_units import" not in t and "statarb.selection" not in t
    for p in (ROOT / "src/statarb").glob("strategy/*.py"):
        assert "dividend_units import" not in p.read_text()


# ---- audit MJ-3: registry correction is append-only, truthful and consistent with the published files --------------------
def test_published_baseline_outputs_match_their_run_manifests():
    for u in ("primary", "expanded"):
        d = ROOT / "results/phase4" / u
        man = json.loads((d / "run_manifest.json").read_text())
        assert man["status"] == "completed" and man["published_as_final"]
        for name, h in man["output_sha256"].items():
            assert sha(f"results/phase4/{u}/{name}") == h, name


def test_registry_correction_is_append_only_states_two_rounds_and_does_not_overclaim():
    reg = ROOT / "results/phase4_registry.jsonl"
    raw = reg.read_bytes().splitlines()
    rows = [json.loads(x) for x in raw]
    assert len(rows) == 4
    ex = [r for r in rows if r.get("run_id") and "record_type" not in r]
    assert [r["universe"] for r in ex] == ["primary", "expanded"] and all(r["configurations_examined"] == 1 for r in ex)   # records 1-2 untouched
    corr = rows[3]
    assert corr["record_type"] == "registry_correction" and corr["execution_rounds_total"] == 2 and corr["distinct_configurations_examined"] == 1
    assert [c["sha256_of_line"] for c in corr["corrects_records"]] == [hashlib.sha256(x).hexdigest() for x in raw[:2]]   # corrects lines 1-2 exactly
    first = rows[2]
    assert first["record_type"] == "unregistered_execution_round" and first["execution_round"] == 1 and first["run_id"] is None
    assert first["round1_config_sha256"] == "not recorded" and first["round1_code_sha256"] == "not recorded"
    # hashes claimed to match are verified against the published files today; trades/legs are declared unavailable and non-matching
    for f, v in first["verified_matching_hashes"]["files"].items():
        assert v["equal"] and v["round1_recorded_sha256"] == v["published_round2_sha256"] == sha(f"results/phase4/{f}")
    un = first["unavailable_files"]
    assert sorted(un["files"]) == ["expanded/legs.csv", "expanded/trades.csv", "primary/legs.csv", "primary/trades.csv"]
    assert "cannot be independently compared" in un["statement"] and "No claim is made that these files were identical" in un["statement"]
    for f, v in un["recorded_hashes_not_matching"].items():
        assert not v["equal"] and v["round1_recorded_sha256"] != v["published_round2_sha256"] == sha(f"results/phase4/{f}")
    assert (ROOT / "results/phase4_execution_history.md").is_file()
