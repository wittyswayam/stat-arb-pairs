"""D21 (closure pass): run-history and rerun protection. Behavioural tests on synthetic project roots."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from statarb.backtest import phase4_run as R
from statarb.backtest.phase4_run import RerunRefused, run_universe
from p4_project import make_project

REPO = Path(__file__).resolve().parents[1]


def tree_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def auth(**over):
    a = {"universes": ["expanded"], "new_run_id": "run-2", "supersedes_run_ids": ["run-1"],
         "reason": "documented operational failure; deliberate second execution", "authorized_by": "project owner",
         "authorized_at": "2026-12-13T13:00:00+01:00"}
    a.update(over)
    return a


@pytest.fixture()
def done(tmp_path):
    root = make_project(tmp_path / "proj")
    r = run_universe(root, "expanded", "run-1")
    assert r["status"] == "completed"
    return root, Path(r["out"])


def registry_lines(root):
    return (root / "results/phase4_registry.jsonl").read_text().splitlines()


def test_deleted_output_directory_does_not_permit_a_silent_rerun(done):
    root, out = done
    before_reg = (root / "results/phase4_registry.jsonl").read_bytes()
    shutil.rmtree(out)
    with pytest.raises(RerunRefused, match="deleting the output directory does not authorize"):
        run_universe(root, "expanded", "run-fresh-id")                                  # even with a brand-new run id
    assert not out.exists() and not (root / "results/phase4_rerun").exists()
    assert (root / "results/phase4_registry.jsonl").read_bytes() == before_reg      # nothing appended
    assert not list((root / "results").rglob(".staging_*"))


def test_duplicate_run_identity_is_always_refused_even_with_authorization(done):
    root, out = done
    shutil.rmtree(out)
    with pytest.raises(RerunRefused, match="never reused"):
        run_universe(root, "expanded", "run-1")
    with pytest.raises(RerunRefused, match="never reused"):
        run_universe(root, "expanded", "run-1", rerun_authorization=auth(new_run_id="run-1"))


def test_attempted_overwrite_of_a_published_run_fails_and_leaves_it_untouched(done):
    root, out = done
    snap, reg = tree_hashes(out), (root / "results/phase4_registry.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        run_universe(root, "expanded", "run-2")
    assert tree_hashes(out) == snap and (root / "results/phase4_registry.jsonl").read_bytes() == reg


def test_output_present_but_registry_deleted_still_refuses_to_overwrite(done):
    root, out = done
    (root / "results/phase4_registry.jsonl").unlink()
    snap = tree_hashes(out)
    with pytest.raises(FileExistsError):
        run_universe(root, "expanded", "run-2")
    assert tree_hashes(out) == snap


def test_authorized_rerun_is_recorded_append_only_and_never_touches_the_published_run(done):
    root, out = done
    snap = tree_hashes(out)
    shutil.rmtree(out)                      # deliberately removed: the authorized rerun is still the only way forward
    prefix = registry_lines(root)
    r = run_universe(root, "expanded", "run-2", rerun_authorization=auth())
    assert r["status"] == "completed"
    new_out = Path(r["out"])
    assert new_out == root / "results/phase4_rerun/run-2/expanded" and (new_out / "metrics.json").is_file()
    assert not out.exists()                                                           # never recreated at the original path
    lines = registry_lines(root)
    assert lines[:len(prefix)] == prefix and len(lines) == len(prefix) + 3             # append-only: authorization, reservation, execution
    a, rv, e = json.loads(lines[-3]), json.loads(lines[-2]), json.loads(lines[-1])
    assert rv["record_type"] == "execution_reserved" and rv["run_id"] == "run-2" and rv["authorized_rerun"] is True
    assert a["record_type"] == "rerun_authorization" and a["supersedes_run_ids"] == ["run-1"] and a["new_run_id"] == "run-2"
    assert a["authorization"]["authorized_by"] == "project owner" and len(a["authorization_sha256"]) == 64
    assert e["record_type"] == "execution" and e["run_id"] == "run-2" and e["authorized_rerun"] is True
    assert e["execution_round"] == 2 and e["configurations_examined"] == 1
    # a rerun on identical inputs reproduces the original published results exactly (no overwrite, but comparable)
    for f in ("ledger_daily.csv", "trades.csv", "legs.csv", "events.csv", "metrics.json"):
        assert hashlib.sha256((new_out / f).read_bytes()).hexdigest() == snap[f]


def test_an_authorization_cannot_be_reused_and_a_third_run_needs_a_new_one(done, tmp_path):
    root, out = done
    f = tmp_path / "auth.json"
    f.write_text(json.dumps(auth()))
    run_universe(root, "expanded", "run-2", rerun_authorization=f)
    reg = (root / "results/phase4_registry.jsonl").read_bytes()
    with pytest.raises(RerunRefused):                                                  # same file, new run id: not the same run
        run_universe(root, "expanded", "run-3", rerun_authorization=f)
    with pytest.raises(RerunRefused, match="exactly the registered runs"):             # old supersedes list is now stale
        run_universe(root, "expanded", "run-3", rerun_authorization=auth(new_run_id="run-3"))
    assert (root / "results/phase4_registry.jsonl").read_bytes() == reg
    run_universe(root, "expanded", "run-3", rerun_authorization=auth(new_run_id="run-3", supersedes_run_ids=["run-1", "run-2"]))
    assert (root / "results/phase4_rerun/run-3/expanded").is_dir()


@pytest.mark.parametrize("bad, match", [
    ({"supersedes_run_ids": ["something-else"]}, "exactly the registered runs"),
    ({"supersedes_run_ids": []}, "non-empty list"),
    ({"universes": ["primary"]}, "does not cover"),
    ({"new_run_id": "other"}, "not 'run-2'"),
    ({"reason": "because"}, "at least 20 characters"),
    ({"authorized_by": ""}, "non-empty string"),
    ({"extra": 1}, "fields wrong"),
])
def test_invalid_authorizations_are_refused_and_nothing_is_written(done, bad, match):
    root, out = done
    reg = (root / "results/phase4_registry.jsonl").read_bytes()
    with pytest.raises(RerunRefused, match=match):
        run_universe(root, "expanded", "run-2", rerun_authorization=auth(**bad))
    assert (root / "results/phase4_registry.jsonl").read_bytes() == reg and not (root / "results/phase4_rerun").exists()


def test_authorization_missing_a_field_or_malformed_json_is_refused(done, tmp_path):
    root, _ = done
    a = auth(); del a["reason"]
    with pytest.raises(RerunRefused, match="missing"):
        run_universe(root, "expanded", "run-2", rerun_authorization=a)
    f = tmp_path / "bad.json"; f.write_text("{not json")
    with pytest.raises(RerunRefused, match="not valid JSON"):
        run_universe(root, "expanded", "run-2", rerun_authorization=f)


def test_authorization_for_a_universe_that_was_never_run_is_refused(done):
    root, _ = done
    with pytest.raises(RerunRefused, match="no registered execution to supersede"):
        run_universe(root, "primary", "run-2", rerun_authorization=auth(universes=["primary"]))


def test_the_other_universe_in_the_same_round_is_still_allowed(done):
    root, _ = done
    r = run_universe(root, "primary", "run-1")                                         # same run_id, other universe: same round
    assert Path(r["out"]).name == "primary"


def test_registry_history_guard_detects_truncation_alteration_and_garbage(tmp_path):
    hist = (REPO / "results/phase4_registry.jsonl").read_text().splitlines(keepends=True)[:4]
    assert len(hist) == 4
    reg = tmp_path / "r.jsonl"
    reg.write_text("".join(hist)); assert len(R.read_registry(reg)) == 4
    reg.write_text("".join(hist[:3]))
    with pytest.raises(RerunRefused, match="truncated"):
        R.read_registry(reg)
    reg.write_text(hist[0] + hist[1].replace("completed", "halted_x") + hist[2] + hist[3])
    with pytest.raises(RerunRefused, match="altered"):
        R.read_registry(reg)
    reg.write_text("".join(hist) + "{broken\n")
    with pytest.raises(RerunRefused, match="torn"):                                    # a malformed trailing record is never skipped
        R.read_registry(reg)


def test_the_real_published_registry_blocks_both_baseline_universes_without_authorization():
    rows = R.read_registry(REPO / "results/phase4_registry.jsonl")
    for u in ("primary", "expanded"):
        with pytest.raises(FileExistsError):                                            # published outputs exist in the repo
            R.check_rerun_guard(rows, REPO / "results", u, "p4-brand-new")
    # if the published outputs were deleted, the registry alone still refuses
    with pytest.raises(RerunRefused, match="already has registered"):
        R.check_rerun_guard(rows, Path("/nonexistent-results-root"), "primary", "p4-brand-new")


def test_command_line_refuses_a_second_run_and_accepts_an_authorized_one(tmp_path):
    root = make_project(tmp_path / "proj")
    script = REPO / "scripts/run_phase4.py"
    base = [sys.executable, "-B", str(script), "--root", str(root), "--universes", "expanded"]
    ok = subprocess.run(base + ["--run-id", "cli-1"], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr[-400:]
    shutil.rmtree(root / "results/phase4/expanded")
    bad = subprocess.run(base + ["--run-id", "cli-2"], capture_output=True, text=True)
    assert bad.returncode != 0 and "RerunRefused" in bad.stderr
    f = tmp_path / "a.json"
    f.write_text(json.dumps(auth(new_run_id="cli-2", supersedes_run_ids=["cli-1"])))
    good = subprocess.run(base + ["--run-id", "cli-2", "--rerun-authorization", str(f)], capture_output=True, text=True)
    assert good.returncode == 0, good.stderr[-400:]
    assert (root / "results/phase4_rerun/cli-2/expanded/metrics.json").is_file()
