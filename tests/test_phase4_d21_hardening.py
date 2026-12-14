"""D21 final hardening: (1) registry-history integrity cannot be bypassed by editing the first record; (2) the
reserve -> publish -> complete protocol survives interruption at every point; (3) concurrent executions cannot both be
authorized. Interruptions are real: a spawned child calls os._exit(137) at the injected point (no handler runs)."""
from filelock import FileLock
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from statarb.backtest import phase4_run as R
from statarb.backtest.phase4_run import RerunRefused, run_universe
from p4_project import make_project

REPO = Path(__file__).resolve().parents[1]
CTX = mp.get_context("spawn")


def lines(root):
    return (root / "results/phase4_registry.jsonl").read_text().splitlines()


def recs(root):
    return [json.loads(l) for l in lines(root)]


def reg_bytes(root):
    p = root / "results/phase4_registry.jsonl"
    return p.read_bytes() if p.exists() else b""


def auth(run_id, supersedes, universes=("expanded",)):
    return {"universes": list(universes), "new_run_id": run_id, "supersedes_run_ids": list(supersedes),
            "reason": "deliberate re-execution after an interrupted run (test)", "authorized_by": "project owner", "authorized_at": "2026-12-13T14:00:00+01:00"}


# ====================================================================================================================
# Finding 1: historical registry integrity cannot be bypassed through the first record's fields
# ====================================================================================================================
def _tamper_first(src: Path, dst: Path, field: str, value):
    ls = src.read_text().splitlines(keepends=True)
    d = json.loads(ls[0])
    assert d.get(field) != value
    d[field] = value
    ls[0] = json.dumps(d) + "\n"
    dst.write_text("".join(ls))


def test_real_registry_verifies_and_the_anchors_identify_the_production_root():
    reg = REPO / "results/phase4_registry.jsonl"
    rows = R.read_registry(reg, REPO, REPO / "results")
    assert len(rows) == 4
    raw = reg.read_text().splitlines(keepends=True)
    assert len(R._production_triggers(raw, REPO, REPO / "results", R.PRODUCTION_ANCHOR)) >= 4         # 4 lines + pool + 2 manifests


@pytest.mark.parametrize("field, value", [("run_id", "p4-something-else"), ("universe", "expanded"), ("record_type", "execution_reserved")])
def test_changing_the_first_records_run_id_universe_or_type_is_detected(tmp_path, field, value):
    bad = tmp_path / "phase4_registry.jsonl"
    _tamper_first(REPO / "results/phase4_registry.jsonl", bad, field, value)
    # the old rule keyed on the first record's run_id would have skipped the check for run_id; none of the three may bypass now
    with pytest.raises(RerunRefused, match="record 1 was altered"):
        R.read_registry(bad, REPO, REPO / "results")
    with pytest.raises(RerunRefused, match="record 1 was altered"):                              # also outside the canonical location
        R.read_registry(bad)


def test_rewriting_every_historical_line_is_still_caught_at_the_production_root(tmp_path):
    ls = (REPO / "results/phase4_registry.jsonl").read_text().splitlines()
    bad = tmp_path / "r.jsonl"
    bad.write_text("".join(json.dumps({**json.loads(l), "run_id": "x"}) + "\n" for l in ls))
    with pytest.raises(RerunRefused, match="altered"):
        R.read_registry(bad, REPO, REPO / "results")


def test_missing_empty_or_truncated_registry_is_refused_at_the_production_root(tmp_path):
    real = (REPO / "results/phase4_registry.jsonl").read_text().splitlines(keepends=True)
    gone = tmp_path / "gone.jsonl"
    with pytest.raises(RerunRefused, match="missing or truncated"):
        R.read_registry(gone, REPO, REPO / "results")
    gone.write_text("")
    with pytest.raises(RerunRefused, match="missing or truncated"):
        R.read_registry(gone, REPO, REPO / "results")
    gone.write_text("".join(real[:3]))
    with pytest.raises(RerunRefused, match="missing or truncated"):
        R.read_registry(gone, REPO, REPO / "results")
    gone.write_text("".join(real[1:]))                                                           # first record dropped
    with pytest.raises(RerunRefused):
        R.read_registry(gone, REPO, REPO / "results")


def test_appending_after_the_historical_records_stays_valid(tmp_path):
    ok = tmp_path / "r.jsonl"
    ok.write_text((REPO / "results/phase4_registry.jsonl").read_text() + json.dumps({"record_type": "execution_reserved", "run_id": "n", "universe": "primary",
                                                                                      "config_phase4_sha256": "c"}) + "\n")
    assert len(R.read_registry(ok, REPO, REPO / "results")) == 5


def _make_production_like(tmp_path, monkeypatch):
    """A synthetic root whose pool / manifest / registry lines are declared the 'production' anchors (compatibility check)."""
    root = make_project(tmp_path / "proj")
    run_universe(root, "expanded", "hist-1")                                                      # not production yet: default anchors
    raw = (root / "results/phase4_registry.jsonl").read_text().splitlines(keepends=True)
    anchor = R.HistoryAnchor(tuple(hashlib.sha256(l.encode()).hexdigest() for l in raw),
                             R._sha(root / "results/phase3b/candidate_pool.csv"),
                             (("results/phase4/expanded/run_manifest.json", R._sha(root / "results/phase4/expanded/run_manifest.json")),))
    monkeypatch.setattr(R, "PRODUCTION_ANCHOR", anchor)
    return root, raw


def test_synthetic_roots_are_not_treated_as_production(tmp_path):
    root = make_project(tmp_path / "proj")
    assert R._production_triggers([], root, root / "results", R.PRODUCTION_ANCHOR) == []
    run_universe(root, "expanded", "a")
    run_universe(root, "primary", "a")                                                            # unchanged behaviour for synthetic roots
    assert len(recs(root)) == 4


@pytest.mark.parametrize("field, value", [("run_id", "changed"), ("universe", "primary"), ("record_type", "execution")])
def test_production_root_refuses_to_run_after_first_record_fields_are_edited(tmp_path, monkeypatch, field, value):
    root, raw = _make_production_like(tmp_path, monkeypatch)
    reg = root / "results/phase4_registry.jsonl"
    d = json.loads(raw[0]); d[field] = value
    reg.write_text(json.dumps(d) + "\n" + "".join(raw[1:]))
    snap = reg_bytes(root)
    with pytest.raises(RerunRefused, match="altered"):
        run_universe(root, "primary", "next")
    assert reg_bytes(root) == snap and not (root / "results/phase4/primary").exists()


def test_production_root_pristine_registry_still_allows_the_other_universe_and_deleted_registry_is_refused(tmp_path, monkeypatch):
    root, raw = _make_production_like(tmp_path, monkeypatch)
    run_universe(root, "primary", "hist-1")                                                       # the other universe of the same round
    (root / "results/phase4_registry.jsonl").unlink()
    shutil.rmtree(root / "results/phase4/expanded")
    with pytest.raises(RerunRefused, match="missing or truncated"):                              # registry AND output deleted: caught
        run_universe(root, "expanded", "brand-new")


# ====================================================================================================================
# Finding 2: reserve -> publish -> complete protocol and recovery
# ====================================================================================================================
def _child(root, universe, run_id, point, authorization):
    R._fault_hook = lambda p: os._exit(137) if p == point else None
    run_universe(root, universe, run_id, rerun_authorization=authorization)
    os._exit(0)


def crash_run(root, universe, run_id, point, authorization=None):
    p = CTX.Process(target=_child, args=(root, universe, run_id, point, authorization))
    p.start(); p.join(120)
    return p.exitcode


def test_fault_hook_is_inert_in_production():
    assert R._fault_hook is None and R._RESERVE_DELAY_S == 0.0


def test_normal_run_writes_reservation_then_completion_with_the_same_reservation_id(tmp_path):
    root = make_project(tmp_path / "proj")
    r = run_universe(root, "expanded", "ok-1")
    rv, ex = recs(root)
    assert (rv["record_type"], ex["record_type"]) == ("execution_reserved", "execution")
    assert rv["reservation_id"] == ex["reservation_id"] == r["manifest"]["reservation_id"]
    assert ex["recovered_completion"] is False and ex["output_manifest_sha256"] == R._sha(Path(r["out"]) / "run_manifest.json")
    assert R.execution_states(recs(root)) == {("ok-1", "expanded"): "completed"}


def _assert_never_silently_repeated(root, universe, rid2, out):
    snap = reg_bytes(root)
    with pytest.raises((RerunRefused, FileExistsError)):
        run_universe(root, universe, rid2)
    if out is not None and out.exists():
        shutil.rmtree(out)
    with pytest.raises(RerunRefused):                                                             # output gone: the registry still refuses
        run_universe(root, universe, rid2)
    assert reg_bytes(root) == snap and not (root / "results/phase4" / universe).exists()


@pytest.mark.parametrize("point", ["after_reservation", "before_publication"])
def test_interruption_before_publication_leaves_an_open_reservation_and_no_silent_rerun(tmp_path, point):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "int-1", point) == 137
    assert [r["record_type"] for r in recs(root)] == ["execution_reserved"]
    assert R.execution_states(recs(root)) == {("int-1", "expanded"): "reserved_unfinished"}
    assert not (root / "results/phase4/expanded").exists()
    _assert_never_silently_repeated(root, "expanded", "int-2", None)
    # explicit recovery: terminal record, distinguishable from a completed run; still no free rerun
    acts = R.recover_registry(root / "results", root)
    assert acts == [{"action": "abandoned", "run_id": "int-1", "universe": "expanded", "output_present": False}]
    assert R.execution_states(recs(root)) == {("int-1", "expanded"): "abandoned"}
    with pytest.raises(RerunRefused):
        run_universe(root, "expanded", "int-2")
    # the authorized workflow still works and is published separately
    r = run_universe(root, "expanded", "int-2", rerun_authorization=auth("int-2", ["int-1"]))
    assert Path(r["out"]) == root / "results/phase4_rerun/int-2/expanded"
    assert R.execution_states(recs(root)) == {("int-1", "expanded"): "abandoned", ("int-2", "expanded"): "completed"}


def test_interruption_immediately_after_publication_never_permits_a_silent_rerun_and_recovers_the_completion(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "pub-1", "after_publication") == 137
    out = root / "results/phase4/expanded"
    assert out.is_dir() and [r["record_type"] for r in recs(root)] == ["execution_reserved"]       # published, not yet registered complete
    assert R.execution_states(recs(root)) == {("pub-1", "expanded"): "reserved_unfinished"}
    with pytest.raises(FileExistsError):                                                          # overwrite attempt
        run_universe(root, "expanded", "pub-2")
    snap_out = {p.name: R._sha(p) for p in out.iterdir()}
    acts = R.recover_registry(root / "results", root)
    assert acts == [{"action": "completed_from_published_output", "run_id": "pub-1", "universe": "expanded"}]
    ex = recs(root)[-1]
    assert ex["record_type"] == "execution" and ex["recovered_completion"] is True and ex["output_manifest_sha256"] == R._sha(out / "run_manifest.json")
    assert {p.name: R._sha(p) for p in out.iterdir()} == snap_out                                  # recovery changed nothing published
    _assert_never_silently_repeated(root, "expanded", "pub-2", out)


def test_output_deleted_after_an_interrupted_publication_is_recorded_as_abandoned_not_rerunnable(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "pub-1", "after_publication") == 137
    shutil.rmtree(root / "results/phase4/expanded")                                               # the scenario D21 was written for
    with pytest.raises(RerunRefused):
        run_universe(root, "expanded", "pub-2")                                                    # reservation alone blocks it
    assert R.recover_registry(root / "results", root)[0]["action"] == "abandoned"
    with pytest.raises(RerunRefused):
        run_universe(root, "expanded", "pub-2")


def test_interruption_in_the_middle_of_the_completion_record_is_torn_then_recovered(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "torn-1", "mid_append_completion") == 137
    assert (root / "results/phase4/expanded").is_dir()
    assert not reg_bytes(root).endswith(b"\n")                                                    # a genuinely torn last record
    snap = reg_bytes(root)
    with pytest.raises(RerunRefused, match="torn"):
        run_universe(root, "expanded", "torn-2")
    with pytest.raises(RerunRefused, match="torn"):
        run_universe(root, "primary", "torn-2")                                                    # nothing runs on a torn registry
    assert reg_bytes(root) == snap
    acts = R.recover_registry(root / "results", root)
    assert [a["action"] for a in acts] == ["torn_fragment_marked", "completed_from_published_output"]
    rows = recs_tolerant(root)
    assert [r["record_type"] for r in rows] == ["execution_reserved", "registry_torn_write_marker", "execution"]
    assert R.read_registry(root / "results/phase4_registry.jsonl")                                  # readable again, torn line accounted for
    assert reg_bytes(root).startswith(snap)                                                         # strictly append-only
    _assert_never_silently_repeated(root, "expanded", "torn-2", root / "results/phase4/expanded")


def recs_tolerant(root):
    return R.read_registry(root / "results/phase4_registry.jsonl")


def test_interruption_in_the_middle_of_the_reservation_means_nothing_was_reserved_or_run(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "res-1", "mid_append_reservation") == 137
    assert not (root / "results/phase4/expanded").exists()                                        # computation never began
    with pytest.raises(RerunRefused, match="torn"):
        run_universe(root, "expanded", "res-2")
    R.recover_registry(root / "results", root)
    assert [r["record_type"] for r in recs_tolerant(root)] == ["registry_torn_write_marker"]
    r = run_universe(root, "expanded", "res-2")                                                    # no reservation took effect: first execution
    assert r["status"] == "completed"


def test_a_torn_fragment_is_only_tolerated_when_its_marker_matches_its_hash(tmp_path):
    root = make_project(tmp_path / "proj")
    reg = root / "results/phase4_registry.jsonl"
    reg.parent.mkdir(exist_ok=True)
    reg.write_text('{"record_type": "execution_rese\n' + json.dumps({"record_type": "registry_torn_write_marker", "fragment_sha256": "0" * 64}) + "\n")
    with pytest.raises(RerunRefused, match="not valid JSON"):
        R.read_registry(reg)


def test_failed_execution_is_recorded_distinguishably_and_still_uses_up_the_run_id(tmp_path, monkeypatch):
    root = make_project(tmp_path / "proj")
    def boom(*a, **k):
        raise ValueError("injected failure after reservation")
    monkeypatch.setattr(R, "compute_metrics", boom)
    with pytest.raises(ValueError):
        run_universe(root, "expanded", "bad-1")
    monkeypatch.undo()
    assert [r["record_type"] for r in recs(root)] == ["execution_reserved", "execution_failed"]
    assert R.execution_states(recs(root)) == {("bad-1", "expanded"): "failed"}
    assert recs(root)[-1]["published"] is False and "injected failure" in recs(root)[-1]["error"]
    assert not (root / "results/phase4/expanded").exists() and not list((root / "results").rglob(".staging_*"))
    with pytest.raises(RerunRefused):
        run_universe(root, "expanded", "bad-2")
    with pytest.raises(RerunRefused):
        run_universe(root, "expanded", "bad-1", rerun_authorization=auth("bad-1", ["bad-1"]))     # identity never reused
    r = run_universe(root, "expanded", "bad-2", rerun_authorization=auth("bad-2", ["bad-1"]))
    assert r["status"] == "completed"
    assert R.execution_states(recs(root)) == {("bad-1", "expanded"): "failed", ("bad-2", "expanded"): "completed"}


def test_failure_before_the_reservation_leaves_no_registry_record_and_allows_a_clean_retry(tmp_path):
    root = make_project(tmp_path / "proj")
    p = root / "config/phase4.yaml"
    orig = p.read_text()
    p.write_text(orig.replace("slippage_bps_per_side: 5.0", "slippage_bps_per_side: 6.0"))
    with pytest.raises(Exception):
        run_universe(root, "expanded", "pre-1")
    assert not (root / "results/phase4_registry.jsonl").exists()
    p.write_text(orig)
    assert run_universe(root, "expanded", "pre-1")["status"] == "completed"


def test_recovery_leaves_a_live_owner_alone_and_force_abandons_it_after_which_it_cannot_publish(tmp_path):
    root = make_project(tmp_path / "proj")
    out_base = root / "results"
    resv = R.reserve_execution(root, out_base, "expanded", "live-1", "cfg")
    assert R.recover_registry(out_base, root) == [{"action": "left_open", "run_id": "live-1", "universe": "expanded", "why": "owner process still alive"}]
    assert R.execution_states(recs(root)) == {("live-1", "expanded"): "reserved_unfinished"}
    assert R.recover_registry(out_base, root, force=True)[0]["action"] == "abandoned"
    stage = out_base / "phase4/.staging_x"; stage.mkdir(parents=True)
    with pytest.raises(RerunRefused, match="no longer open"):
        R.publish_and_complete(root, out_base, stage, out_base / "phase4/expanded", resv, {"config_phase4_sha256": "c", "code": {"combined_sha256": "d"}}, True, "completed")
    assert not (out_base / "phase4/expanded").exists()


def test_recover_command_line_resolves_a_crashed_run(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "cli-1", "after_publication") == 137
    out = subprocess.run([sys.executable, "-B", str(REPO / "scripts/run_phase4.py"), "--root", str(root), "--recover"], capture_output=True, text=True)
    assert out.returncode == 0 and "completed_from_published_output" in out.stdout, out.stderr[-300:]
    assert R.execution_states(recs(root)) == {("cli-1", "expanded"): "completed"}


# ---- concurrency ------------------------------------------------------------------------------------------------------
def _race_worker(root, out_base, universe, run_id, authorization, barrier, q):
    R._RESERVE_DELAY_S = 0.3                                   # keeps the check-to-append window wide open
    barrier.wait()
    try:
        R.reserve_execution(root, out_base, universe, run_id, "cfg", authorization)
        q.put((run_id, "reserved"))
    except RerunRefused as e:
        q.put((run_id, "refused"))


def _race(tmp_path, jobs):
    root = tmp_path / "proj"; out_base = root / "results"; out_base.mkdir(parents=True)
    barrier, q = CTX.Barrier(len(jobs)), CTX.Queue()
    return root, out_base, barrier, q


def _run_race(root, out_base, jobs, barrier, q):
    ps = [CTX.Process(target=_race_worker, args=(root, out_base, u, rid, a, barrier, q)) for (u, rid, a) in jobs]
    [p.start() for p in ps]; [p.join(60) for p in ps]
    return [q.get(timeout=5) for _ in ps]


def test_concurrent_first_executions_of_one_universe_reserve_exactly_one(tmp_path):
    jobs = [("expanded", f"race-{i}", None) for i in range(5)]
    root, out_base, barrier, q = _race(tmp_path, jobs)
    res = _run_race(root, out_base, jobs, barrier, q)
    assert sorted(s for _, s in res) == ["refused"] * 4 + ["reserved"]
    assert sum(1 for r in recs(root) if r["record_type"] == "execution_reserved") == 1


def test_concurrent_authorizations_against_the_same_registry_state_authorize_only_one(tmp_path):
    root = tmp_path / "proj"; out_base = root / "results"; out_base.mkdir(parents=True)
    (out_base / "phase4_registry.jsonl").write_text(json.dumps({"record_type": "execution", "run_id": "base", "universe": "expanded", "config_phase4_sha256": "c"}) + "\n")
    jobs = [("expanded", f"rr-{i}", auth(f"rr-{i}", ["base"])) for i in range(4)]
    barrier, q = CTX.Barrier(len(jobs)), CTX.Queue()
    res = _run_race(root, out_base, jobs, barrier, q)
    assert sorted(s for _, s in res) == ["refused"] * 3 + ["reserved"]
    assert sum(1 for r in recs(root) if r["record_type"] == "rerun_authorization") == 1


def test_different_universes_do_not_block_each_other(tmp_path):
    jobs = [("expanded", "same-round", None), ("primary", "same-round", None)]
    root, out_base, barrier, q = _race(tmp_path, jobs)
    assert sorted(s for _, s in _run_race(root, out_base, jobs, barrier, q)) == ["reserved", "reserved"]


def test_lock_wait_times_out_with_a_clear_refusal_and_a_dead_holder_releases_it(tmp_path):
    out_base = tmp_path / "results"; out_base.mkdir()
    with FileLock(str(out_base / R.REGISTRY_LOCK_NAME)):
        with pytest.raises(RerunRefused, match="registry lock"):
            with R.registry_lock(out_base, timeout_s=0.2):
                pass

    with R.registry_lock(out_base, timeout_s=0.5):                                                # released with the holder's descriptor
        pass


def test_recovery_does_not_certify_a_published_output_that_fails_verification(tmp_path):
    root = make_project(tmp_path / "proj")
    assert crash_run(root, "expanded", "bad-out", "after_publication") == 137
    out = root / "results/phase4/expanded"
    with (out / "trades.csv").open("a") as fh:
        fh.write("tampered\n")                                                                      # published file no longer matches its manifest
    acts = R.recover_registry(root / "results", root)
    assert acts == [{"action": "abandoned", "run_id": "bad-out", "universe": "expanded", "output_present": True}]
    ab = recs(root)[-1]
    assert ab["record_type"] == "execution_abandoned" and ab["published"] is True and "does not verify" in ab["reason"]
    assert out.is_dir()                                                                              # left in place for inspection, never deleted
    with pytest.raises(FileExistsError):
        run_universe(root, "expanded", "again")
