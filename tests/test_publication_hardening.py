"""Hardening tests for staged publication: atomic exchange, crash/kill behaviour, post-publication verification, leftovers.

Direct tests of ``staged_publish.publish_staged`` with a tiny synthetic output set (isolated component), plus subprocess
tests that kill the process (``os._exit``) at the dangerous instants.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from statarb.selection import phase3b_io as io
from statarb.selection import staged_publish as sp

KNOWN = ["a.csv", "b.csv", "m.json"]
SRC = str(Path(__file__).resolve().parents[1] / "src")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def writer(tag: str, bad_manifest: bool = False):
    def w(stage: Path):
        h = {}
        for n in ("a.csv", "b.csv"):
            data = f"{n}:{tag}\n".encode()
            (stage / n).write_bytes(data)
            h[n] = sha(data)
        rec = dict(h)
        if bad_manifest:
            h["a.csv"] = "0" * 64
        (stage / "m.json").write_text(json.dumps({"output_sha256": h, "tag": tag}))
        return rec
    return w


def publish(final, tag, overwrite=False, snap=None, **kw):
    snap = snap or (lambda: {"in": "1"})
    return sp.publish_staged(final, known_files=KNOWN, manifest_name="m.json", overwrite=overwrite, initial={"in": "1"},
                             snapshot_fn=snap, write_outputs=kw.pop("write_outputs", writer(tag)), label="t")


def tree(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())} if Path(d).exists() else {}


def hidden(final):
    return [p.name for p in Path(final).parent.iterdir() if p.name.startswith(f".{Path(final).name}.")]


def test_first_publication_overwrite_use_exchange_when_supported(tmp_path):
    final = tmp_path / "out"
    assert publish(final, "one") == "first"
    mode = publish(final, "two", overwrite=True)
    assert mode in ("exchange", "rename_pair")
    assert b"two" in tree(final)["a.csv"] and hidden(final) == []


def test_exchange_mode_taken_when_available(tmp_path, monkeypatch):
    final = tmp_path / "out"
    publish(final, "one")
    calls = []
    real = sp._exchange
    monkeypatch.setattr(sp, "_exchange", lambda a, b: calls.append(1) or real(a, b))
    mode = publish(final, "two", overwrite=True)
    assert calls and mode in ("exchange", "rename_pair")
    if mode == "rename_pair":
        pytest.skip("renameat2(RENAME_EXCHANGE) not supported on this filesystem")
    assert b"two" in tree(final)["a.csv"] and hidden(final) == []


def test_exchange_oserror_keeps_previous_run_and_cleans_up(tmp_path, monkeypatch):
    final = tmp_path / "out"
    publish(final, "one")
    before = tree(final)

    def boom(a, b):
        raise OSError(5, "simulated exchange failure")
    monkeypatch.setattr(sp, "_exchange", boom)
    with pytest.raises(OSError, match="simulated"):
        publish(final, "two", overwrite=True)
    assert tree(final) == before and hidden(final) == []


@pytest.mark.parametrize("exchange", [True, False])
def test_post_publication_verification_failure_rolls_back(tmp_path, monkeypatch, exchange):
    if not exchange:
        monkeypatch.setattr(sp, "_exchange", lambda a, b: False)
    final = tmp_path / "out"
    publish(final, "one")
    before = tree(final)
    real = sp.verify_dir
    state = {"n": 0}

    def flaky(d, *a, **k):
        state["n"] += 1
        if state["n"] == 2:                    # 1st call = staged dir, 2nd = the published directory
            raise sp.IntegrityError("published directory failed verification")
        return real(d, *a, **k)
    monkeypatch.setattr(sp, "verify_dir", flaky)
    with pytest.raises(sp.IntegrityError, match="published directory"):
        publish(final, "two", overwrite=True)
    assert tree(final) == before and hidden(final) == []


def test_keyboard_interrupt_during_publication_restores(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_exchange", lambda a, b: False)
    final = tmp_path / "out"
    publish(final, "one")
    before = tree(final)
    real = sp._rename
    n = {"i": 0}

    def intr(s, d):
        n["i"] += 1
        if n["i"] == 2:
            raise KeyboardInterrupt
        real(s, d)
    monkeypatch.setattr(sp, "_rename", intr)
    with pytest.raises(KeyboardInterrupt):
        publish(final, "two", overwrite=True)
    assert tree(final) == before and hidden(final) == []


def test_staged_manifest_that_disagrees_with_recorded_hashes_is_refused(tmp_path):
    final = tmp_path / "out"
    with pytest.raises(sp.IntegrityError):
        publish(final, "x", write_outputs=writer("x", bad_manifest=True))
    assert not final.exists() and hidden(final) == []


def test_staged_file_corrupted_after_writing_is_refused(tmp_path):
    final = tmp_path / "out"

    def corrupt(stage):
        rec = writer("x")(stage)
        (stage / "a.csv").write_bytes(b"tampered\n")
        return rec
    with pytest.raises(sp.IntegrityError, match="differ"):
        publish(final, "x", write_outputs=corrupt)
    assert not final.exists() and hidden(final) == []


def test_unexpected_extra_staged_file_is_refused(tmp_path):
    final = tmp_path / "out"

    def extra(stage):
        rec = writer("x")(stage)
        (stage / "stray.txt").write_text("x")
        return rec
    with pytest.raises(sp.IntegrityError, match="expected"):
        publish(final, "x", write_outputs=extra)
    assert not final.exists()


def test_input_deleted_before_final_check_is_an_integrity_error_not_a_crash(tmp_path):
    final = tmp_path / "out"

    def gone():
        raise FileNotFoundError("data/processed/prices_signal_adj_close.csv")
    with pytest.raises(sp.IntegrityError, match="missing or unreadable.*prices_signal_adj_close"):
        publish(final, "x", snap=gone)
    assert not final.exists() and hidden(final) == []


def test_stale_staging_directory_is_ignored_and_not_deleted(tmp_path, caplog):
    final = tmp_path / "out"
    stale = tmp_path / ".out.staging-deadbeef"
    stale.mkdir()
    (stale / "half.csv").write_text("x")
    sp.log.addHandler(caplog.handler)
    try:
        publish(final, "one")
    finally:
        sp.log.removeHandler(caplog.handler)
    assert (stale / "half.csv").exists()
    assert any("stale publication leftovers" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- kill -9 style crashes (subprocess, os._exit)
CHILD = textwrap.dedent('''
    import os, sys, json, hashlib
    sys.path.insert(0, {src!r}); sys.path.insert(0, {tests!r})
    from pathlib import Path
    from statarb.selection import staged_publish as sp
    from test_publication_hardening import publish, writer
    mode = sys.argv[2]
    final = Path(sys.argv[1])
    real_rename, real_fsync = sp._rename, sp._fsync_path
    n = {{"i": 0}}
    if mode == "exchange_then_die":
        real_ex = sp._exchange
        def ex(a, b):
            r = real_ex(a, b)
            os._exit(9)                # killed immediately after the atomic swap
        sp._exchange = ex
    elif mode == "pair_die_between":
        sp._exchange = lambda a, b: False
        def rn(s, d):
            n["i"] += 1
            if n["i"] == 2:
                os._exit(9)            # killed between rename(final->backup) and rename(stage->final)
            real_rename(s, d)
        sp._rename = rn
    publish(final, "new", overwrite=True)
''')


def run_child(final, mode):
    code = CHILD.format(src=SRC, tests=str(Path(__file__).parent))
    return subprocess.run([sys.executable, "-c", code, str(final), mode], capture_output=True, text=True)


def complete(d):
    """A directory is a complete run when its manifest lists exactly its files with matching hashes."""
    sp.verify_dir(d, ["a.csv", "b.csv"], "m.json")
    return json.loads((Path(d) / "m.json").read_text())["tag"]


def test_kill_right_after_atomic_exchange_leaves_a_complete_run(tmp_path):
    final = tmp_path / "out"
    publish(final, "old")
    probe = tmp_path / "p1"; probe.mkdir(); (probe / "x").mkdir(); (probe / "y").mkdir()
    if sp._exchange(probe / "x", probe / "y") is False:
        pytest.skip("renameat2(RENAME_EXCHANGE) not supported here")
    r = run_child(final, "exchange_then_die")
    assert r.returncode == 9, r.stderr
    assert complete(final) == "new"                         # final is complete (the new run)
    left = sp.leftovers(final)["staging"]
    assert len(left) == 1 and complete(left[0]) == "old"     # previous run still intact in the hidden staging dir


def test_kill_between_the_two_renames_is_detected_and_recoverable(tmp_path):
    final = tmp_path / "out"
    publish(final, "old")
    before = tree(final)
    r = run_child(final, "pair_die_between")
    assert r.returncode == 9, r.stderr
    assert not final.exists()                                # the documented non-atomic window
    lo = sp.leftovers(final)
    assert len(lo["backup"]) == 1 and tree(lo["backup"][0]) == before
    with pytest.raises(io.Phase3BError, match="interrupted publication"):
        publish(final, "again", overwrite=True)               # refuses; changes nothing
    assert not final.exists()
    sp.recover_interrupted(final)
    assert tree(final) == before
    publish(final, "again", overwrite=True)                   # works after recovery
    assert complete(final) == "again"


def test_recover_interrupted_refuses_when_nothing_or_ambiguity(tmp_path):
    final = tmp_path / "out"
    with pytest.raises(io.Phase3BError, match="exactly one backup"):
        sp.recover_interrupted(final)
    publish(final, "x")
    with pytest.raises(io.Phase3BError, match="nothing to recover"):
        sp.recover_interrupted(final)
