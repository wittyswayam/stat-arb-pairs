"""Provenance of signal_series_source.csv and phase2_universes.csv (synthetic only; no historical hash is ever fabricated)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from statarb.data import clean as cl
from statarb.selection import outputs as out
from statarb.selection import phase3b as p3b
from statarb.selection import phase3b_io as io
from statarb.selection import phase3b_oos as oos
from statarb.selection import provenance as prov
from statarb.selection import staged_publish as sp
from test_phase3b_pipeline import CFG, ROOT, build, mocked, sha  # noqa: F401
from test_staged_publication import _tamper_after_first_write


def add_files(root, paths):
    pass          # build() already creates both upstream files


def set_3a_record(paths, hashes):
    mp = paths.phase3a_dir / "run_manifest.json"
    m = json.loads(mp.read_text())
    m["supplementary_inputs"] = {"basis": "observed_at_phase3a_run", "files": {n: {"sha256": h} for n, h in hashes.items()}}
    mp.write_text(json.dumps(m))


def test_prov_functions_do_not_invent_history():
    obs = {prov.SIGNAL_SOURCE: "a" * 64, prov.UNIVERSES: None}
    r = prov.record(obs, "observed_at_phase3b_run", None)
    assert all(not v["historical_hash_established"] and v["upstream_recorded_sha256"] is None for v in r["files"].values())
    assert "not a historical hash" in r["files"][prov.SIGNAL_SOURCE]["note"]
    assert prov.mismatches({prov.SIGNAL_SOURCE: "b" * 64}, obs) == [prov.SIGNAL_SOURCE]
    assert prov.mismatches(None, obs) == []
    r2 = prov.record(obs, "x", {prov.SIGNAL_SOURCE: "a" * 64}, "observed_at_phase3a_run")
    assert r2["files"][prov.SIGNAL_SOURCE]["historical_hash_established"] is True
    r3 = prov.record(obs, "x", {prov.SIGNAL_SOURCE: "a" * 64}, "observed_at_phase3b_run")     # a 3B record does not establish history
    assert r3["files"][prov.SIGNAL_SOURCE]["historical_hash_established"] is False
    r4 = prov.record(obs, "x", {prov.SIGNAL_SOURCE: "c" * 64}, "recorded_by_phase2")
    assert r4["files"][prov.SIGNAL_SOURCE]["historical_hash_established"] is False and "DIFFERS" in r4["files"][prov.SIGNAL_SOURCE]["note"]


def test_phase3a_manifest_block_is_added_only_when_present(tmp_path):
    import numpy as np
    counts = pd.DataFrame({"class": ["success"]})
    recon = pd.DataFrame({"match": [True]})
    base = {"manifest": {"processing_fingerprint": "f", "raw_config_fingerprint": "r"}}
    cfgp = ROOT / "config" / "config.yaml"
    m0 = out.build_manifest(CFG, cfgp, base, "completed", tmp_path, counts, recon)
    assert "supplementary_inputs" not in m0
    block = prov.record({prov.SIGNAL_SOURCE: "a" * 64, prov.UNIVERSES: "b" * 64}, "observed_at_phase3a_run", None)
    m1 = out.build_manifest(CFG, cfgp, {**base, "supplementary": block}, "completed", tmp_path, counts, recon)
    assert m1["supplementary_inputs"]["basis"] == "observed_at_phase3a_run"
    assert {k: v for k, v in m1.items() if k not in ("supplementary_inputs", "run_timestamp_utc")} == \
           {k: v for k, v in m0.items() if k != "run_timestamp_utc"}


def test_record_supplementary_files_adds_key_only(tmp_path):
    cfg = CFG
    proc, tables = tmp_path / cfg["paths"]["processed_dir"], tmp_path / cfg["paths"]["tables_dir"]
    proc.mkdir(parents=True), tables.mkdir(parents=True)
    (proc / "signal_series_source.csv").write_text("a\n")
    (tables / "phase2_universes.csv").write_text("b\n")
    (proc / "processed_manifest.json").write_text(json.dumps({"files": {"x.csv": {"sha256": "1"}}, "n_included": 3}))
    rec = cl.record_supplementary_files(cfg, tmp_path)
    man = json.loads((proc / "processed_manifest.json").read_text())
    assert man["files"] == {"x.csv": {"sha256": "1"}} and man["n_included"] == 3
    assert man["supplementary_files"] == rec and rec[prov.SIGNAL_SOURCE]["basis"] == "recorded_by_phase2"
    assert rec[prov.UNIVERSES]["sha256"] == sha(tables / "phase2_universes.csv")
    (tables / "phase2_universes.csv").unlink()
    with pytest.raises(cl.DataError):
        cl.record_supplementary_files(cfg, tmp_path)


def test_selection_without_upstream_record_labels_hashes_as_observed_not_historical(tmp_path):
    root, paths, cnt = build(tmp_path)
    add_files(root, paths)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    man = json.loads((paths.outdir / "run_manifest.json").read_text())
    files = man["supplementary_inputs"]["files"]
    assert man["supplementary_inputs"]["basis"] == "observed_at_phase3b_run"
    assert files[prov.UNIVERSES]["sha256"] == sha(paths.universes_file)
    assert not any(v["historical_hash_established"] for v in files.values())
    assert man["supplementary_inputs_sha256_before"] == man["supplementary_inputs_sha256_after"]
    assert set(man["inputs_sha256_before"]) == set(io.hash_inputs(paths))      # historical snapshot key set unchanged


def test_selection_verifies_recorded_hashes_and_stops_on_mismatch(tmp_path):
    root, paths, cnt = build(tmp_path)
    add_files(root, paths)
    good = {prov.SIGNAL_SOURCE: sha(paths.signal_source_file), prov.UNIVERSES: sha(paths.universes_file)}
    set_3a_record(paths, good)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    files = json.loads((paths.outdir / "run_manifest.json").read_text())["supplementary_inputs"]["files"]
    assert all(v["historical_hash_established"] for v in files.values())
    set_3a_record(paths, {**good, prov.UNIVERSES: "0" * 64})
    with pytest.raises(io.Phase3BError, match="phase2_universes"):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    set_3a_record(paths, {**good, prov.SIGNAL_SOURCE: "0" * 64})
    paths.signal_source_file.unlink()
    with pytest.raises(io.Phase3BError, match="signal_series_source"):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)


def _chg_universes(p):
    p.universes_file.write_text(p.universes_file.read_text() + "BBB,True,True\n")


def _chg_source(p):
    p.signal_source_file.write_text(p.signal_source_file.read_text() + "BBB,yahoo_adj_close\n")


@pytest.mark.parametrize("fn,needle", [(_chg_universes, "phase2_universes"), (_chg_source, "signal_series_source")])
def test_selection_refuses_publication_if_supplementary_file_changes_during_run(tmp_path, monkeypatch, fn, needle):
    root, paths, cnt = build(tmp_path)
    add_files(root, paths)
    _tamper_after_first_write(monkeypatch, p3b, fn, paths)
    with pytest.raises(sp.IntegrityError, match=needle):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists()


@pytest.mark.parametrize("fn,needle", [(_chg_universes, "phase2_universes"), (_chg_source, "signal_series_source")])
def test_oos_refuses_publication_if_supplementary_file_changes_during_run(tmp_path, mocked, monkeypatch, fn, needle):
    root, paths, cnt = build(tmp_path)
    add_files(root, paths)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    _tamper_after_first_write(monkeypatch, oos, fn, paths)
    with pytest.raises(sp.IntegrityError, match=needle):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_oos_records_supplementary_block_and_checks_earlier_record(tmp_path, mocked):
    root, paths, cnt = build(tmp_path)
    add_files(root, paths)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    oos.run_oos(CFG, paths)
    m = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert m["supplementary_inputs"]["basis"] == "observed_at_oos_run"
    assert not any(v["historical_hash_established"] for v in m["supplementary_inputs"]["files"].values())
    assert any(k.startswith("supplementary/") for k in m["inputs_sha256_before"])


def test_phase3a_stops_when_phase2_recorded_hash_differs(tmp_path, monkeypatch):
    from statarb.selection import phase3a as p3a
    (tmp_path / CFG["paths"]["processed_dir"]).mkdir(parents=True)
    (tmp_path / CFG["paths"]["tables_dir"]).mkdir(parents=True)
    (tmp_path / CFG["paths"]["processed_dir"] / "signal_series_source.csv").write_text("x\n")
    (tmp_path / CFG["paths"]["tables_dir"] / "phase2_universes.csv").write_text("y\n")
    rec = {prov.SIGNAL_SOURCE: {"sha256": "0" * 64, "basis": "recorded_by_phase2"}}
    monkeypatch.setattr(p3a, "load_inputs", lambda root, cfg: {"manifest": {"supplementary_files": rec}})
    with pytest.raises(p3a.Phase3AError, match="signal_series_source"):
        p3a.run(tmp_path, CFG, tmp_path / "o")


# =============================================================== hardening: explicit missing / malformed / mismatch handling
GOOD = {prov.SIGNAL_SOURCE: "a" * 64, prov.UNIVERSES: "b" * 64}


def test_check_missing_file_always_fails_even_without_a_record():
    with pytest.raises(prov.ProvenanceError, match="signal_series_source.csv: file is missing"):
        prov.check({prov.SIGNAL_SOURCE: None, prov.UNIVERSES: "b" * 64}, None, record_present=False, stage="t")


@pytest.mark.parametrize("rec,needle", [
    ({prov.SIGNAL_SOURCE: GOOD[prov.SIGNAL_SOURCE]}, "phase2_universes.csv: no expected hash"),
    ({**GOOD, prov.UNIVERSES: None}, "malformed"),
    ({**GOOD, prov.UNIVERSES: "xyz"}, "malformed"),
    ({**GOOD, prov.UNIVERSES: {"sha256": ""}}, "malformed"),
    ({**GOOD, prov.UNIVERSES: "c" * 64}, "differs from the recorded"),
    ({}, "no expected hash"),
])
def test_check_record_must_be_complete_wellformed_and_equal(rec, needle):
    with pytest.raises(prov.ProvenanceError, match=needle):
        prov.check(dict(GOOD), rec, record_present=True, stage="t")


def test_check_reports_every_problem_and_passes_when_all_good():
    with pytest.raises(prov.ProvenanceError) as ei:
        prov.check({prov.SIGNAL_SOURCE: None, prov.UNIVERSES: "b" * 64}, {prov.UNIVERSES: "c" * 64}, record_present=True, stage="t")
    m = str(ei.value)
    assert "signal_series_source.csv: file is missing" in m and "no expected hash" in m and "differs" in m
    prov.check(dict(GOOD), {n: {"sha256": h.upper()} for n, h in GOOD.items()}, record_present=True, stage="t")   # case-insensitive equality


@pytest.mark.parametrize("which", ["signal_source_file", "universes_file"])
def test_selection_stops_when_a_supplementary_file_is_missing_without_any_record(tmp_path, which):
    root, paths, cnt = build(tmp_path)
    getattr(paths, which).unlink()
    with pytest.raises(io.Phase3BError, match="file is missing"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists()


@pytest.mark.parametrize("block,needle", [
    ({"basis": "observed_at_phase3a_run"}, "no expected hash"),
    ({"basis": "observed_at_phase3a_run", "files": {}}, "no expected hash"),
    ({"basis": "observed_at_phase3a_run", "files": {prov.SIGNAL_SOURCE: {"sha256": None}, prov.UNIVERSES: {"sha256": "b" * 64}}}, "malformed"),
])
def test_selection_stops_on_incomplete_phase3a_record(tmp_path, block, needle):
    root, paths, cnt = build(tmp_path)
    mp = paths.phase3a_dir / "run_manifest.json"
    m = json.loads(mp.read_text())
    m["supplementary_inputs"] = block
    mp.write_text(json.dumps(m))
    with pytest.raises(io.Phase3BError, match=needle):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists()


@pytest.mark.parametrize("which", ["signal_source_file", "universes_file"])
def test_oos_stops_when_a_supplementary_file_goes_missing_after_selection(tmp_path, mocked, which):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    getattr(paths, which).unlink()
    with pytest.raises(io.Phase3BError, match="file is missing"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


@pytest.mark.parametrize("fn,needle", [(_chg_universes, "phase2_universes"), (_chg_source, "signal_series_source")])
def test_oos_detects_change_since_selection_even_without_a_phase3a_record(tmp_path, mocked, fn, needle):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    fn(paths)                                           # file changed between selection and OOS; the selection recorded its hash
    with pytest.raises(io.Phase3BError, match="differs from the recorded") as ei:
        oos.run_oos(CFG, paths)
    assert needle in str(ei.value) and not paths.oos_outdir.exists()


def test_oos_manifest_keeps_historical_and_observed_apart(tmp_path, mocked):
    root, paths, cnt = build(tmp_path)
    good = {prov.SIGNAL_SOURCE: sha(paths.signal_source_file), prov.UNIVERSES: sha(paths.universes_file)}
    set_3a_record(paths, good)                          # a real earlier (Phase 3A) record
    p3b.run_selection(CFG, paths, None, audited=cnt)
    oos.run_oos(CFG, paths)
    m = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert m["supplementary_inputs"]["basis"] == "observed_at_oos_run"
    assert m["supplementary_inputs"]["upstream_basis"] == "observed_at_phase3a_run"
    assert all(v["historical_hash_established"] for v in m["supplementary_inputs"]["files"].values())


# =============================================================== Phase 3A success path on a controlled fixture project
import shutil  # noqa: E402

import fake_statsmodels as fake  # noqa: E402
from statarb.selection import phase3a as p3a  # noqa: E402

REAL = ROOT / "data" / "processed"
need_real = pytest.mark.skipif(not (REAL / "processed_manifest.json").exists()
                               or not (ROOT / "results/tables/phase2_universes.csv").exists(), reason="Phase 2 outputs not present")


@pytest.fixture()
def p3a_project(tmp_path):
    """A COPY of the processed data and universe table in a temp project root (originals are never written)."""
    root = tmp_path / "proj"
    shutil.copytree(REAL, root / CFG["paths"]["processed_dir"], ignore=shutil.ignore_patterns("__pycache__"))
    (root / CFG["paths"]["tables_dir"]).mkdir(parents=True)
    shutil.copy(ROOT / "results/tables/phase2_universes.csv", root / CFG["paths"]["tables_dir"] / "phase2_universes.csv")
    return root


def _p3a_run(root, monkeypatch):
    fake.install(monkeypatch)                          # stand-in ADF/KPSS/Johansen: this test concerns provenance plumbing only
    return p3a.run(root, CFG, root / "out", None)


@need_real
def test_phase3a_success_without_phase2_record_labels_hashes_as_observed(p3a_project, monkeypatch):
    res = _p3a_run(p3a_project, monkeypatch)
    blk = res["inputs"]["supplementary"]
    assert blk["basis"] == "observed_at_phase3a_run" and blk["upstream_basis"] is None
    files = prov.locate(p3a_project, CFG)
    for n, v in blk["files"].items():
        assert v["sha256"] == sha(files[n]) and v["historical_hash_established"] is False and "not a historical hash" in v["note"]
    man = out.build_manifest(CFG, ROOT / "config" / "config.yaml", res["inputs"], "completed", p3a_project / "out",
                             p3a.reconcile(res), p3a.reconcile(res))
    assert man["supplementary_inputs"] == blk


@need_real
def test_phase3a_success_with_phase2_record_is_established(p3a_project, monkeypatch):
    rec = cl.record_supplementary_files(CFG, p3a_project)              # the real future-Phase-2 recording function, on the copy
    res = _p3a_run(p3a_project, monkeypatch)
    blk = res["inputs"]["supplementary"]
    assert blk["upstream_basis"] == "recorded_by_phase2"
    assert all(v["historical_hash_established"] and v["upstream_recorded_sha256"] == rec[n]["sha256"] for n, v in blk["files"].items())


def _set_supp(p, value):
    m = json.loads(p.read_text())
    m["supplementary_files"] = value
    p.write_text(json.dumps(m))


@need_real
@pytest.mark.parametrize("value,needle", [
    ({prov.SIGNAL_SOURCE: {"sha256": "0" * 64}}, "no expected hash"),
    ({prov.SIGNAL_SOURCE: {"sha256": "0" * 64}, prov.UNIVERSES: {"sha256": "1" * 64}}, "differs from the recorded"),
    ({}, "no expected hash"),
    ({prov.SIGNAL_SOURCE: {"sha256": None}, prov.UNIVERSES: {"sha256": "1" * 64}}, "malformed"),
])
def test_phase3a_stops_on_incomplete_or_mismatching_phase2_record(p3a_project, monkeypatch, value, needle):
    _set_supp(p3a_project / CFG["paths"]["processed_dir"] / "processed_manifest.json", value)
    fake.install(monkeypatch)
    with pytest.raises(p3a.Phase3AError, match=needle):
        p3a.run(p3a_project, CFG, p3a_project / "out", None)


@need_real
@pytest.mark.parametrize("name", ["signal_series_source.csv", "phase2_universes.csv"])
def test_phase3a_stops_when_a_supplementary_file_is_missing(p3a_project, monkeypatch, name):
    f = next(p3a_project.rglob(name))
    f.unlink()
    fake.install(monkeypatch)
    with pytest.raises(p3a.Phase3AError, match=f"{name}: file is missing"):
        p3a.run(p3a_project, CFG, p3a_project / "out", None)


@need_real
def test_phase3a_stops_if_a_supplementary_file_changes_during_the_run(p3a_project, monkeypatch):
    f = p3a_project / CFG["paths"]["tables_dir"] / "phase2_universes.csv"
    real = p3a.spinoff_events

    def spy(*a, **k):
        f.write_text(f.read_text() + "\n")
        return real(*a, **k)
    monkeypatch.setattr(p3a, "spinoff_events", spy)
    fake.install(monkeypatch)
    with pytest.raises(p3a.Phase3AError, match="changed or disappeared while Phase 3A ran"):
        p3a.run(p3a_project, CFG, p3a_project / "out", None)


# =============================================================== absent key (legacy) vs explicit null / malformed block
MALFORMED = [None, "abc", 7, [], [1], True]


def _edit_manifest(path, **kv):
    m = json.loads(path.read_text())
    m.update(kv)
    path.write_text(json.dumps(m))


def test_supplementary_block_distinguishes_absent_null_and_malformed():
    assert io.supplementary_block({}, "m") is None                                  # legacy manifest: key absent
    assert io.supplementary_block({"supplementary_inputs": {}}, "m") == {}          # present, empty object: handled later as incomplete
    for bad in MALFORMED:
        with pytest.raises(io.Phase3BError, match="present but malformed"):
            io.supplementary_block({"supplementary_inputs": bad}, "m")


def test_legacy_manifests_with_absent_key_still_work_in_selection_and_oos(tmp_path, mocked):
    root, paths, cnt = build(tmp_path)
    m = json.loads((paths.phase3a_dir / "run_manifest.json").read_text())
    assert "supplementary_inputs" not in m                                          # synthetic Phase 3A manifest is legacy-shaped
    p3b.run_selection(CFG, paths, None, audited=cnt)
    sel = json.loads((paths.outdir / "run_manifest.json").read_text())
    sel.pop("supplementary_inputs")                                                  # legacy selection manifest: key absent
    (paths.outdir / "run_manifest.json").write_text(json.dumps(sel))
    oos.run_oos(CFG, paths)                                                          # compat preserved (observed-now labelling)
    blk = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())["supplementary_inputs"]
    assert not any(v["historical_hash_established"] for v in blk["files"].values())


@pytest.mark.parametrize("bad", MALFORMED)
def test_selection_fails_closed_on_null_or_malformed_phase3a_block(tmp_path, bad):
    root, paths, cnt = build(tmp_path)
    _edit_manifest(paths.phase3a_dir / "run_manifest.json", supplementary_inputs=bad)
    with pytest.raises(io.Phase3BError, match="Phase 3A manifest: supplementary_inputs is present but malformed"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists()


@pytest.mark.parametrize("bad", ["abc", [], 3])
def test_selection_fails_closed_on_malformed_files_member(tmp_path, bad):
    root, paths, cnt = build(tmp_path)
    _edit_manifest(paths.phase3a_dir / "run_manifest.json", supplementary_inputs={"basis": "observed_at_phase3a_run", "files": bad})
    with pytest.raises(io.Phase3BError, match="malformed|no expected hash"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists()


def test_selection_fails_closed_on_null_files_member(tmp_path):
    root, paths, cnt = build(tmp_path)
    _edit_manifest(paths.phase3a_dir / "run_manifest.json", supplementary_inputs={"basis": "x", "files": None})
    with pytest.raises(io.Phase3BError, match="no expected hash"):
        p3b.run_selection(CFG, paths, None, audited=cnt)


@pytest.mark.parametrize("bad", MALFORMED)
def test_oos_fails_closed_on_null_or_malformed_phase3a_block(tmp_path, mocked, bad):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)                                 # legacy-shaped Phase 3A manifest: selection runs
    _edit_manifest(paths.phase3a_dir / "run_manifest.json", supplementary_inputs=bad)
    with pytest.raises(io.Phase3BError):                                             # the Phase 3A manifest hash chain or the block check stops it
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


@pytest.mark.parametrize("bad", MALFORMED)
def test_oos_fails_closed_on_null_or_malformed_selection_block(tmp_path, mocked, bad):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    _edit_manifest(paths.outdir / "run_manifest.json", supplementary_inputs=bad)
    with pytest.raises(io.Phase3BError, match="selection manifest: supplementary_inputs is present but malformed"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_oos_null_phase3a_block_is_rejected_by_the_block_rule_when_the_chain_allows_it(tmp_path, mocked, monkeypatch):
    """Isolates the block rule from the Phase 3A hash chain by stubbing the chain check."""
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    _edit_manifest(paths.phase3a_dir / "run_manifest.json", supplementary_inputs=None)
    monkeypatch.setattr(oos, "verify_selection", lambda p, h: {"candidate_pool_sha256": "x", "selection_manifest_sha256": "y",
                                                              "man": json.loads((paths.outdir / "run_manifest.json").read_text())})
    monkeypatch.setattr(oos, "verify_input_snapshot", lambda p, m: 0)
    with pytest.raises(io.Phase3BError, match="Phase 3A manifest: supplementary_inputs is present but malformed"):
        oos.run_oos(CFG, paths)
