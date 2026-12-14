"""Repair r2: staged publication and complete protected-input snapshots for Phase 3B selection and OOS.

Synthetic Phase 3A directory only (built by ``test_phase3b_pipeline.build``); ADF/KPSS are stand-ins. Nothing here touches
results/ or data/ of the real project.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from statarb.selection import phase3b as p3b
from statarb.selection import phase3b_io as io
from statarb.selection import phase3b_oos as oos
from statarb.selection import staged_publish as sp
from test_phase3b_pipeline import CFG, build, mocked, sha  # noqa: F401  (mocked is a fixture)


def tree(d: Path) -> dict[str, str]:
    return {p.name: sha(p) for p in sorted(Path(d).iterdir())} if Path(d).exists() else {}


def leftovers(d: Path) -> list[str]:
    return [p.name for p in Path(d).parent.iterdir() if p.name.startswith(f".{Path(d).name}.")]


def _t_config(p):
    p.config_file.write_text(p.config_file.read_text() + "\n# changed during run\n")


def _t_prices(p):
    f = p.processed_dir / "prices_signal_adj_close.csv"
    f.write_text(f.read_text() + "\n")


def _t_p3a(p):
    f = p.phase3a_dir / "spread_diagnostics.csv"
    f.write_text(f.read_text() + "\n")


TAMPER = [(_t_config, "config/config.yaml"), (_t_prices, "processed/prices_signal_adj_close.csv"),
          (_t_p3a, "phase3a/spread_diagnostics.csv")]


def _tamper_after_first_write(monkeypatch, module, fn, paths):
    real = module.write_csv
    state = {"n": 0}

    def wrapped(df, path):
        real(df, path)
        state["n"] += 1
        if state["n"] == 1:                    # staging has started; now an input changes
            fn(paths)
    monkeypatch.setattr(module, "write_csv", wrapped)


# ------------------------------------------------------------------ selection
@pytest.mark.parametrize("fn,needle", TAMPER)
def test_selection_input_change_during_staging_refuses_first_publication(tmp_path, monkeypatch, fn, needle):
    root, paths, cnt = build(tmp_path)
    _tamper_after_first_write(monkeypatch, p3b, fn, paths)
    with pytest.raises(sp.IntegrityError) as ei:
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert needle in str(ei.value)
    assert not paths.outdir.exists() and leftovers(paths.outdir) == []


@pytest.mark.parametrize("fn,needle", TAMPER)
def test_selection_input_change_during_overwrite_keeps_previous_run_byte_identical(tmp_path, monkeypatch, fn, needle):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    before = tree(paths.outdir)
    _tamper_after_first_write(monkeypatch, p3b, fn, paths)
    with pytest.raises(sp.IntegrityError) as ei:
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    assert needle in str(ei.value)
    assert tree(paths.outdir) == before and leftovers(paths.outdir) == []


def test_selection_first_publication_and_overwrite_succeed_with_correct_hashes(tmp_path):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    names = sorted(p3b.SELECTION_FILES + ["run_manifest.json"])
    assert sorted(tree(paths.outdir)) == names and leftovers(paths.outdir) == []
    man = json.loads((paths.outdir / "run_manifest.json").read_text())
    assert man["output_sha256"] == {n: sha(paths.outdir / n) for n in p3b.SELECTION_FILES}
    assert man["candidate_pool_sha256"] == sha(paths.outdir / "candidate_pool.csv")
    assert man["inputs_unchanged"] and man["inputs_sha256_before"] == man["inputs_sha256_after"] == io.hash_inputs(paths)
    first = {n: h for n, h in tree(paths.outdir).items() if n != "run_manifest.json"}
    p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    assert {n: h for n, h in tree(paths.outdir).items() if n != "run_manifest.json"} == first
    assert leftovers(paths.outdir) == []


def test_selection_publication_failure_restores_previous_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_exchange", lambda a, b: False)          # exercise the two-rename fallback
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    before = tree(paths.outdir)
    real = sp._rename

    def failing(src, dst):
        if Path(src).name.startswith(".") and ".staging-" in Path(src).name:   # only the publishing rename (stage -> final) fails
            raise OSError("simulated publication failure")
        real(src, dst)
    monkeypatch.setattr(sp, "_rename", failing)
    with pytest.raises(OSError, match="simulated"):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    assert tree(paths.outdir) == before and leftovers(paths.outdir) == []


def test_selection_exception_during_generation_leaves_nothing(tmp_path, monkeypatch):
    root, paths, cnt = build(tmp_path)
    real = p3b.write_csv
    n = {"i": 0}

    def boom(df, path):
        n["i"] += 1
        if n["i"] == 3:
            raise RuntimeError("generation failed")
        real(df, path)
    monkeypatch.setattr(p3b, "write_csv", boom)
    with pytest.raises(RuntimeError, match="generation failed"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists() and leftovers(paths.outdir) == []


def test_selection_refuses_foreign_files_and_existing_output_without_overwrite(tmp_path):
    root, paths, cnt = build(tmp_path)
    paths.outdir.mkdir(parents=True)
    (paths.outdir / "notes.txt").write_text("mine")
    with pytest.raises(io.Phase3BError, match="not outputs of this command"):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    assert tree(paths.outdir) == {"notes.txt": sha(paths.outdir / "notes.txt")}
    (paths.outdir / "notes.txt").unlink()
    p3b.run_selection(CFG, paths, None, audited=cnt)
    with pytest.raises(io.Phase3BError, match="refusing to overwrite"):
        p3b.run_selection(CFG, paths, None, audited=cnt)


# ------------------------------------------------------------------ OOS
def _prep(tmp_path):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    return root, paths, cnt


@pytest.mark.parametrize("fn,needle", TAMPER)
def test_oos_input_change_during_staging_refuses_first_publication(tmp_path, mocked, monkeypatch, fn, needle):
    root, paths, cnt = _prep(tmp_path)
    _tamper_after_first_write(monkeypatch, oos, fn, paths)
    with pytest.raises(sp.IntegrityError) as ei:
        oos.run_oos(CFG, paths)
    assert needle in str(ei.value)
    assert not paths.oos_outdir.exists() and leftovers(paths.oos_outdir) == []


@pytest.mark.parametrize("fn,needle", TAMPER)
def test_oos_input_change_during_overwrite_keeps_previous_run_byte_identical(tmp_path, mocked, monkeypatch, fn, needle):
    root, paths, cnt = _prep(tmp_path)
    oos.run_oos(CFG, paths)
    before = tree(paths.oos_outdir)
    _tamper_after_first_write(monkeypatch, oos, fn, paths)
    with pytest.raises(sp.IntegrityError) as ei:
        oos.run_oos(CFG, paths, overwrite=True)
    assert needle in str(ei.value)
    assert tree(paths.oos_outdir) == before and leftovers(paths.oos_outdir) == []


def test_oos_first_publication_overwrite_hashes_and_complete_snapshot(tmp_path, mocked):
    root, paths, cnt = _prep(tmp_path)
    oos.run_oos(CFG, paths)
    assert sorted(tree(paths.oos_outdir)) == sorted(oos.OOS_FILES + ["oos_run_manifest.json"]) and leftovers(paths.oos_outdir) == []
    man = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert man["output_sha256"] == {n: sha(paths.oos_outdir / n) for n in oos.OOS_FILES}
    snap = man["inputs_sha256_before"]
    assert snap == man["inputs_sha256_after"]
    for required in ("config/config.yaml", "config/frozen_methodology.json", "src/statarb/data/dividend_units.py",
                     "phase3a/run_manifest.json", "processed/processed_manifest.json", "processed/prices_signal_adj_close.csv",
                     "phase3b/run_manifest.json", "phase3b/candidate_pool.csv"):
        assert required in snap, required
    assert set(io.hash_inputs(paths)) <= set(snap)           # the complete 3B snapshot is a subset of the OOS snapshot
    first = {n: h for n, h in tree(paths.oos_outdir).items() if n != "oos_run_manifest.json"}
    oos.run_oos(CFG, paths, overwrite=True)
    assert {n: h for n, h in tree(paths.oos_outdir).items() if n != "oos_run_manifest.json"} == first
    assert leftovers(paths.oos_outdir) == []


def test_oos_publication_failure_restores_previous_output(tmp_path, mocked, monkeypatch):
    monkeypatch.setattr(sp, "_exchange", lambda a, b: False)
    root, paths, cnt = _prep(tmp_path)
    oos.run_oos(CFG, paths)
    before = tree(paths.oos_outdir)
    real = sp._rename
    monkeypatch.setattr(sp, "_rename", lambda s, d: (_ for _ in ()).throw(OSError("simulated")) if ".staging-" in Path(s).name else real(s, d))
    with pytest.raises(OSError, match="simulated"):
        oos.run_oos(CFG, paths, overwrite=True)
    assert tree(paths.oos_outdir) == before and leftovers(paths.oos_outdir) == []


def test_oos_exception_during_generation_leaves_nothing(tmp_path, mocked, monkeypatch):
    root, paths, cnt = _prep(tmp_path)

    def boom(df, path):
        raise RuntimeError("generation failed")
    monkeypatch.setattr(oos, "write_csv", boom)
    with pytest.raises(RuntimeError, match="generation failed"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists() and leftovers(paths.oos_outdir) == []


def test_oos_snapshot_detects_frozen_and_classifier_changes(tmp_path, mocked, monkeypatch):
    root, paths, cnt = _prep(tmp_path)
    for target in (paths.frozen_json, paths.classifier_file):
        orig = target.read_bytes()

        def tamper(p, t=target):
            t.write_bytes(t.read_bytes() + b"\n")
        _tamper_after_first_write(monkeypatch, oos, tamper, paths)
        with pytest.raises(sp.IntegrityError) as ei:
            oos.run_oos(CFG, paths)
        assert target.name in str(ei.value)
        assert not paths.oos_outdir.exists()
        target.write_bytes(orig)
        monkeypatch.undo()
        from fake_statsmodels import install
        install(monkeypatch)


# ------------------------------------------------------------------ helpers
def test_snapshot_diff_names_changed_missing_and_new():
    assert sp.snapshot_diff({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "9", "d": "4"}) == ["b", "c (missing now)", "d (new)"]


def test_failed_publication_and_failed_restore_preserves_backup_and_says_where(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_exchange", lambda a, b: False)
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    before = tree(paths.outdir)
    real = sp._rename

    def failing(src, dst):
        if ".staging-" in Path(src).name or ".backup-" in Path(src).name:
            raise OSError("simulated")
        real(src, dst)
    monkeypatch.setattr(sp, "_rename", failing)
    with pytest.raises(io.Phase3BError, match="preserved at"):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    backups = [p for p in paths.outdir.parent.iterdir() if ".backup-" in p.name]
    assert len(backups) == 1 and tree(backups[0]) == before


def _del_config(p):
    p.config_file.unlink()


def _del_prices(p):
    (p.processed_dir / "prices_signal_adj_close.csv").unlink()


def _del_p3a_output(p):
    (p.phase3a_dir / "spread_diagnostics.csv").unlink()


@pytest.mark.parametrize("fn,needle", [(_del_config, "config.yaml"), (_del_prices, "prices_signal_adj_close"), (_del_p3a_output, "spread_diagnostics")])
def test_selection_input_deleted_during_staging_is_an_integrity_error_naming_it(tmp_path, monkeypatch, fn, needle):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    before = tree(paths.outdir)
    _tamper_after_first_write(monkeypatch, p3b, fn, paths)
    with pytest.raises(sp.IntegrityError, match=needle):
        p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    assert tree(paths.outdir) == before and leftovers(paths.outdir) == []


def test_missing_protected_input_at_start_is_an_explicit_error_and_writes_nothing(tmp_path):
    root, paths, cnt = build(tmp_path)
    paths.config_file.unlink()
    with pytest.raises(io.MissingInputError, match="config.yaml"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists() and leftovers(paths.outdir) == []


@pytest.mark.parametrize("fn,needle", [(_del_config, "config.yaml"), (_del_p3a_output, "spread_diagnostics")])
def test_oos_input_deleted_during_staging_is_an_integrity_error_naming_it(tmp_path, mocked, monkeypatch, fn, needle):
    root, paths, cnt = _prep(tmp_path)
    oos.run_oos(CFG, paths)
    before = tree(paths.oos_outdir)
    _tamper_after_first_write(monkeypatch, oos, fn, paths)
    with pytest.raises(sp.IntegrityError, match=needle):
        oos.run_oos(CFG, paths, overwrite=True)
    assert tree(paths.oos_outdir) == before and leftovers(paths.oos_outdir) == []


def test_selection_and_oos_overwrite_in_exchange_mode_end_to_end(tmp_path, mocked):
    root, paths, cnt = _prep(tmp_path)
    oos.run_oos(CFG, paths)
    sel_before = tree(paths.outdir)
    p3b.run_selection(CFG, paths, None, audited=cnt, overwrite=True)
    oos.run_oos(CFG, paths, overwrite=True)
    assert {k: v for k, v in tree(paths.outdir).items() if k != "run_manifest.json"} == {k: v for k, v in sel_before.items() if k != "run_manifest.json"}
    assert leftovers(paths.outdir) == [] and leftovers(paths.oos_outdir) == []
