"""Staged, verified, rollback-safe publication of a Phase 3B output directory (repair r2).

Sequence (the same for the selection and the OOS command):
  1. validate the final directory (a refusal here writes nothing);
  2. take the COMPLETE protected-input snapshot (done by the caller before the calculation, passed in as ``initial``);
  3. calculation (caller);
  4. write every CSV and the manifest into a temporary SIBLING directory (same parent, hence the same filesystem);
  5. verify the staged files against the hashes recorded in the staged manifest;
  6. recompute the complete snapshot with the same function, 7. compare with ``initial``;
  8. any difference -> IntegrityError naming the changed inputs, nothing is published;
  9. publish by directory rename; an existing completed directory is first renamed to a backup sibling and is
     restored if the publishing rename fails; the backup is deleted only after success;
 10. the staging directory is removed on every failure path.
The final directory therefore either holds the previous complete run or the new complete run, never a partial one.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Callable

from statarb.selection import phase3b_io as io

log = logging.getLogger(__name__)


class IntegrityError(io.Phase3BError):
    """A protected input changed (or staged outputs do not match their manifest): nothing was published."""


def _rename(src: Path, dst: Path) -> None:       # seam so publication failures can be simulated in tests
    os.rename(src, dst)


_AT_FDCWD, _RENAME_EXCHANGE = -100, 2


def _exchange(a: Path, b: Path) -> bool:
    """Atomically swap two directories (Linux renameat2 RENAME_EXCHANGE). False when unsupported; raises OSError on other failures."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.renameat2
    except (OSError, AttributeError):
        return False
    r = fn(_AT_FDCWD, os.fsencode(str(a)), _AT_FDCWD, os.fsencode(str(b)), _RENAME_EXCHANGE)
    if r == 0:
        return True
    err = ctypes.get_errno()
    if err in (38, 22, 95):                  # ENOSYS, EINVAL (fs lacks support), EOPNOTSUPP
        return False
    raise OSError(err, os.strerror(err), f"{a} <-> {b}")


def _fsync_path(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(d: Path) -> None:
    for f in sorted(d.iterdir()):
        if f.is_file():
            _fsync_path(f)
    _fsync_path(d)


def take_snapshot(fn: Callable[[], dict[str, str]], label: str) -> dict[str, str]:
    """Run a snapshot function; a protected input that is missing/unreadable becomes an IntegrityError naming it."""
    try:
        return fn()
    except IntegrityError:
        raise
    except (OSError, ValueError, KeyError, io.Phase3BError) as exc:
        raise IntegrityError(f"{label}: a protected input is missing or unreadable at the final check ({exc}); nothing was published") from exc


def snapshot_diff(before: dict[str, str], after: dict[str, str]) -> list[str]:
    names = sorted(set(before) | set(after))
    out = []
    for n in names:
        if n not in after:
            out.append(f"{n} (missing now)")
        elif n not in before:
            out.append(f"{n} (new)")
        elif before[n] != after[n]:
            out.append(n)
    return out


def leftovers(final: Path) -> dict[str, list[Path]]:
    """Hidden sibling directories left by an interrupted run."""
    par = Path(final).parent
    pre = f".{Path(final).name}."
    items = sorted(par.iterdir()) if par.exists() else []
    return {"staging": [p for p in items if p.name.startswith(pre + "staging-")],
            "backup": [p for p in items if p.name.startswith(pre + "backup-")]}


def check_final_dir(final: Path, known_files: list[str], overwrite: bool) -> bool:
    """Validate the destination. Returns True when a completed previous run exists (and may be replaced)."""
    final = Path(final)
    lo = leftovers(final)
    if lo["backup"] and not final.exists():
        raise io.Phase3BError(f"an interrupted publication was detected: {final} is missing but a previous run is preserved at "
                              f"{[str(p) for p in lo['backup']]}; restore it with staged_publish.recover_interrupted({str(final)!r}) "
                              "or rename it back by hand; nothing was changed")
    if lo["staging"] or lo["backup"]:
        log.warning("stale publication leftovers next to %s (ignored, not deleted): %s", final,
                    [str(p) for p in lo["staging"] + lo["backup"]])
    if final.exists() and not final.is_dir():
        raise io.Phase3BError(f"{final} exists and is not a directory")
    if not final.exists():
        return False
    present = sorted(p.name for p in final.iterdir())
    if not present:
        return False
    foreign = [n for n in present if n not in known_files]
    if foreign:
        raise io.Phase3BError(f"{final} contains files that are not outputs of this command {foreign[:5]}; refusing to replace the "
                              "directory (nothing is deleted or moved)")
    if not overwrite:
        raise io.Phase3BError(f"{final} already contains outputs {present[:3]}...; refusing to overwrite (use --overwrite)")
    return True


def recover_interrupted(final: Path) -> str:
    """Explicit (never automatic) recovery: if ``final`` is missing and exactly one backup exists, rename the backup back."""
    final = Path(final)
    lo = leftovers(final)
    if final.exists():
        raise io.Phase3BError(f"{final} exists; nothing to recover")
    if len(lo["backup"]) != 1:
        raise io.Phase3BError(f"expected exactly one backup next to {final}, found {[str(p) for p in lo['backup']]}")
    os.rename(lo["backup"][0], final)
    _fsync_path(final.parent)
    return str(final)


def _manifest_hashes(d: Path, manifest_name: str) -> dict[str, str]:
    man = json.loads((d / manifest_name).read_text(encoding="utf-8"))
    h = man.get("output_sha256")
    if not isinstance(h, dict) or not h:
        raise IntegrityError(f"{manifest_name} has no output_sha256")
    return h


def verify_dir(d: Path, expected_files: list[str], manifest_name: str, recorded: dict[str, str] | None = None) -> None:
    """File set == expected + manifest, and every file hashes to the manifest's output_sha256 (and to ``recorded`` if given)."""
    found = sorted(p.name for p in Path(d).iterdir())
    want = sorted(set(expected_files) | {manifest_name})
    if found != want:
        raise IntegrityError(f"{d} holds {found}, expected {want}")
    hashes = _manifest_hashes(Path(d), manifest_name)
    if sorted(hashes) != sorted(expected_files) or (recorded is not None and recorded != hashes):
        raise IntegrityError(f"{manifest_name} output_sha256 does not list exactly the expected files (or differs from the hashes recorded in memory)")
    bad = [n for n, h in hashes.items() if io.sha256_file(Path(d) / n) != h]
    if bad:
        raise IntegrityError(f"files differ from the hashes recorded in {manifest_name}: {bad}")


def publish_staged(final: Path, *, known_files: list[str], manifest_name: str, overwrite: bool,
                   initial: dict[str, str], snapshot_fn: Callable[[], dict[str, str]],
                   write_outputs: Callable[[Path], dict[str, str]], label: str) -> str:
    """``write_outputs(stage_dir)`` must write all CSVs and the manifest and return {csv name: sha256 it recorded}.

    Returns the publication mode used: ``first``, ``exchange`` or ``rename_pair``.
    """
    final = Path(final)
    had_previous = check_final_dir(final, known_files, overwrite)
    final.parent.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    stage = final.parent / f".{final.name}.staging-{tag}"
    backup = final.parent / f".{final.name}.backup-{tag}"
    outputs = [n for n in known_files if n != manifest_name]
    stage.mkdir()
    try:
        recorded = write_outputs(stage)
        verify_dir(stage, outputs, manifest_name, recorded)
        now = take_snapshot(snapshot_fn, label)
        changed = snapshot_diff(initial, now)
        if changed:
            raise IntegrityError(f"{label}: protected input changed while the run was in progress: {changed[:8]}"
                                 f"{' ...' if len(changed) > 8 else ''}; nothing was published")
        _fsync_tree(stage)
        if not final.exists():
            _rename(stage, final)
            mode = "first"
        elif _exchange(stage, final):
            mode = "exchange"                      # stage now holds the PREVIOUS run
            try:
                verify_dir(final, outputs, manifest_name)
            except BaseException:
                if not _exchange(stage, final):    # swap back: previous run restored atomically
                    raise
                raise
        else:
            mode = "rename_pair"
            _rename(final, backup)
            try:
                _rename(stage, final)
                verify_dir(final, outputs, manifest_name)
            except BaseException as exc:
                try:
                    if final.exists():
                        shutil.rmtree(final, ignore_errors=True)
                    _rename(backup, final)          # restore the previous completed run
                except BaseException as exc2:
                    raise io.Phase3BError(f"publication failed AND automatic restore failed; the previous completed run is "
                                          f"preserved at {backup} (rename it back to {final.name})") from exc2
                raise exc
            shutil.rmtree(backup, ignore_errors=True)
        _fsync_path(final.parent)
        return mode
    finally:
        shutil.rmtree(stage, ignore_errors=True)
