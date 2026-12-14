"""Provenance of two upstream files that downstream phases read but earlier manifests do not hash (repair r2).

* ``processed/signal_series_source.csv`` (read by Phase 3A) is not listed in ``processed_manifest.json`` ``files``.
* ``tables/phase2_universes.csv`` (read by Phase 3A) is not in the Phase 3A ``output_sha256``.

Historical manifests are never rewritten, and a hash computed today is NEVER presented as a hash recorded at the time.
Every record here therefore carries a ``basis``:

* ``recorded_by_phase2``      : hash written into the processed manifest ``supplementary_files`` by a (future) Phase 2 run;
* ``observed_at_phase3a_run`` / ``observed_at_phase3b_run`` / ``observed_at_oos_run``: hash of the file as found when that
  stage ran. This proves the file did not change DURING that stage (and, if an earlier stage recorded a hash, that it equals it).
  It does not prove what the file contained when Phase 2 or earlier stages ran, unless an earlier record exists.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

SIGNAL_SOURCE = "processed/signal_series_source.csv"
UNIVERSES = "tables/phase2_universes.csv"
NAMES = (SIGNAL_SOURCE, UNIVERSES)


def locate(root: Path, cfg: dict[str, Any]) -> dict[str, Path]:
    root = Path(root)
    return {SIGNAL_SOURCE: root / cfg["paths"]["processed_dir"] / "signal_series_source.csv",
            UNIVERSES: root / cfg["paths"]["tables_dir"] / "phase2_universes.csv"}


def observe(files: dict[str, Path]) -> dict[str, str | None]:
    """SHA-256 of each file as it is now; ``None`` when the file does not exist."""
    out: dict[str, str | None] = {}
    for n, p in files.items():
        p = Path(p)
        out[n] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def mismatches(recorded: dict[str, Any] | None, observed: dict[str, str | None]) -> list[str]:
    """Names whose recorded hash differs from the observed one (only names that were recorded are checked)."""
    bad = []
    for n, rec in (recorded or {}).items():
        want = rec["sha256"] if isinstance(rec, dict) else rec
        if n in observed and observed[n] != want:
            bad.append(n)
    return sorted(bad)


class ProvenanceError(RuntimeError):
    """A supplementary file is missing, a record is incomplete/malformed, or a hash differs. Never downgraded to a warning."""


_HEX = set("0123456789abcdef")


def _valid_sha(h: Any) -> bool:
    return isinstance(h, str) and len(h) == 64 and set(h.lower()) <= _HEX


def check(observed: dict[str, str | None], recorded: dict[str, Any] | None, *, record_present: bool, stage: str) -> None:
    """Explicit verification; raises ProvenanceError listing EVERY problem.

    * a file that does not exist now is always an error (it cannot pass by being absent at both ends of a run);
    * when an upstream record exists (``record_present``), it must name every supplementary file with a well-formed hash
      (a missing or malformed expected hash is an error) and each recorded hash must equal the observed one;
    * when no upstream record exists (historical runs) nothing can be compared; the caller labels the hashes as observed-now.
    """
    problems: list[str] = []
    for n in NAMES:
        if observed.get(n) is None:
            problems.append(f"{n}: file is missing")
    if record_present:
        rec = {n: (v["sha256"] if isinstance(v, dict) and "sha256" in v else v if isinstance(v, str) else None)
               for n, v in (recorded or {}).items()}
        for n in NAMES:
            if n not in rec:
                problems.append(f"{n}: no expected hash in the upstream record")
            elif not _valid_sha(rec[n]):
                problems.append(f"{n}: expected hash in the upstream record is malformed ({rec[n]!r})")
            elif observed.get(n) is not None and observed[n] != rec[n].lower():
                problems.append(f"{n}: hash {observed[n]} differs from the recorded {rec[n]}")
    if problems:
        raise ProvenanceError(f"{stage}: upstream provenance check failed: " + "; ".join(problems))


ESTABLISHED_BASES = ("recorded_by_phase2", "observed_at_phase3a_run")


def record(observed: dict[str, str | None], basis: str, recorded_upstream: dict[str, Any] | None,
           upstream_basis: str | None = None) -> dict[str, Any]:
    """Manifest block: hashes, how each was obtained, and whether an upstream record exists to compare with.

    ``historical_hash_established`` is True only when an EARLIER stage (Phase 2 or Phase 3A) recorded the hash and the current
    file equals it; a record made by Phase 3B or OOS themselves does not establish the state at Phase 2/3A time.
    """
    up = {n: (v["sha256"] if isinstance(v, dict) else v) for n, v in (recorded_upstream or {}).items()}
    est = upstream_basis in ESTABLISHED_BASES
    return {"basis": basis, "upstream_basis": upstream_basis if up else None,
            "files": {n: {"sha256": h, "upstream_recorded_sha256": up.get(n),
                          "historical_hash_established": bool(n in up and est and up[n] == h),
                          "note": (f"equals the hash recorded upstream ({upstream_basis})" if n in up and up[n] == h else
                                   "no upstream hash was recorded; this is the hash observed at this stage, not a historical hash"
                                   if n not in up else "DIFFERS from the upstream record")}
                      for n, h in observed.items()}}
