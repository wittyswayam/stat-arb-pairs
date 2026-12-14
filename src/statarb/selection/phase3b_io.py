"""Phase 3B inputs: byte-level hashing, Phase 3A directory verification and loading (read-only)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statarb.selection import phase3b_constants as K

KEY = ["universe", "window_id", "pair_id"]


class Phase3BError(RuntimeError):
    """A hard stop: the run halts and writes nothing rather than working around the problem."""


class CoefficientMismatchError(Phase3BError):
    """Refitted OLS alpha/beta differ from the Phase 3A stored values beyond RTOL/ATOL."""


@dataclass(frozen=True)
class Paths:
    config_file: Path
    frozen_json: Path
    classifier_file: Path
    processed_dir: Path
    phase3a_dir: Path
    outdir: Path
    oos_outdir: Path
    signal_source_file: Path | None = None      # upstream provenance files (see selection/provenance.py)
    universes_file: Path | None = None


def default_paths(root: Path, cfg: dict[str, Any]) -> Paths:
    return Paths(config_file=root / "config" / "config.yaml", frozen_json=root / "config" / "frozen_methodology.json",
                 classifier_file=root / "src" / "statarb" / "data" / "dividend_units.py",
                 processed_dir=root / cfg["paths"]["processed_dir"], phase3a_dir=root / cfg["paths"]["results_dir"] / "phase3a",
                 outdir=root / cfg["paths"]["results_dir"] / "phase3b", oos_outdir=root / cfg["paths"]["results_dir"] / "phase3b_oos",
                 signal_source_file=root / cfg["paths"]["processed_dir"] / "signal_series_source.csv",
                 universes_file=root / cfg["paths"]["tables_dir"] / "phase2_universes.csv")


def sha256_file(p: Path) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()  # raw bytes, never text
    except FileNotFoundError as exc:
        raise MissingInputError(f"required file is missing: {p}") from exc


class MissingInputError(Phase3BError, FileNotFoundError):
    """A required (protected) file does not exist. Both a Phase3BError and a FileNotFoundError."""


def _manifest_files(man: dict[str, Any]) -> dict[str, str]:
    return {n: (m["sha256"] if isinstance(m, dict) else m) for n, m in man["files"].items()}


def hash_inputs(paths: Paths) -> dict[str, str]:
    """SHA-256 of every protected input (Phase 3A manifest + outputs, processed manifest + files, config, frozen, classifier)."""
    h: dict[str, str] = {}
    h["phase3a/run_manifest.json"] = sha256_file(paths.phase3a_dir / "run_manifest.json")
    p3a = json.loads((paths.phase3a_dir / "run_manifest.json").read_text())
    for n in sorted(p3a["output_sha256"]):
        h[f"phase3a/{n}"] = sha256_file(paths.phase3a_dir / n)
    pm = paths.processed_dir / "processed_manifest.json"
    h["processed/processed_manifest.json"] = sha256_file(pm)
    for n in sorted(_manifest_files(json.loads(pm.read_text()))):
        h[f"processed/{n}"] = sha256_file(paths.processed_dir / n)
    h["config/config.yaml"] = sha256_file(paths.config_file)
    h["config/frozen_methodology.json"] = sha256_file(paths.frozen_json)
    h["src/statarb/data/dividend_units.py"] = sha256_file(paths.classifier_file)
    return h


def supplementary_files(paths: Paths) -> dict[str, Path]:
    """Upstream files read by Phase 3A that earlier manifests do not hash (kept OUT of ``hash_inputs``: that snapshot's key set is
    part of the historical selection manifest and must not change)."""
    from statarb.selection import provenance as prov
    return {n: p for n, p in ((prov.SIGNAL_SOURCE, paths.signal_source_file), (prov.UNIVERSES, paths.universes_file)) if p is not None}


def hash_supplementary(paths: Paths) -> dict[str, str]:
    from statarb.selection import provenance as prov
    obs = prov.observe(supplementary_files(paths))
    return {f"supplementary/{n}": (h or "ABSENT") for n, h in obs.items()}


def full_snapshot(paths: Paths) -> dict[str, str]:
    """``hash_inputs`` plus the supplementary files (used for the in-run integrity comparison; the manifest keeps them separate)."""
    return {**hash_inputs(paths), **hash_supplementary(paths)}


def supplementary_block(manifest: dict[str, Any], label: str) -> dict[str, Any] | None:
    """The ``supplementary_inputs`` block of an earlier manifest.

    Key genuinely ABSENT (legacy manifest) -> ``None`` (no record; hashes will be labelled observed-now).
    Key PRESENT but null or not an object -> ``Phase3BError`` (malformed provenance record, fail closed).
    """
    if "supplementary_inputs" not in manifest:
        return None
    blk = manifest["supplementary_inputs"]
    if not isinstance(blk, dict):
        raise Phase3BError(f"{label}: supplementary_inputs is present but malformed ({type(blk).__name__}, expected an object); "
                           "a null or non-object record is never treated as 'no record'")
    return blk


def verify_supplementary(paths: Paths, earlier_blocks: list[dict[str, Any]], basis: str) -> dict[str, Any]:
    """Verify the supplementary files against EVERY earlier record in ``earlier_blocks`` (blocks as written by earlier stages).

    Missing file, missing/malformed expected hash, or mismatch -> ``Phase3BError``. With no earlier record the hashes are
    recorded as OBSERVED NOW (``historical_hash_established`` false).
    """
    from statarb.selection import provenance as prov
    obs = prov.observe(supplementary_files(paths))
    blocks = [b for b in earlier_blocks if b is not None]          # a PRESENT but empty/incomplete block is an error, not "no record"
    try:
        if not blocks:
            prov.check(obs, None, record_present=False, stage=basis)
        for b in blocks:
            files = b.get("files")
            if files is not None and not isinstance(files, dict):
                raise Phase3BError(f"{basis}: supplementary_inputs.files is malformed ({type(files).__name__}, expected an object)")
            prov.check(obs, files or {}, record_present=True, stage=f"{basis} vs {b.get('basis')}")
    except prov.ProvenanceError as exc:
        raise Phase3BError(str(exc)) from exc
    first = blocks[0] if blocks else {}
    return prov.record(obs, basis, {n: v["sha256"] for n, v in first.get("files", {}).items()}, first.get("basis"))


def verify_phase3a_dir(paths: Paths, expect_manifest_sha256: str | None = None) -> dict[str, Any]:
    """'Phase 3A directory checks' (spec section 1): internal consistency of results/phase3a/. No zip is ever read."""
    mp = paths.phase3a_dir / "run_manifest.json"
    if not mp.exists():
        raise Phase3BError(f"Phase 3A run_manifest.json not found in {paths.phase3a_dir}")
    man = json.loads(mp.read_text())
    if man.get("run_status") != "completed":
        raise Phase3BError(f"Phase 3A run_status is {man.get('run_status')!r}, not 'completed'")
    if man.get("reconciliation_all_match") is not True:
        raise Phase3BError("Phase 3A reconciliation_all_match is not true")
    file_ok = {n: bool((paths.phase3a_dir / n).exists() and sha256_file(paths.phase3a_dir / n) == want)
               for n, want in man["output_sha256"].items()}
    bad = [n for n, ok in file_ok.items() if not ok]
    if bad:
        raise Phase3BError(f"Phase 3A outputs differ from run_manifest.json output_sha256: {sorted(bad)}")
    if man["config_file_sha256"] != sha256_file(paths.config_file):
        raise Phase3BError("config.yaml differs from the config recorded by the Phase 3A run")
    frozen = json.loads(paths.frozen_json.read_text())
    if sha256_file(paths.classifier_file) != frozen["sha256"]:
        raise Phase3BError("frozen dividend-unit classifier hash differs from config/frozen_methodology.json")
    if man["frozen_methodology_sha256_recorded"] != frozen["sha256"]:
        raise Phase3BError("Phase 3A recorded a different frozen-methodology hash")
    observed = sha256_file(mp)
    if expect_manifest_sha256 is not None and observed != expect_manifest_sha256.lower():
        raise Phase3BError(f"Phase 3A run_manifest.json sha256 {observed} != expected {expect_manifest_sha256}")
    pm = json.loads((paths.processed_dir / "processed_manifest.json").read_text())
    badp = [n for n, want in _manifest_files(pm).items() if sha256_file(paths.processed_dir / n) != want]
    if badp:
        raise Phase3BError(f"processed files differ from processed_manifest.json: {sorted(badp)}")
    if man["processed_processing_fingerprint"] != pm["processing_fingerprint"]:
        raise Phase3BError("processing fingerprint differs between the Phase 3A manifest and processed_manifest.json")
    return {"run_status": man["run_status"], "reconciliation_all_match": True, "input_manifest_sha256": observed,
            "expected_manifest_sha256": expect_manifest_sha256, "manifest_sha256_enforced": expect_manifest_sha256 is not None,
            "n_output_files_verified": len(man["output_sha256"]), "output_hash_results": dict(sorted(file_ok.items())), "processing_fingerprint": pm["processing_fingerprint"],
            "phase3a_python": man.get("python"), "phase3a_statsmodels": man.get("libraries", {}).get("statsmodels")}


def _read(paths: Paths, name: str, cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(paths.phase3a_dir / name)
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise Phase3BError(f"{name}: missing columns {miss}")
    if df[KEY].isna().any().any():
        raise Phase3BError(f"{name}: null join key")
    if df.duplicated(KEY).any():
        raise Phase3BError(f"{name}: duplicated join key {df[df.duplicated(KEY, keep=False)][KEY].head(3).values.tolist()}")
    return df


def load_candidates(paths: Paths, audited: dict[str, int] | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (candidates joined across the four Phase 3A tables, window manifest). Hard stops on any inconsistency."""
    fdr = _read(paths, "fdr_results.csv", KEY + ["period", "group", "ticker_y", "ticker_x", "bh_denominator", "spinoff_excluded",
                                                  "i1_status_pair", "eg_p_adjusted", "p_reason", "q_selection", "fdr_reject_selection"])
    eg = _read(paths, "engle_granger_results.csv", KEY + ["p_adj_bonferroni2", "status"])
    sd = _read(paths, "spread_diagnostics.csv", KEY + ["ols_status", "ols_alpha", "ols_beta"])
    ps = _read(paths, "pair_screening.csv", KEY + ["n_obs", "n_filled_y", "n_filled_x", "data_status"])
    if fdr["fdr_reject_selection"].isna().any():
        raise Phase3BError("fdr_results.csv: null fdr_reject_selection")
    cand = fdr[fdr["fdr_reject_selection"].astype(bool)].copy()
    counts = cand.groupby("universe").size().reindex(list(K.UNIVERSES), fill_value=0).to_dict()
    if audited is not None and counts != audited:
        raise Phase3BError(f"recomputed FDR candidate counts {counts} differ from the audited {audited}")
    for name, df, cols in (("engle_granger_results", eg, ["p_adj_bonferroni2", "status"]),
                           ("spread_diagnostics", sd, ["ols_status", "ols_alpha", "ols_beta"]),
                           ("pair_screening", ps, ["n_obs", "n_filled_y", "n_filled_x", "data_status"])):
        m = cand[KEY].merge(df[KEY + cols], on=KEY, how="left", indicator=True)
        if (m["_merge"] != "both").any():
            raise Phase3BError(f"FDR candidates without a matching row in {name}.csv")
        cand = cand.merge(df[KEY + cols], on=KEY, how="left")
    if not np.isclose(cand["eg_p_adjusted"].astype(float), cand["p_adj_bonferroni2"].astype(float), rtol=K.EG_P_RTOL, atol=0).all():
        raise Phase3BError("eg_p_adjusted differs from p_adj_bonferroni2 for some candidate")
    if (cand["status"] != "ok").any() or (cand["ols_status"] != "ok").any() or not np.isfinite(cand[["ols_alpha", "ols_beta"]].astype(float)).all().all():
        raise Phase3BError("a candidate has a non-ok Engle-Granger/OLS status or non-finite alpha/beta")
    wm = pd.read_csv(paths.phase3a_dir / "window_manifest.csv")
    need = ["window_id", "period", "available", "formation_start", "formation_end", "trading_start", "trading_end", "n_trading_days"]
    if [c for c in need if c not in wm.columns]:
        raise Phase3BError("window_manifest.csv: missing columns")
    wm["available"] = wm["available"].astype(bool)
    av = wm[wm["available"]].reset_index(drop=True)
    if not set(cand["window_id"]) <= set(av["window_id"]):
        raise Phase3BError("a candidate belongs to a window that is not available")
    return cand.sort_values(KEY, kind="mergesort").reset_index(drop=True), av


def load_signal_panel(paths: Paths) -> pd.DataFrame:
    sp = pd.read_csv(paths.processed_dir / "prices_signal_adj_close.csv", index_col=0, parse_dates=True)
    if not sp.index.is_monotonic_increasing or sp.index.has_duplicates:
        raise Phase3BError("signal panel index is not strictly increasing")
    return sp
