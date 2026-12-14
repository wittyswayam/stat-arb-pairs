"""Phase 3A: walk-forward statistical screening of the primary and expanded universes.

    python scripts/run_phase3a.py [--outdir results/phase3a] [--windows train-02 validation-00]

Requires statsmodels. Uses only data/processed (hash-verified against processed_manifest.json); downloads nothing.
Outputs (results/phase3a/): candidate_pairs, window_manifest, integration_pretests, pair_screening, engle_granger_results,
fdr_results, johansen_results, spread_diagnostics, reconciliation, universe_comparison, pair_stability (CSV),
phase3a_summary.md and run_manifest.json. Stops (non-zero exit) on any stop condition; nothing is silently worked around.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statarb.config import ConfigError, load_config  # noqa: E402
from statarb.logging_utils import get_logger, setup_logging  # noqa: E402
from statarb.selection import outputs as out  # noqa: E402
from statarb.selection import phase3a as p3  # noqa: E402
from statarb.selection import reporting as rep  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--outdir", default=str(ROOT / "results" / "phase3a"))
    ap.add_argument("--windows", nargs="*", help="restrict to these window ids (partial run; flagged in the manifest)")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 1
    setup_logging(cfg, ROOT)
    log = get_logger("statarb.run_phase3a")
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        print("STOP: statsmodels is not installed; Phase 3A cannot run (no substitute implementations are used).")
        return 2
    frozen = json.loads((ROOT / "config" / "frozen_methodology.json").read_text())
    if hashlib.sha256((ROOT / frozen["file"]).read_bytes()).hexdigest() != frozen["sha256"]:
        print("STOP: frozen dividend-unit methodology hash differs.")
        return 3
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        res = p3.run(ROOT, cfg, outdir, a.windows)
    except p3.Phase3AError as exc:
        log.error("STOP: %s", exc)
        print(f"STOP: {exc}")
        return 4
    partial = bool(a.windows)
    recon = p3.reconcile(res, full_run=True)
    tabs = out.tables(res, cfg["selection"]["formation_window_days"])
    for name, df in tabs.items():
        out.write_csv(df, outdir / name)
    out.write_csv(recon, outdir / "reconciliation.csv")
    counts = out.status_counts(res)
    comp = rep.universe_comparison(res["fdr"], res["spread"])
    out.write_csv(comp, outdir / "universe_comparison.csv")
    out.write_csv(rep.pair_stability(res["fdr"], res["spread"]), outdir / "pair_stability.csv")
    status = ("partial_run_requested_windows_only" if partial else
              ("completed" if (counts["class"] == "success").all() or not (counts["class"] == "failed").any() else "completed_with_failed_tests"))
    if not recon["match"].all() and not partial:
        status += "_reconciliation_mismatch"
    manifest = out.build_manifest(cfg, Path(a.config), res["inputs"], status, outdir, counts, recon,
                                  {"windows_run": sorted(set(res["fdr"]["window_id"])) if len(res["fdr"]) else []})
    (outdir / "phase3a_summary.md").write_text(rep.summary_markdown(res, counts, recon, comp, cfg, manifest), encoding="utf-8")
    manifest["output_sha256"] = out.file_hashes(outdir)
    (outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"Phase 3A {status}. Outputs in {outdir}")
    return 0 if status in ("completed", "completed_with_failed_tests") or partial else 5


if __name__ == "__main__":
    raise SystemExit(main())
