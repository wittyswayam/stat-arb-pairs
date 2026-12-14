"""Phase 3B selection: economic filters, ordered candidate pool, pool comparisons, IVV|SPY reports.

    python scripts/run_phase3b.py [--outdir results/phase3b] [--expect-phase3a-manifest-sha256 HEX] [--overwrite]

Reads results/phase3a/ and data/processed/ strictly read-only. Needs no statsmodels. Does not run the OOS diagnostics
(see scripts/run_phase3b_oos.py). The optional manifest-hash flag is record-only unless given, in which case a mismatch stops the run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import replace  # noqa: E402

from statarb.config import ConfigError, load_config  # noqa: E402
from statarb.logging_utils import setup_logging  # noqa: E402
from statarb.selection import phase3b, phase3b_io as io  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--expect-phase3a-manifest-sha256", default=None)
    ap.add_argument("--overwrite", action="store_true", help="allow replacing existing Phase 3B selection outputs")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 1
    setup_logging(cfg, ROOT)
    paths = io.default_paths(ROOT, cfg)
    if a.outdir:
        paths = replace(paths, outdir=Path(a.outdir))
    try:
        res = phase3b.run_selection(cfg, paths, a.expect_phase3a_manifest_sha256, overwrite=a.overwrite)
    except io.Phase3BError as exc:
        print(f"STOP: {exc}")
        return 4
    print(f"Phase 3B selection completed. Outputs in {paths.outdir}. candidate_pool_sha256={res['manifest']['candidate_pool_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
