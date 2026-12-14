"""Phase 3B out-of-sample persistence diagnostics (separate command; run only after the selection pool is frozen).

    python scripts/run_phase3b_oos.py [--oos-outdir results/phase3b_oos] [--overwrite]

Requires statsmodels. Verifies the frozen pool hash, never modifies selection files, writes only to results/phase3b_oos/.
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
from statarb.selection import phase3b_io as io, phase3b_oos as oos  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--oos-outdir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 1
    setup_logging(cfg, ROOT)
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        print("STOP: statsmodels is not installed; the OOS diagnostics cannot run.")
        return 2
    paths = io.default_paths(ROOT, cfg)
    if a.selection_dir:
        paths = replace(paths, outdir=Path(a.selection_dir))
    if a.oos_outdir:
        paths = replace(paths, oos_outdir=Path(a.oos_outdir))
    try:
        oos.run_oos(cfg, paths, overwrite=a.overwrite)
    except io.Phase3BError as exc:
        print(f"STOP: {exc}")
        return 4
    print(f"Phase 3B OOS completed. Outputs in {paths.oos_outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
