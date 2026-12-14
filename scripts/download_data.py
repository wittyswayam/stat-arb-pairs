"""Download raw Yahoo Finance data for the whole project universe.

Run from the repository root (works the same on Windows, macOS and Linux):

    python scripts/download_data.py               # download everything
    python scripts/download_data.py --dry-run     # list what would be downloaded
    python scripts/download_data.py --tickers SPY XOM
    python scripts/download_data.py --force       # re-download existing files

Output: data/raw/yahoo/<TICKER>.csv and data/raw/yahoo/manifest.json
Re-running resumes: tickers that already have a file are kept unless --force.
Exit code: 0 if every ticker succeeded, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statarb.config import ConfigError, load_config  # noqa: E402
from statarb.data.download import _all_tickers, download_all, end_exclusive  # noqa: E402
from statarb.logging_utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--tickers", nargs="+", help="only these tickers (default: whole universe)")
    parser.add_argument("--force", action="store_true", help="re-download even if a file exists")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    setup_logging(cfg, project_root=ROOT)

    tickers = args.tickers or _all_tickers(cfg)
    if args.dry_run:
        d = cfg["data"]
        print(f"Source        : {d['primary_source']} (auto_adjust={d['download']['auto_adjust']}, "
              f"actions={d['download']['actions']})")
        print(f"Date range    : {d['start_date']} to {d['end_date']} (end-exclusive {end_exclusive(d['end_date'])})")
        print(f"Output folder : {ROOT / cfg['paths']['raw_dir'] / d['raw_subdir']}")
        print(f"Tickers ({len(tickers)}): {' '.join(tickers)}")
        return 0

    manifest = download_all(cfg, ROOT, tickers=args.tickers, force=args.force)
    if manifest["n_failed"]:
        failed = [t["ticker"] for t in manifest["tickers"] if t["status"] == "failed"]
        print(f"\n{manifest['n_failed']} ticker(s) failed: {', '.join(failed)}. "
              "Re-run the same command to retry only those.", file=sys.stderr)
        return 1
    print(f"\nAll {manifest['n_tickers']} tickers OK. Manifest written next to the CSV files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
