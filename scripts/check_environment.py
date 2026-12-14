"""Check that the Python environment can run the project.

    python scripts/check_environment.py

Exit code 0 when every required package imports; 1 otherwise.
"""
from __future__ import annotations

import importlib
import sys

REQUIRED = {
    "numpy": "numerical core",
    "pandas": "data handling",
    "scipy": "statistics",
    "statsmodels": "ADF, KPSS, Engle-Granger, Johansen, OLS (Phase 3)",
    "matplotlib": "charts",
    "yaml": "configuration (PyYAML)",
    "pytest": "tests",
}
OPTIONAL = {"yfinance": "data download (needed on the machine that downloads data)"}


def _probe(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
        return True, str(getattr(mod, "__version__", "unknown version"))
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {sys.platform}")
    missing = []
    for table, required in ((REQUIRED, True), (OPTIONAL, False)):
        for name, why in table.items():
            ok, info = _probe(name)
            tag = "OK     " if ok else ("MISSING" if required else "absent ")
            print(f"  [{tag}] {name:12s} {info if ok else ''}  - {why}")
            if not ok and required:
                missing.append(name)
    if missing:
        print(f"\nMissing required packages: {', '.join(missing)}")
        print("Install with:  pip install -r requirements.txt")
        return 1
    print("\nEnvironment OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
