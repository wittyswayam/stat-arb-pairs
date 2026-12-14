"""Run the synthetic suites without proprietary inputs or frozen results."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ("test_config.py", "test_phase4_config.py", "test_phase4_engine.py",
         "test_windows.py", "test_phase3a_pure.py", "test_phase3b_metrics.py",
         "test_phase3b_pool.py", "test_reconcile.py", "test_download.py")
ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.pathsep.join(str(ROOT / p) for p in
     ("src", "tests", "experiments/stage_c", "experiments/next_open"))
TESTS = [*(f"tests/{f}" for f in CLEAN), "experiments/stage_c/tests", "experiments/next_open/tests"]
raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", "-m", "not network", *TESTS], cwd=ROOT, env=ENV))
