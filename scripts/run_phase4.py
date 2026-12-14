"""Run the Phase 4 baseline once per universe (primary, expanded). No tuning, no sweeps, no controls."""
import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statarb.backtest.phase4_run import recover_registry, run_universe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out-root", default=None, help="override output root (synthetic dry runs only)")
    ap.add_argument("--rerun-authorization", default=None,
                    help="JSON authorization file for a deliberate new execution of an already registered universe (D21)")
    ap.add_argument("--run-id", default=None, help="explicit run id (required to equal new_run_id of a rerun authorization)")
    ap.add_argument("--recover", action="store_true",
                    help="resolve interrupted executions in the registry (append-only; runs nothing) and exit")
    ap.add_argument("--force-recover", action="store_true", help="with --recover: also resolve reservations whose owner cannot be confirmed dead")
    ap.add_argument("--universes", nargs="+", default=["primary", "expanded"])
    a = ap.parse_args()
    if a.recover:
        base = Path(a.out_root) if a.out_root else Path(a.root) / "results"
        for act in recover_registry(base, Path(a.root), force=a.force_recover):
            print(act)
        return
    rid = a.run_id or datetime.now(timezone.utc).strftime("p4-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
    for u in a.universes:
        r = run_universe(Path(a.root), u, rid, a.out_root, rerun_authorization=a.rerun_authorization)
        print(u, r["status"], r["out"])


if __name__ == "__main__":
    main()
