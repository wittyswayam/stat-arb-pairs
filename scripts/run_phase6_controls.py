"""Approved Phase 6 controls. Work is checkpointed per draw and never overwrites a run."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from statarb.experiments.phase6_controls import prepare, run

_CTX = None

def init(universe):
    global _CTX
    _CTX = prepare(ROOT, universe)

def execute(control, draw, resume):
    return str(run(_CTX, control, draw, scope="production_train_validation", resume=resume))

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("universe", choices=("primary","expanded"))
    p.add_argument("control", choices=("random","fdr","batch"))
    p.add_argument("--draw", type=int)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--production", action="store_true")
    p.add_argument("--start", type=int)
    p.add_argument("--stop", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.control == "batch":
        if not a.production or a.draw is not None or a.start is None or a.stop is None:
            p.error("batch requires --production --start N --stop N (exclusive)")
        if not 0 <= a.start < a.stop <= 1000 or not 1 <= a.workers <= 8:
            p.error("batch range must lie in [0,1000), with 1 to 8 workers")
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn"),
                                 initializer=init, initargs=(a.universe,)) as pool:
            jobs = {pool.submit(execute, "random", i, a.resume): i for i in range(a.start,a.stop)}
            for f in as_completed(jobs):
                print(a.universe, jobs[f], f.result(), flush=True)
        return
    if a.start is not None or a.stop is not None or a.workers != 1 or (a.resume and not a.production):
        p.error("batch options or resume are invalid for this mode")
    if (a.control == "random") != (a.draw is not None):
        p.error("supply --draw exactly when running a single random control")
    print(run(prepare(ROOT, a.universe), a.control, a.draw, resume=a.resume,
              scope="validation_smoke" if a.smoke else "production_train_validation"))

if __name__ == "__main__":
    main()
