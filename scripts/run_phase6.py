import argparse
from pathlib import Path
from statarb.experiments.phase6 import run_stage_a

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Run one frozen Phase 6 Stage A arm')
    p.add_argument('universe', choices=['primary','expanded'])
    p.add_argument('scenario')
    args = p.parse_args()
    print(run_stage_a(Path(__file__).resolve().parents[1], args.universe, args.scenario))
