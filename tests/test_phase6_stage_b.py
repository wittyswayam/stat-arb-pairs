from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from statarb.backtest.engine import PairSpec, WindowSpec
from statarb.experiments.phase6_controls import greedy, prepare, random_windows, run

ROOT = Path(__file__).resolve().parents[1]

def pair(y, x):
    return PairSpec(f"{y}|{x}", y, x, 0.1, 0.8, 0)

def test_greedy_ticker_exclusivity_and_cap():
    ab, ac, cd = pair("A", "B"), pair("A", "C"), pair("C", "D")
    chosen = greedy([ab, ac, cd], 3)
    assert chosen == (replace(ab, rank=1), replace(cd, rank=2))
    assert greedy([ab, ac], 0) == ()

def test_multiwindow_draw_matches_approved_seed_and_ascii_order():
    options = [pair("C","D"), pair("A","B"), pair("E","F"), pair("G","H")]
    windows = [WindowSpec("first", "train", 0, 5, (options[0],)),
               WindowSpec("empty", "train", 6, 9),
               WindowSpec("last", "validation", 10, 15, (options[1],))]
    candidates = {w.window_id: options for w in windows}
    actual = random_windows(windows, candidates, "expanded", 19)
    rng = np.random.default_rng(np.random.SeedSequence([42, 1, 19]))
    ordered = sorted(options, key=lambda p:p.pair_id)
    assert actual[0].pairs[0].pair_id == ordered[rng.permutation(len(ordered))[0]].pair_id
    assert actual[1].pairs == ()
    assert actual[2].pairs[0].pair_id == ordered[rng.permutation(len(ordered))[0]].pair_id
    assert actual == random_windows(windows, {k:list(reversed(v)) for k,v in candidates.items()}, "expanded", 19)
    with pytest.raises(ValueError):
        random_windows(windows, candidates, "expanded", 1000)

@pytest.mark.parametrize("universe", ("primary","expanded"))
def test_real_formation_and_holdout_boundaries(universe):
    ctx = prepare(ROOT, universe)
    assert set(w.period for w in ctx.inp.windows) == {"train","validation"}
    assert all(w.end_idx <= ctx.inp.end_idx for w in ctx.inp.windows)
    for w in ctx.inp.windows:
        if w.pairs:
            assert {p.pair_id for p in w.pairs} <= {p.pair_id for p in ctx.random_candidates[w.window_id]}
            pset = greedy(ctx.fdr_candidates[w.window_id],20)
            assert all(p.beta > 0 for p in pset) and len(pset) <= 20
    with pytest.raises(ValueError, match="invalid output scope"):
        run(ctx, "random", 0, scope="test_period")
