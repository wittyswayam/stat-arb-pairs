"""Orchestration test on the project's REAL processed data with STAND-IN statistical functions (plumbing only).

Verifies: reconciliation against the approved baseline (derived from the data), full BH denominators, schemas,
determinism and that frozen/processed inputs are untouched. The p-values here are meaningless by construction.
Skipped when data/processed or results/tables/phase2_universes.csv is not present.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import fake_statsmodels as fake
from statarb.config import load_config
from statarb.selection import outputs as out
from statarb.selection import phase3a as p3
from statarb.selection import reporting as rep

ROOT = Path(__file__).resolve().parents[1]
need = pytest.mark.skipif(not (ROOT / "data/processed/processed_manifest.json").exists()
                          or not (ROOT / "results/tables/phase2_universes.csv").exists(), reason="Phase 2 outputs not present")
CFG = load_config(ROOT / "config" / "config.yaml")


def _proc_hash():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "data/processed").glob("*.csv"))}


@pytest.fixture(scope="module")
def mock_run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    fake.install(mp)
    before = _proc_hash()
    res = p3.run(ROOT, CFG, tmp_path_factory.mktemp("p3a"), None)
    yield res, before
    mp.undo()


@need
def test_reconciliation_matches_approved_baseline(mock_run):
    res, _ = mock_run
    rec = p3.reconcile(res)
    assert rec["match"].all(), rec[~rec["match"]].to_string()
    w = res["windows"]
    assert (len(w), int(w["available"].sum()), int((~w["available"]).sum())) == (32, 30, 2)
    el = res["elig"]["expanded"]
    assert (len(el), int((~el["eligible"]).sum())) == (5250, 250)


@need
def test_denominators_and_universe_independence(mock_run):
    res, _ = mock_run
    f = res["fdr"]
    for u, n in (("primary", 111), ("expanded", 175)):
        g = f[f["universe"] == u].groupby("window_id")
        assert (g["bh_denominator"].first() == n).all() and (g.size() == n).all()
    assert f[f["universe"] == "primary"]["pair_id"].nunique() == 111
    assert not any(p.startswith("DUK") or "|DUK" in p for p in f[f["universe"] == "primary"]["pair_id"])
    assert set(f.loc[f["spinoff_excluded"], "p_fdr_input_selection"]) == {1.0}


@need
def test_schemas_deterministic_and_inputs_untouched(mock_run, tmp_path):
    res, before = mock_run
    t1 = out.tables(res, 504)
    for name, cols in out.SCHEMAS.items():
        assert list(t1[name].columns) == cols
    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir(), d2.mkdir()
    for d in (d1, d2):
        for n, df in out.tables(res, 504).items():
            out.write_csv(df, d / n)
    assert out.file_hashes(d1) == out.file_hashes(d2)
    assert _proc_hash() == before
    frozen = json.loads((ROOT / "config/frozen_methodology.json").read_text())
    assert hashlib.sha256((ROOT / frozen["file"]).read_bytes()).hexdigest() == frozen["sha256"]


@need
def test_report_and_comparison_build(mock_run):
    res, _ = mock_run
    comp = rep.universe_comparison(res["fdr"], res["spread"])
    assert len(comp) == 30 and (comp["max_abs_beta_diff_common_pairs"].fillna(0) == 0).all()   # same data, same OLS
    st = rep.pair_stability(res["fdr"], res["spread"])
    assert set(st["universe"]) == {"primary", "expanded"}
    cnt = out.status_counts(res)
    assert {"success", "unavailable", "failed"} >= set(cnt["class"])
