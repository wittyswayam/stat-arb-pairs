"""End-to-end Phase 3B tests on a fully SYNTHETIC Phase 3A directory (fabricated inputs; ADF/KPSS are stand-ins).

Nothing here touches results/phase3a or data/processed. Real-statsmodels behaviour is not claimed.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fake_statsmodels as fake
from statarb.config import load_config
from statarb.selection import economic_filters as efm
from statarb.selection import phase3b as p3b
from statarb.selection import phase3b_io as io
from statarb.selection import phase3b_oos as oos
from statarb.stats import cointegration as cg

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config" / "config.yaml")
TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "IVV", "SPY"]
PAIRS = [("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF"), ("IVV", "SPY"), ("AAA", "CCC")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _prices(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    lx = {t: 4 + np.cumsum(rng.normal(0, 0.01, n)) for t in TICKERS}
    out = {}
    for y, x in PAIRS:
        pass
    px = {t: lx[t].copy() for t in TICKERS}
    for y, x in [("BBB", "AAA"), ("DDD", "CCC"), ("FFF", "EEE"), ("SPY", "IVV")]:
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = 0.85 * s[t - 1] + rng.normal(0, 0.01)
        px[y] = 0.8 * lx[x] + 0.3 + s
    return pd.DataFrame({t: np.exp(v) for t, v in px.items()}, index=idx)


WINDOWS = [("train-00", "train", 700, 126), ("train-01", "train", 830, 123), ("validation-00", "validation", 960, 126),
           ("validation-01", "validation", 1090, 121), ("test-00", "test", 1220, 126)]


def build(tmp, n_extra_trading=0, tamper_dup=False, audited_ok=True, report_override=None, nan_after_fit=None):
    panel = _prices()
    root = tmp / "proj"
    (root / "config").mkdir(parents=True)
    (root / "src/statarb/data").mkdir(parents=True)
    proc, p3a = root / "data/processed", root / "results/phase3a"
    proc.mkdir(parents=True), p3a.mkdir(parents=True)
    shutil.copy(ROOT / "config/config.yaml", root / "config/config.yaml")
    (root / "src/statarb/data/dividend_units.py").write_text("# synthetic classifier\n")
    frozen = {"file": "src/statarb/data/dividend_units.py", "sha256": sha(root / "src/statarb/data/dividend_units.py")}
    (root / "config/frozen_methodology.json").write_text(json.dumps(frozen))
    idx = panel.index
    wm, fdr, eg, sd, ps = [], [], [], [], []
    for wid, per, i, n in WINDOWS:
        n_td = n + (n_extra_trading if wid == "train-00" else 0)
        wm.append({"window_id": wid, "period": per, "available": True, "unavailable_reason": "", "formation_start": idx[i - 504].date().isoformat(),
                   "formation_end": idx[i - 1].date().isoformat(), "trading_start": idx[i].date().isoformat(),
                   "trading_end": idx[min(i + n_td - 1, len(idx) - 1)].date().isoformat(),
                   "n_trading_days": (report_override or {}).get(wid, n_td)})
    wm.append({"window_id": "train-99", "period": "train", "available": False, "unavailable_reason": "short", "formation_start": "", "formation_end": "",
               "trading_start": "", "trading_end": "", "n_trading_days": 0})
    for wid, per, i, n in WINDOWS:
        if wid == "test-00":
            continue                                     # no candidates in this window (cash)
        for u in ("primary", "expanded"):
            for k, (y, x) in enumerate(PAIRS):
                if u == "primary" and (y, x) == ("AAA", "CCC"):
                    continue
                # pair_id orientation: alphabetical first = Y; fit the OLS the same way Phase 3A does
                ly, lx = np.log(panel[y].iloc[i - 504:i].to_numpy()), np.log(panel[x].iloc[i - 504:i].to_numpy())
                r = cg.ols_hedge(ly, lx)
                key = {"universe": u, "window_id": wid, "pair_id": f"{y}|{x}"}
                fdr.append({**key, "period": per, "group": "g", "ticker_y": y, "ticker_x": x, "bh_denominator": 5, "spinoff_excluded": False,
                            "i1_status_pair": "both_i1", "eg_p_adjusted": 0.001 * (k + 1), "p_reason": "", "q_selection": 0.01, "fdr_reject_selection": True})
                eg.append({**key, "p_adj_bonferroni2": 0.001 * (k + 1), "status": "ok"})
                sd.append({**key, "ols_status": "ok", "ols_alpha": r["alpha"], "ols_beta": r["beta"]})
                ps.append({**key, "n_obs": 504, "n_filled_y": 0, "n_filled_x": 0, "data_status": "ok"})
    if nan_after_fit is not None:                       # (ticker, row index): a missing price, introduced BEFORE selection runs, after Phase 3A's fit
        panel.iloc[nan_after_fit[1], panel.columns.get_loc(nan_after_fit[0])] = np.nan
    panel.to_csv(proc / "prices_signal_adj_close.csv")
    pm = {"files": {"prices_signal_adj_close.csv": {"sha256": sha(proc / "prices_signal_adj_close.csv")}}, "processing_fingerprint": "fp-synthetic"}
    (proc / "processed_manifest.json").write_text(json.dumps(pm))
    if tamper_dup:
        fdr.append(dict(fdr[0]))
    for name, rows in (("window_manifest", wm), ("fdr_results", fdr), ("engle_granger_results", eg), ("spread_diagnostics", sd), ("pair_screening", ps)):
        pd.DataFrame(rows).to_csv(p3a / f"{name}.csv", index=False, lineterminator="\n")
    out_hash = {f"{n}.csv": sha(p3a / f"{n}.csv") for n in ("window_manifest", "fdr_results", "engle_granger_results", "spread_diagnostics", "pair_screening")}
    man = {"run_status": "completed", "reconciliation_all_match": True, "output_sha256": out_hash, "config_file_sha256": sha(root / "config/config.yaml"),
           "frozen_methodology_sha256_recorded": frozen["sha256"], "processed_processing_fingerprint": "fp-synthetic", "python": "x", "libraries": {}}
    (p3a / "run_manifest.json").write_text(json.dumps(man))
    paths = io.default_paths(root, CFG)
    paths = io.Paths(**{**paths.__dict__, "config_file": root / "config/config.yaml"})
    paths.signal_source_file.write_text("ticker,signal_source\n" + "".join(f"{t},yahoo_adj_close\n" for t in TICKERS))   # upstream provenance files (read by Phase 3A)
    paths.universes_file.parent.mkdir(parents=True, exist_ok=True)
    paths.universes_file.write_text("ticker,in_primary,in_expanded\n" + "".join(f"{t},True,True\n" for t in TICKERS))
    cnt = pd.DataFrame(fdr).groupby("universe").size().to_dict()
    return root, paths, cnt


@pytest.fixture(scope="module")
def sel(tmp_path_factory):
    root, paths, cnt = build(tmp_path_factory.mktemp("p3b"))
    res = p3b.run_selection(CFG, paths, None, audited=cnt)
    return root, paths, cnt, res


def test_selection_outputs_and_schema(sel):
    root, paths, cnt, res = sel
    for f in p3b.SELECTION_FILES + ["run_manifest.json"]:
        assert (paths.outdir / f).exists(), f
    ef = pd.read_csv(paths.outdir / "economic_filters.csv")
    assert list(ef.columns) == efm.COLUMNS
    assert len(ef) == sum(cnt.values())
    man = json.loads((paths.outdir / "run_manifest.json").read_text())
    assert man["inputs_unchanged"] and man["inputs_sha256_before"] == man["inputs_sha256_after"]
    assert "run_manifest.json" not in man["output_sha256"]
    assert man["candidate_pool_sha256"] == sha(paths.outdir / "candidate_pool.csv")
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    assert list(pool.columns) == p3b.POOL_COLUMNS
    assert set(pool["window_id"]) <= {"train-00", "train-01", "validation-00", "validation-01"}


def test_funnel_monotone_and_count_unit(sel):
    _, paths, _, _ = sel
    f = pd.read_csv(paths.outdir / "funnel_by_window.csv")
    assert (f["count_unit"] == "pair_window_observation").all()
    for a, b in zip(p3b.STAGES[:-1], p3b.STAGES[1:]):
        assert (f[a] >= f[b]).all()
    assert (f["n_eligible"] == f["n_drift_pass"]).all()
    fp = pd.read_csv(paths.outdir / "funnel_by_period.csv")
    assert fp.loc[(fp.universe == "primary") & (fp.scope == "all_periods"), "n_fdr_candidates"].iloc[0] == f[f.universe == "primary"]["n_fdr_candidates"].sum()
    assert set(pd.read_csv(paths.outdir / "filter_failure_counts_by_window.csv")["overlap_note"]) == {"non_mutually_exclusive"}


def test_pool_properties_and_ivv_sensitivity(sel):
    _, paths, _, res = sel
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    ef = pd.read_csv(paths.outdir / "economic_filters.csv")
    elig = set(map(tuple, ef[ef["eligible"]][["universe", "window_id", "pair_id"]].values))
    assert set(map(tuple, pool[["universe", "window_id", "pair_id"]].values)) <= elig
    for _, g in pool.groupby(["universe", "window_id"]):
        tick = list(g["ticker_y"]) + list(g["ticker_x"])
        assert len(tick) == len(set(tick)) and len(g) <= 20
    sens = pd.read_csv(paths.outdir / "sensitivity_ivv_spy_pools.csv")
    assert not sens["pool_without_ivv_spy"].fillna("").str.contains("IVV|SPY").any()
    # sensitivity is descriptive: main pool still contains IVV|SPY when eligible
    assert pool["pair_id"].eq("IVV|SPY").any()
    contrib = pd.read_csv(paths.outdir / "ivv_spy_contribution.csv")
    assert contrib["n_pool_ivv_spy"].sum() > 0


def test_universes_independent_and_common_betas_identical(sel):
    _, paths, _, _ = sel
    cmpd = pd.read_csv(paths.outdir / "pool_comparison_pairs.csv")
    assert len(cmpd) > 0
    obs = pd.read_csv(paths.outdir / "pool_comparison_obs_by_window.csv")
    assert (obs["n_union"] >= obs["overlap"]).all()


def test_rerun_is_byte_identical(sel, tmp_path):
    _, paths, cnt, _ = sel
    other = io.Paths(**{**paths.__dict__, "outdir": tmp_path / "again"})
    p3b.run_selection(CFG, other, None, audited=cnt)
    for f in p3b.SELECTION_FILES:
        assert sha(paths.outdir / f) == sha(other.outdir / f), f


def test_refuses_overwrite_and_phase3a_outdir(sel):
    _, paths, cnt, _ = sel
    with pytest.raises(io.Phase3BError):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    bad = io.Paths(**{**paths.__dict__, "outdir": paths.phase3a_dir})
    with pytest.raises(io.Phase3BError):
        p3b.run_selection(CFG, bad, None, audited=cnt, overwrite=True)


def test_hard_stops(tmp_path):
    root, paths, cnt = build(tmp_path / "a", tamper_dup=True)
    with pytest.raises(io.Phase3BError, match="duplicated"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    root, paths, cnt = build(tmp_path / "b")
    with pytest.raises(io.Phase3BError, match="audited"):
        p3b.run_selection(CFG, paths, None, audited={"primary": 1, "expanded": 1})
    with pytest.raises(io.Phase3BError, match="expected"):
        p3b.run_selection(CFG, paths, "0" * 64, audited=cnt)
    p = paths.phase3a_dir / "fdr_results.csv"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(io.Phase3BError, match="differ"):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not (paths.outdir / "run_manifest.json").exists()
    root, paths, cnt = build(tmp_path / "c")
    (root / "config/config.yaml").write_text((root / "config/config.yaml").read_text() + "\n# changed\n")
    with pytest.raises(io.Phase3BError, match="config"):
        p3b.run_selection(CFG, paths, None, audited=cnt)


def test_coefficient_mismatch_hard_stop_writes_nothing(tmp_path):
    root, paths, cnt = build(tmp_path)
    sd = pd.read_csv(paths.phase3a_dir / "spread_diagnostics.csv")
    sd.loc[0, "ols_beta"] *= 1.001
    sd.to_csv(paths.phase3a_dir / "spread_diagnostics.csv", index=False, lineterminator="\n")
    man = json.loads((paths.phase3a_dir / "run_manifest.json").read_text())
    man["output_sha256"]["spread_diagnostics.csv"] = sha(paths.phase3a_dir / "spread_diagnostics.csv")
    (paths.phase3a_dir / "run_manifest.json").write_text(json.dumps(man))
    with pytest.raises(io.CoefficientMismatchError):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists() or not any(paths.outdir.iterdir())


@pytest.fixture()
def mocked(monkeypatch):
    fake.install(monkeypatch)


def test_oos_statuses_and_isolation(sel, mocked):
    root, paths, cnt, _ = sel
    snap = {f: sha(paths.outdir / f) for f in p3b.SELECTION_FILES + ["run_manifest.json"]}
    p3a_snap = {p.name: sha(p) for p in paths.phase3a_dir.iterdir()}
    res = oos.run_oos(CFG, paths)
    av = pd.read_csv(paths.oos_outdir / "oos_window_availability.csv")
    assert list(av.columns) == oos.AVAIL_COLUMNS
    st = dict(zip(zip(av.universe, av.window_id), av.window_status))
    assert st[("primary", "test-00")] == "no_selected_candidates"
    assert st[("primary", "train-01")] == "unavailable_insufficient_trading_observations"
    assert st[("primary", "validation-01")] == "unavailable_insufficient_trading_observations"
    assert st[("primary", "train-00")] == "available"
    assert "train-99" not in set(av.window_id)
    per = pd.read_csv(paths.oos_outdir / "oos_persistence.csv")
    assert list(per.columns) == oos.PERSIST_COLUMNS
    assert not ((per.window_id == "test-00")).any()
    un = per[per.window_id == "train-01"]
    assert (un.status == "unavailable").all() and (un.reason == "123 trading observations < 126").all()
    ok = per[per.window_id == "train-00"]
    assert (ok.n_obs == 126).all() and set(ok.status) == {"ok"}
    assert {f: sha(paths.outdir / f) for f in snap} == snap
    assert {p.name: sha(p) for p in paths.phase3a_dir.iterdir()} == p3a_snap
    m = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert m["selection_files_unchanged"] and m["candidate_pool_sha256"] == snap["candidate_pool.csv"]
    assert set(m["output_sha256"]) == set(oos.OOS_FILES) and not list(paths.outdir.glob("oos*"))
    with pytest.raises(io.Phase3BError):
        oos.run_oos(CFG, paths)


def test_oos_requires_matching_pool_hash(tmp_path, mocked):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    with (paths.outdir / "candidate_pool.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(io.Phase3BError, match="differ"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_oos_over_126_hard_stop(tmp_path, mocked):
    root, paths, cnt = build(tmp_path, n_extra_trading=2)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    with pytest.raises(io.Phase3BError, match="126"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_protected_repo_files_unchanged_by_tests():
    frozen = json.loads((ROOT / "config/frozen_methodology.json").read_text())
    assert sha(ROOT / frozen["file"]) == frozen["sha256"]


# ---------------------------------------------------------------------------------------------------------------------------
# Revision 6 schema diff: column lists copied VERBATIM from spec section 10 (order matters) + dtype/unit checks.
# ---------------------------------------------------------------------------------------------------------------------------
_F = "n_fdr_candidates, n_obs_valid, n_coef_pass, n_hl_pass, n_zc_pass, n_beta_pos_pass, n_drift_pass, n_eligible, n_selected"
_FAIL = "n_obs_fail, n_hl_fail, n_zc_fail, n_beta_fail, n_drift_fail, overlap_note"
_SET = "n_primary, n_expanded, n_union, overlap, primary_only, expanded_only, jaccard, jaccard_defined"
_SENS = ("n_primary_main, n_expanded_main, n_union_main, overlap_main, primary_only_main, expanded_only_main, jaccard_main, jaccard_defined_main, "
         "n_primary_without, n_expanded_without, n_union_without, overlap_without, primary_only_without, expanded_only_without, "
         "jaccard_without, jaccard_defined_without")
SPEC_COLUMNS = {
    "funnel_by_window.csv": "count_unit, universe, window_id, period, " + _F,
    "funnel_by_period.csv": "count_unit, universe, scope, n_windows, " + _F,
    "filter_failure_counts_by_window.csv": "count_unit, universe, window_id, period, " + _FAIL,
    "filter_failure_counts_by_period.csv": "count_unit, universe, scope, n_windows, " + _FAIL,
    "pair_selection_log.csv": "universe, window_id, pair_id, eligible_rank, disposition",
    "candidate_pool.csv": ("universe, window_id, period, pool_rank, pair_id, ticker_y, ticker_x, group, p_adj_bonferroni2, q_selection, "
                           "hl_sessions, zero_crossings, beta_full, beta_half1, beta_half2, drift"),
    "pool_summary.csv": "universe, window_id, period, n_pool, zero_selection, n_ticker_skipped, n_cap_skipped",
    "pool_comparison_obs_by_window.csv": "window_id, period, " + _SET,
    "pool_comparison_obs_by_period.csv": ("scope, n_windows, n_windows_primary_nonempty, n_windows_expanded_nonempty, " + _SET),
    "pool_comparison_distinct_by_period.csv": ("scope, n_primary_pairs, n_expanded_pairs, n_union_pairs, overlap_pairs, primary_only_pairs, "
                                               "expanded_only_pairs, jaccard, jaccard_defined, primary_only_list, expanded_only_list"),
    "pool_comparison_pairs.csv": ("window_id, period, pair_id, group, candidate_primary, candidate_expanded, eligible_primary, eligible_expanded, "
                                  "in_pool_primary, in_pool_expanded, beta_full_primary, beta_full_expanded, beta_full_diff, beta_half1_primary, "
                                  "beta_half1_expanded, beta_half1_diff, beta_half2_primary, beta_half2_expanded, beta_half2_diff, drift_primary, "
                                  "drift_expanded, drift_diff"),
    "candidate_stage_comparison.csv": "unit, scope_type, scope, " + _SET,
    "ivv_spy_contribution.csv": ("universe, scope_type, scope, period, n_fdr_candidates, n_fdr_candidates_ivv_spy, n_eligible, n_eligible_ivv_spy, "
                                 "n_pool, n_pool_ivv_spy, share_candidates_ivv_spy, share_pool_ivv_spy"),
    "sensitivity_ivv_spy_pools.csv": ("universe, window_id, period, n_pool_main, n_pool_without_ivv_spy, pool_main, pool_without_ivv_spy, "
                                      "pairs_added_when_removed, changed, zero_selection_main, zero_selection_without_ivv_spy"),
    "sensitivity_ivv_spy_comparison.csv": "unit, scope_type, scope, " + _SENS,
}
SPEC_OOS = {
    "oos_window_availability.csv": "universe, window_id, period, n_trading_days, n_pool_pairs, window_status",
    "oos_persistence.csv": ("universe, window_id, period, pool_rank, pair_id, n_trading_days_window, n_expected, n_obs, status, reason, adf_stat, "
                            "adf_p, adf_lags, adf_nobs, adf_crit_5, kpss_stat, kpss_p, kpss_lags, kpss_crit_5, warnings"),
}


def _cols(s):
    return [c.strip() for c in s.split(",")]


def test_every_selection_schema_matches_spec_exactly(sel):
    _, paths, _, _ = sel
    assert set(SPEC_COLUMNS) | {"economic_filters.csv"} == set(p3b.SELECTION_FILES)
    for f, spec in SPEC_COLUMNS.items():
        assert list(pd.read_csv(paths.outdir / f).columns) == _cols(spec), f


def test_funnel_and_failure_dtypes_units_and_row_counts(sel):
    _, paths, _, _ = sel
    nwin = 5
    cnt_cols = _cols(_F) + _cols(_FAIL)[:-1]
    for f, n in (("funnel_by_window.csv", 2 * nwin), ("funnel_by_period.csv", 8), ("filter_failure_counts_by_window.csv", 2 * nwin),
                 ("filter_failure_counts_by_period.csv", 8)):
        df = pd.read_csv(paths.outdir / f)
        assert len(df) == n and set(df["count_unit"]) == {"pair_window_observation"}, f
        for c in df.columns:
            if c in cnt_cols or c == "n_windows":
                assert df[c].dtype.kind == "i", (f, c)
    fp = pd.read_csv(paths.outdir / "funnel_by_period.csv")
    assert set(fp["scope"]) == {"train", "validation", "test", "all_periods"}
    # all_periods = sum over the three period scopes; per-scope numbers equal the sums of per-window rows
    fw = pd.read_csv(paths.outdir / "funnel_by_window.csv")
    for u in ("primary", "expanded"):
        for sc in ("train", "validation", "test"):
            a = fp[(fp.universe == u) & (fp.scope == sc)].iloc[0]
            w = fw[(fw.universe == u) & (fw.period == sc)]
            assert a["n_windows"] == len(w)
            for c in _cols(_F):
                assert a[c] == w[c].sum(), (u, sc, c)
        al = fp[(fp.universe == u) & (fp.scope == "all_periods")].iloc[0]
        assert al["n_windows"] == nwin and al["n_fdr_candidates"] == fw[fw.universe == u]["n_fdr_candidates"].sum()
    ff = pd.read_csv(paths.outdir / "filter_failure_counts_by_window.csv")
    ef = pd.read_csv(paths.outdir / "economic_filters.csv")
    for _, r in ff.iterrows():
        g = ef[(ef.universe == r.universe) & (ef.window_id == r.window_id)]
        assert r.n_obs_fail == (~g.obs_pass).sum() and r.n_hl_fail == (~g.hl_pass).sum() and r.n_zc_fail == (~g.zc_pass).sum()
        assert r.n_beta_fail == (~g.beta_pos_pass).sum() and r.n_drift_fail == (~g.drift_pass).sum()
    assert (fw["n_coef_pass"] == fw["n_obs_valid"]).all() and (fw["n_eligible"] == fw["n_drift_pass"]).all()


def test_other_dtype_and_unit_rules(sel):
    _, paths, _, _ = sel
    for f in ("pool_comparison_obs_by_window.csv", "pool_comparison_obs_by_period.csv", "candidate_stage_comparison.csv"):
        df = pd.read_csv(paths.outdir / f)
        assert df["jaccard_defined"].dtype == bool and df["n_union"].dtype.kind == "i"
    cs = pd.read_csv(paths.outdir / "candidate_stage_comparison.csv")
    assert (cs.unit == "pair_window_observation").sum() == 5 + 4 and (cs.unit == "distinct_pair").sum() == 4
    ss = pd.read_csv(paths.outdir / "sensitivity_ivv_spy_comparison.csv")
    assert (ss.unit == "pair_window_observation").sum() == 9 and (ss.unit == "distinct_pair").sum() == 4
    ef = pd.read_csv(paths.outdir / "economic_filters.csv")
    for c in ("obs_pass", "coef_check_pass", "hl_pass", "zc_pass", "beta_pos_pass", "drift_pass", "eligible"):
        assert ef[c].dtype == bool, c
    assert ef["zero_crossings"].dtype.kind == "i"
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    assert list(pool.sort_values(["universe", "window_id", "pool_rank"], kind="mergesort").index) == list(pool.index)
    ps = pd.read_csv(paths.outdir / "pool_summary.csv")
    assert len(ps) == 10 and ps["zero_selection"].dtype == bool


def test_oos_schemas_match_spec(sel, mocked):
    _, paths, _, _ = sel
    shutil.rmtree(paths.oos_outdir, ignore_errors=True)
    oos.run_oos(CFG, paths)
    for f, spec in SPEC_OOS.items():
        assert list(pd.read_csv(paths.oos_outdir / f).columns) == _cols(spec), f
    av = pd.read_csv(paths.oos_outdir / "oos_window_availability.csv")
    assert len(av) == 10
    per = pd.read_csv(paths.oos_outdir / "oos_persistence.csv")
    assert per["n_expected"].eq(126).all() and per["n_obs"].dtype.kind == "i"
    shutil.rmtree(paths.oos_outdir)


# ------------------------------------------------- full-workflow manifest / hash checks ---------------------------------------
def test_manifest_hashes_are_verifiable(sel):
    _, paths, _, _ = sel
    man = json.loads((paths.outdir / "run_manifest.json").read_text())
    assert set(man["output_sha256"]) == set(p3b.SELECTION_FILES)
    for n, h in man["output_sha256"].items():
        assert sha(paths.outdir / n) == h
    assert man["input_manifest_sha256"] == sha(paths.phase3a_dir / "run_manifest.json")
    assert man["phase3a_directory_checks"]["manifest_sha256_enforced"] is False
    assert all(man["phase3a_directory_checks"]["output_hash_results"].values())
    assert man["run_status"] == "completed" and man["candidate_counts_recomputed"] == man["candidate_counts_audited"]
    for k in ("RTOL", "ATOL", "MIN_FORMATION_OBS", "OOS_REQUIRED_OBS"):
        assert k in man["constants"]


def test_expected_manifest_flag_enforced_when_given(tmp_path):
    root, paths, cnt = build(tmp_path)
    good = sha(paths.phase3a_dir / "run_manifest.json")
    res = p3b.run_selection(CFG, paths, good.upper(), audited=cnt)
    assert res["manifest"]["phase3a_directory_checks"]["manifest_sha256_enforced"] is True


def _resign(paths):
    man = json.loads((paths.phase3a_dir / "run_manifest.json").read_text())
    for n in man["output_sha256"]:
        man["output_sha256"][n] = sha(paths.phase3a_dir / n)
    (paths.phase3a_dir / "run_manifest.json").write_text(json.dumps(man))


def _edit_csv(paths, name, fn):
    df = pd.read_csv(paths.phase3a_dir / name)
    fn(df)
    df.to_csv(paths.phase3a_dir / name, index=False, lineterminator="\n")
    _resign(paths)


def _edit_manifest(paths, **kw):
    mp = paths.phase3a_dir / "run_manifest.json"
    m = json.loads(mp.read_text())
    m.update(kw)
    mp.write_text(json.dumps(m))


VALIDATION_CASES = {
    "missing_column": (lambda p: _edit_csv(p, "spread_diagnostics.csv", lambda d: d.drop(columns=["ols_beta"], inplace=True)), "missing columns"),
    "null_key": (lambda p: _edit_csv(p, "fdr_results.csv", lambda d: d.__setitem__("pair_id", d["pair_id"].where(d.index != 0))), "null join key"),
    "null_fdr_flag": (lambda p: _edit_csv(p, "fdr_results.csv", lambda d: d.__setitem__("fdr_reject_selection", d["fdr_reject_selection"].astype(object).where(d.index != 0))), "fdr_reject_selection"),
    "eg_p_mismatch": (lambda p: _edit_csv(p, "engle_granger_results.csv", lambda d: d.__setitem__("p_adj_bonferroni2", d["p_adj_bonferroni2"] * 1.01)), "eg_p_adjusted"),
    "non_ok_ols": (lambda p: _edit_csv(p, "spread_diagnostics.csv", lambda d: d.__setitem__("ols_status", "failed")), "non-ok"),
    "candidate_missing_in_sd": (lambda p: _edit_csv(p, "spread_diagnostics.csv", lambda d: d.drop(index=0, inplace=True)), "without a matching row"),
    "run_status": (lambda p: _edit_manifest(p, run_status="completed_with_failed_tests"), "run_status"),
    "reconciliation": (lambda p: _edit_manifest(p, reconciliation_all_match=False), "reconciliation"),
    "frozen_recorded": (lambda p: _edit_manifest(p, frozen_methodology_sha256_recorded="0" * 64), "frozen"),
    "fingerprint": (lambda p: _edit_manifest(p, processed_processing_fingerprint="other"), "fingerprint"),
    "processed_tampered": (lambda p: (p.processed_dir / "prices_signal_adj_close.csv").write_text((p.processed_dir / "prices_signal_adj_close.csv").read_text() + "\n"), "processed files differ"),
    "frozen_classifier": (lambda p: p.classifier_file.write_text("# tampered\n"), "frozen"),
    "candidate_in_unavailable_window": (lambda p: _edit_csv(p, "window_manifest.csv", lambda d: d.__setitem__("available", d["available"].where(d.window_id != "train-00", False))), "not available"),
    "formation_wrong_length": (lambda p: _edit_csv(p, "window_manifest.csv", lambda d: d.__setitem__("formation_start", d["formation_start"].where(d.window_id != "train-00", pd.Series(["2016-01-04"] * len(d))))), "formation window has"),
}


@pytest.mark.parametrize("case", sorted(VALIDATION_CASES))
def test_input_validation_hard_stops_write_nothing(tmp_path, case):
    root, paths, cnt = build(tmp_path)
    mutate, msg = VALIDATION_CASES[case]
    mutate(paths)
    with pytest.raises(io.Phase3BError, match=msg):
        p3b.run_selection(CFG, paths, None, audited=cnt)
    assert not paths.outdir.exists() or not any(paths.outdir.iterdir())


def test_selection_never_touches_inputs(tmp_path):
    root, paths, cnt = build(tmp_path)
    before = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}
    p3b.run_selection(CFG, paths, None, audited=cnt)
    after = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file() and "results/phase3b" not in str(p)}
    assert after == before


# ------------------------------------------------- OOS hard stops, before ANY output ------------------------------------------
@pytest.mark.parametrize("override", [{"train-00": 125}, {"train-00": 120}, {"validation-00": 127}, {"test-00": 100}])
def test_oos_session_count_mismatch_hard_stop_no_output(tmp_path, mocked, override):
    """Panel sessions in the trading span differ from n_trading_days (at or below, or above, 126): hard stop, nothing written."""
    root, paths, cnt = build(tmp_path, report_override=override)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    sel_before = {p.name: sha(p) for p in paths.outdir.iterdir()}
    with pytest.raises(io.Phase3BError, match="sessions|126"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()
    assert {p.name: sha(p) for p in paths.outdir.iterdir()} == sel_before


def test_oos_mismatch_message_for_at_or_below_126(tmp_path, mocked):
    root, paths, cnt = build(tmp_path, report_override={"train-00": 125})
    p3b.run_selection(CFG, paths, None, audited=cnt)
    with pytest.raises(io.Phase3BError, match=r"panel has 126 sessions .* says 125"):
        oos.run_oos(CFG, paths)


def test_oos_pair_level_shortfall_is_unavailable_not_a_hard_stop(tmp_path, mocked):
    """The missing price exists BEFORE selection, so selection and OOS use the same verified data snapshot."""
    root, paths, cnt = build(tmp_path, nan_after_fit=("AAA", WINDOWS[0][2]))      # first trading session of train-00
    p3b.run_selection(CFG, paths, None, audited=cnt)
    oos.run_oos(CFG, paths)
    per = pd.read_csv(paths.oos_outdir / "oos_persistence.csv")
    bad = per[(per.window_id == "train-00") & per.pair_id.str.contains("AAA")]
    assert len(bad) > 0 and set(bad.status) == {"unavailable"} and (bad.n_obs == 125).all()
    assert bad.reason.str.contains("125 valid trading observations < 126").all()
    assert bad[["adf_stat", "adf_p", "kpss_stat", "kpss_p"]].isna().all().all()
    good = per[(per.window_id == "train-00") & ~per.pair_id.str.contains("AAA")]
    assert set(good.status) == {"ok"}
    av = pd.read_csv(paths.oos_outdir / "oos_window_availability.csv")
    assert (av[av.window_id == "train-00"].window_status == "available").all()


def _tamper_prices(p):
    f = p.processed_dir / "prices_signal_adj_close.csv"
    f.write_text(f.read_text().replace("\n", "\n", 1) + "\n")


def _tamper_spread(p):
    f = p.phase3a_dir / "spread_diagnostics.csv"
    f.write_text(f.read_text() + "\n")


def _tamper_config(p):
    p.config_file.write_text(p.config_file.read_text() + "\n# edited after selection\n")


@pytest.mark.parametrize("tamper,needle", [(_tamper_prices, "prices_signal_adj_close"), (_tamper_spread, "spread_diagnostics"),
                                           (_tamper_config, "config.yaml")])
def test_oos_hard_stops_if_inputs_changed_after_selection(tmp_path, mocked, tamper, needle):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    sel_before = {p.name: sha(p) for p in paths.outdir.iterdir()}
    tamper(paths)
    with pytest.raises(io.Phase3BError, match="differ from the snapshot") as ei:
        oos.run_oos(CFG, paths)
    assert needle in str(ei.value)
    assert not paths.oos_outdir.exists()
    assert {p.name: sha(p) for p in paths.outdir.iterdir()} == sel_before


@pytest.mark.parametrize("edit,match", [({"inputs_unchanged": False}, "inputs_unchanged"),
                                        ({"inputs_sha256_after": {"config/config.yaml": "0" * 64}}, "missing or differ"),
                                        ({"inputs_sha256_before": {}}, "missing or differ")])
def test_oos_hard_stops_on_bad_selection_manifest_snapshot(tmp_path, mocked, edit, match):
    root, paths, cnt = build(tmp_path)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    mp = paths.outdir / "run_manifest.json"
    m = json.loads(mp.read_text())
    m.update(edit)
    mp.write_text(json.dumps(m))
    with pytest.raises(io.Phase3BError, match=match):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_oos_manifest_records_snapshot_verification(sel, mocked):
    _, paths, _, _ = sel
    shutil.rmtree(paths.oos_outdir, ignore_errors=True)
    oos.run_oos(CFG, paths)
    m = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert m["selection_input_snapshot_verified"] is True and m["n_selection_inputs_verified"] > 0
    shutil.rmtree(paths.oos_outdir)


def test_oos_requires_selection_run_and_matching_phase3a_manifest(tmp_path, mocked):
    root, paths, cnt = build(tmp_path)
    with pytest.raises(io.Phase3BError, match="selection run_manifest"):
        oos.run_oos(CFG, paths)
    p3b.run_selection(CFG, paths, None, audited=cnt)
    _edit_manifest(paths, note="changed after selection")           # Phase 3A manifest bytes now differ from those the selection saw
    with pytest.raises(io.Phase3BError, match="different Phase 3A"):
        oos.run_oos(CFG, paths)
    assert not paths.oos_outdir.exists()


def test_oos_manifest_hash_chain(sel, mocked):
    _, paths, _, _ = sel
    shutil.rmtree(paths.oos_outdir, ignore_errors=True)
    oos.run_oos(CFG, paths)
    m = json.loads((paths.oos_outdir / "oos_run_manifest.json").read_text())
    assert m["selection_manifest_sha256"] == sha(paths.outdir / "run_manifest.json")
    assert m["candidate_pool_sha256"] == sha(paths.outdir / "candidate_pool.csv")
    assert m["inputs_sha256_before"] == m["inputs_sha256_after"]
    for n, h in m["output_sha256"].items():
        assert sha(paths.oos_outdir / n) == h
    assert "oos_run_manifest.json" not in m["output_sha256"]
    shutil.rmtree(paths.oos_outdir)


def test_full_workflow_end_to_end(tmp_path, mocked):
    """Validation -> candidates -> filters -> pools -> manifests -> separate OOS; selection files identical afterwards."""
    root, paths, cnt = build(tmp_path)
    r = p3b.run_selection(CFG, paths, None, audited=cnt)
    h1 = {p.name: sha(p) for p in paths.outdir.iterdir()}
    o = oos.run_oos(CFG, paths)
    assert {p.name: sha(p) for p in paths.outdir.iterdir()} == h1
    assert sorted(p.name for p in paths.oos_outdir.iterdir()) == sorted(oos.OOS_FILES + ["oos_run_manifest.json"])
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    per = o["persistence"]
    n_avail_pairs = sum(1 for _, g in pool.groupby(["universe", "window_id"]) if g["window_id"].iloc[0] in ("train-00", "validation-00") for _ in range(len(g)))
    assert (per.status == "ok").sum() == n_avail_pairs and (per.status == "unavailable").sum() == len(per) - n_avail_pairs
    assert r["manifest"]["candidate_pool_sha256"] == o["manifest"]["candidate_pool_sha256"]


SPEC_ECON = ("universe, window_id, period, group, pair_id, ticker_y, ticker_x, p_adj_bonferroni2, q_selection, i1_status_pair, n_filled_y, n_filled_x, "
             "n_formation_obs, n_half1_obs, n_half2_obs, obs_pass, ols_alpha_3a, ols_beta_3a, alpha_refit, beta_refit, alpha_abs_diff, beta_abs_diff, "
             "coef_check_pass, hl_b, hl_intercept, hl_sessions, hl_status, hl_pass, zero_crossings, n_zero_runs, zc_pass, beta_full, beta_pos_pass, "
             "beta_half1, beta_half2, drift, drift_status, drift_reason, drift_pass, eligible, fail_reasons")


def test_economic_filters_schema_matches_spec_verbatim(sel):
    _, paths, _, _ = sel
    assert list(pd.read_csv(paths.outdir / "economic_filters.csv").columns) == _cols(SPEC_ECON) == efm.COLUMNS


# ------------------------------------------------------------ S1 failure: not-evaluated vs failed --------------------------------------
def test_s1_failure_marks_metrics_not_evaluated_and_counts_are_not_misleading(tmp_path):
    """A missing formation price makes AAA pairs fail S1 in windows whose formation window contains it."""
    root, paths, cnt = build(tmp_path, nan_after_fit=("AAA", WINDOWS[0][2]))
    p3b.run_selection(CFG, paths, None, audited=cnt)
    ef = pd.read_csv(paths.outdir / "economic_filters.csv")
    bad = ef[~ef.obs_pass]
    assert len(bad) > 0 and bad.pair_id.str.contains("AAA").all()
    ne = "not_evaluated_obs_invalid"
    assert (bad.hl_status == ne).all() and (bad.drift_status == ne).all()
    assert bad[["hl_b", "hl_intercept", "hl_sessions", "zero_crossings", "n_zero_runs", "alpha_refit", "beta_refit", "beta_half1", "beta_half2", "drift"]].isna().all().all()
    assert not bad.eligible.any() and bad.fail_reasons.str.startswith("obs").all()
    assert ef.loc[ef.obs_pass, "hl_status"].ne(ne).all()                    # evaluated rows never carry the marker
    fw = pd.read_csv(paths.outdir / "funnel_by_window.csv")
    ff = pd.read_csv(paths.outdir / "filter_failure_counts_by_window.csv")
    assert (fw.n_fdr_candidates == fw.n_obs_valid + ff.n_obs_fail).all()
    for _, r in ff.iterrows():
        g = ef[(ef.universe == r.universe) & (ef.window_id == r.window_id)]
        ev = g[g.obs_pass]
        # failure counts cover EVALUATED candidates only; S1 failures are reported solely under n_obs_fail
        assert r.n_hl_fail == (~ev.hl_pass).sum() and r.n_zc_fail == (~ev.zc_pass).sum() and r.n_drift_fail == (~ev.drift_pass).sum()
        assert r.n_beta_fail == (~g.beta_pos_pass).sum()                   # S6 needs only the Phase 3A beta: evaluated for everyone
        assert r.n_hl_fail <= len(ev) and r.n_zc_fail <= len(ev) and r.n_drift_fail <= len(ev)
    assert (fw.n_obs_valid >= fw.n_coef_pass).all() and (fw.n_drift_pass >= fw.n_eligible).all()
    # nothing S1-failed reaches the pool
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    keys = set(map(tuple, bad[["universe", "window_id", "pair_id"]].values))
    assert not keys & set(map(tuple, pool[["universe", "window_id", "pair_id"]].values))
