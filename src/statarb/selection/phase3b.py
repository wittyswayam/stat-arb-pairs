"""Phase 3B selection command (spec revision 6): economic filters, ordered candidate pool, comparisons, IVV|SPY reports.

Consumes Phase 3A outputs strictly read-only. Everything is computed in memory first; any hard stop (inputs, join keys,
coefficient mismatch, inconsistent universes) aborts before a single output file is written.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from statarb.logging_utils import get_logger
from statarb.selection import economic_filters as ef_mod
from statarb.selection import phase3b_compare as cmp
from statarb.selection import phase3b_constants as K
from statarb.selection import phase3b_io as io
from statarb.selection import pool as pool_mod
from statarb.selection import staged_publish as sp
from statarb.selection.outputs import write_csv

log = get_logger(__name__)
POOL_COLUMNS = ["universe", "window_id", "period", "pool_rank", "pair_id", "ticker_y", "ticker_x", "group", "p_adj_bonferroni2",
                "q_selection", "hl_sessions", "zero_crossings", "beta_full", "beta_half1", "beta_half2", "drift"]
STAGES = ["n_fdr_candidates", "n_obs_valid", "n_coef_pass", "n_hl_pass", "n_zc_pass", "n_beta_pos_pass", "n_drift_pass", "n_eligible", "n_selected"]
SELECTION_FILES = ["economic_filters.csv", "funnel_by_window.csv", "funnel_by_period.csv", "filter_failure_counts_by_window.csv",
                   "filter_failure_counts_by_period.csv", "pair_selection_log.csv", "candidate_pool.csv", "pool_summary.csv",
                   "pool_comparison_obs_by_window.csv", "pool_comparison_obs_by_period.csv", "pool_comparison_distinct_by_period.csv",
                   "pool_comparison_pairs.csv", "candidate_stage_comparison.csv", "ivv_spy_contribution.csv",
                   "sensitivity_ivv_spy_pools.csv", "sensitivity_ivv_spy_comparison.csv"]


def _filters(cfg: dict[str, Any]) -> dict[str, Any]:
    s = cfg["selection"]
    return {"half_life_min_days": s["half_life_min_days"], "half_life_max_days": s["half_life_max_days"],
            "min_zero_crossings": s["min_zero_crossings"], "max_hedge_ratio_drift": s["max_hedge_ratio_drift"],
            "require_positive_hedge_ratio": bool(s["require_positive_hedge_ratio"])}


def _logs(prices: pd.DataFrame, t: str) -> np.ndarray:
    v = prices[t].to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    good = np.isfinite(v) & (v > 0)
    out[good] = np.log(v[good])
    return out


def evaluate_all(cand: pd.DataFrame, av: pd.DataFrame, panel: pd.DataFrame, filt: dict[str, Any]) -> pd.DataFrame:
    wmap = av.set_index("window_id")
    rows = []
    for _, c in cand.iterrows():
        w = wmap.loc[c["window_id"]]
        fs, fe, ts = pd.Timestamp(w["formation_start"]), pd.Timestamp(w["formation_end"]), pd.Timestamp(w["trading_start"])
        prices = panel.loc[fs:fe]
        if len(prices) != K.MIN_FORMATION_OBS:
            raise io.Phase3BError(f"{c['window_id']}: formation window has {len(prices)} sessions, expected {K.MIN_FORMATION_OBS}")
        if prices.index.max() >= ts:
            raise io.Phase3BError(f"{c['window_id']}: formation window reaches the trading window (look-ahead)")
        for t in (c["ticker_y"], c["ticker_x"]):
            if t not in panel.columns:
                raise io.Phase3BError(f"ticker {t} missing from the signal panel")
        label = f"{c['universe']}/{c['window_id']}/{c['pair_id']}"
        r = ef_mod.evaluate_candidate(_logs(prices, c["ticker_y"]), _logs(prices, c["ticker_x"]), float(c["ols_alpha"]), float(c["ols_beta"]), filt, label)
        rows.append({"universe": c["universe"], "window_id": c["window_id"], "period": c["period"], "group": c["group"], "pair_id": c["pair_id"],
                     "ticker_y": c["ticker_y"], "ticker_x": c["ticker_x"], "p_adj_bonferroni2": float(c["p_adj_bonferroni2"]),
                     "q_selection": float(c["q_selection"]), "i1_status_pair": c["i1_status_pair"],
                     "n_filled_y": int(c["n_filled_y"]), "n_filled_x": int(c["n_filled_x"]), **r})
    return pd.DataFrame(rows, columns=ef_mod.COLUMNS)


def build_pools(ef: pd.DataFrame, av: pd.DataFrame, cfg: dict[str, Any], drop_pair: str | None = None):
    """pools[(universe, window)] -> ordered pair_id list; plus pool rows and selection-log rows."""
    mp, mt = cfg["selection"]["max_pairs"], cfg["selection"]["max_pairs_per_ticker"]
    pools, prow, lrow = {}, [], []
    for u in K.UNIVERSES:
        for _, w in av.iterrows():
            e = ef[(ef["universe"] == u) & (ef["window_id"] == w["window_id"]) & ef["eligible"]]
            if drop_pair is not None:
                e = e[e["pair_id"] != drop_pair]
            pool, log_ = pool_mod.build_pool(e, mp, mt)
            pools[(u, w["window_id"])] = list(pool["pair_id"])
            for _, r in pool.iterrows():
                full = ef[(ef["universe"] == u) & (ef["window_id"] == w["window_id"]) & (ef["pair_id"] == r["pair_id"])].iloc[0]
                prow.append({"universe": u, "window_id": w["window_id"], "period": w["period"], "pool_rank": int(r["pool_rank"]),
                             **{c: full[c] for c in POOL_COLUMNS[4:]}})
            for _, r in log_.iterrows():
                lrow.append({"universe": u, "window_id": w["window_id"], **r.to_dict()})
    return (pools, pd.DataFrame(prow, columns=POOL_COLUMNS),
            pd.DataFrame(lrow, columns=["universe", "window_id", "pair_id", "eligible_rank", "disposition"]))


def _obs(pools, u) -> set[tuple[str, str]]:
    return {(w, p) for (uu, w), ps in pools.items() if uu == u for p in ps}


def _stage_counts(ef: pd.DataFrame, pools, av: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u in K.UNIVERSES:
        for _, w in av.iterrows():
            g = ef[(ef["universe"] == u) & (ef["window_id"] == w["window_id"])]
            s1 = g["obs_pass"]; s2 = s1 & g["coef_check_pass"]; s3 = s2 & g["hl_pass"]; s4 = s3 & g["zc_pass"]
            s5 = s4 & g["beta_pos_pass"]; s6 = s5 & g["drift_pass"]
            rows.append({"count_unit": K.COUNT_UNIT, "universe": u, "window_id": w["window_id"], "period": w["period"],
                         "n_fdr_candidates": len(g), "n_obs_valid": int(s1.sum()), "n_coef_pass": int(s2.sum()), "n_hl_pass": int(s3.sum()),
                         "n_zc_pass": int(s4.sum()), "n_beta_pos_pass": int(s5.sum()), "n_drift_pass": int(s6.sum()),
                         "n_eligible": int(g["eligible"].sum()), "n_selected": len(pools[(u, w["window_id"])]),
                         "n_obs_fail": int((~g["obs_pass"]).sum()),
                         # a filter failure is counted only where the filter was EVALUATED (S1-failed candidates are not evaluated for S4/S5/S7)
                         "n_hl_fail": int(((g["hl_status"] != K.NOT_EVALUATED) & ~g["hl_pass"]).sum()),
                         "n_zc_fail": int((g["zero_crossings"].notna() & ~g["zc_pass"]).sum()),
                         "n_beta_fail": int((~g["beta_pos_pass"]).sum()),
                         "n_drift_fail": int(((g["drift_status"] != K.NOT_EVALUATED) & ~g["drift_pass"]).sum())})
    return pd.DataFrame(rows)


def _by_scope(sw: pd.DataFrame, av: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for u in K.UNIVERSES:
        for s in K.SCOPES:
            sel = sw[(sw["universe"] == u) & ((sw["period"] == s) if s != "all_periods" else True)]
            rows.append({"count_unit": K.COUNT_UNIT, "universe": u, "scope": s, "n_windows": int(len(sel)), **{c: int(sel[c].sum()) for c in cols}})
    return pd.DataFrame(rows)


def _ivv_contribution(ef: pd.DataFrame, pools, av: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scopes = [("window", w["window_id"], w["period"], {w["window_id"]}) for _, w in av.iterrows()]
    for s in K.SCOPES:
        ws = set(av["window_id"]) if s == "all_periods" else set(av.loc[av["period"] == s, "window_id"])
        scopes.append(("period", s, s, ws))
    for u in K.UNIVERSES:
        for st, sc, per, ws in scopes:
            g = ef[(ef["universe"] == u) & ef["window_id"].isin(ws)]
            ivv = g["pair_id"] == K.IVV_SPY_PAIR
            npool = sum(len(pools[(u, w)]) for w in ws)
            npool_i = sum(1 for w in ws if K.IVV_SPY_PAIR in pools[(u, w)])
            rows.append({"universe": u, "scope_type": st, "scope": sc, "period": per, "n_fdr_candidates": len(g),
                         "n_fdr_candidates_ivv_spy": int(ivv.sum()), "n_eligible": int(g["eligible"].sum()),
                         "n_eligible_ivv_spy": int((g["eligible"] & ivv).sum()), "n_pool": npool, "n_pool_ivv_spy": npool_i,
                         "share_candidates_ivv_spy": (ivv.sum() / len(g)) if len(g) else np.nan,
                         "share_pool_ivv_spy": (npool_i / npool) if npool else np.nan})
    return pd.DataFrame(rows)


def _sensitivity_pools(pools_main, pools_wo, ef, av) -> pd.DataFrame:
    rows = []
    for u in K.UNIVERSES:
        for _, w in av.iterrows():
            a, b = pools_main[(u, w["window_id"])], pools_wo[(u, w["window_id"])]
            rows.append({"universe": u, "window_id": w["window_id"], "period": w["period"], "n_pool_main": len(a), "n_pool_without_ivv_spy": len(b),
                         "pool_main": ";".join(a), "pool_without_ivv_spy": ";".join(b),
                         "pairs_added_when_removed": ";".join(sorted(set(b) - set(a))), "changed": a != b,
                         "zero_selection_main": len(a) == 0, "zero_selection_without_ivv_spy": len(b) == 0})
    return pd.DataFrame(rows)


def compute(cfg: dict[str, Any], paths: io.Paths, expect_manifest_sha256: str | None = None,
            audited: dict[str, int] | None = K.AUDITED_FDR_CANDIDATES) -> dict[str, Any]:
    """All Phase 3B selection tables in memory (nothing written)."""
    before = io.hash_inputs(paths)
    supp_hashes = io.hash_supplementary(paths)
    checks = io.verify_phase3a_dir(paths, expect_manifest_sha256)
    p3a_man = json.loads((paths.phase3a_dir / "run_manifest.json").read_text())
    supp = io.verify_supplementary(paths, [io.supplementary_block(p3a_man, "Phase 3A manifest")], "observed_at_phase3b_run")
    cand, av = io.load_candidates(paths, audited)
    panel = io.load_signal_panel(paths)
    ef = evaluate_all(cand, av, panel, _filters(cfg))
    pools, pool_df, log_df = build_pools(ef, av, cfg)
    # spec 10.1: candidate_pool.csv is sorted by universe, window_id, pool_rank (plain ascending sort)
    pool_df = pool_df.sort_values(["universe", "window_id", "pool_rank"], kind="mergesort").reset_index(drop=True)
    pools_wo, _, _ = build_pools(ef, av, cfg, drop_pair=K.IVV_SPY_PAIR)
    sw = _stage_counts(ef, pools, av)
    T: dict[str, pd.DataFrame] = {}
    T["economic_filters.csv"] = ef
    fw = sw[["count_unit", "universe", "window_id", "period"] + STAGES]
    T["funnel_by_window.csv"] = fw
    T["funnel_by_period.csv"] = _by_scope(sw, av, STAGES)
    fcols = ["n_obs_fail", "n_hl_fail", "n_zc_fail", "n_beta_fail", "n_drift_fail"]
    fb = sw[["count_unit", "universe", "window_id", "period"] + fcols].copy()
    fb["overlap_note"] = "non_mutually_exclusive"
    T["filter_failure_counts_by_window.csv"] = fb
    fp = _by_scope(sw, av, fcols)
    fp["overlap_note"] = "non_mutually_exclusive"
    T["filter_failure_counts_by_period.csv"] = fp
    T["pair_selection_log.csv"] = log_df
    T["candidate_pool.csv"] = pool_df
    ps = []
    for u in K.UNIVERSES:
        for _, w in av.iterrows():
            lg = log_df[(log_df["universe"] == u) & (log_df["window_id"] == w["window_id"])]
            n = len(pools[(u, w["window_id"])])
            ps.append({"universe": u, "window_id": w["window_id"], "period": w["period"], "n_pool": n, "zero_selection": n == 0,
                       "n_ticker_skipped": int(lg["disposition"].str.startswith("skipped_ticker").sum()),
                       "n_cap_skipped": int((lg["disposition"] == "skipped_cap").sum())})
    T["pool_summary.csv"] = pd.DataFrame(ps)
    obs_p, obs_e = _obs(pools, "primary"), _obs(pools, "expanded")
    frame = cmp.comparison_frame(obs_p, obs_e, av)
    T["pool_comparison_obs_by_window.csv"] = cmp.by_window_table(frame, av)
    T["pool_comparison_obs_by_period.csv"] = cmp.obs_by_period_table(frame, av, pools)
    T["pool_comparison_distinct_by_period.csv"] = cmp.distinct_by_period_table(frame, obs_p, obs_e, av)
    T["pool_comparison_pairs.csv"] = cmp.pair_comparison_table(ef, pools)
    cset = {u: {(r.window_id, r.pair_id) for r in ef[ef["universe"] == u].itertuples()} for u in K.UNIVERSES}
    T["candidate_stage_comparison.csv"] = cmp.comparison_frame(cset["primary"], cset["expanded"], av)
    T["ivv_spy_contribution.csv"] = _ivv_contribution(ef, pools, av)
    sens = _sensitivity_pools(pools, pools_wo, ef, av)
    T["sensitivity_ivv_spy_pools.csv"] = sens
    frame_wo = cmp.comparison_frame(_obs(pools_wo, "primary"), _obs(pools_wo, "expanded"), av)
    T["sensitivity_ivv_spy_comparison.csv"] = cmp.sensitivity_frame(frame, frame_wo)
    counts = ef.groupby("universe").size().reindex(list(K.UNIVERSES), fill_value=0).astype(int).to_dict()
    return {"tables": T, "pools": pools, "pools_without_ivv_spy": pools_wo, "windows": av, "checks": checks, "inputs_before": before, "supplementary": supp, "supplementary_hashes": supp_hashes,
            "candidate_counts": counts, "audited": audited}


def run_selection(cfg: dict[str, Any], paths: io.Paths, expect_manifest_sha256: str | None = None,
                  audited: dict[str, int] | None = K.AUDITED_FDR_CANDIDATES, overwrite: bool = False) -> dict[str, Any]:
    if paths.outdir.resolve() in (paths.phase3a_dir.resolve(), paths.oos_outdir.resolve(), paths.processed_dir.resolve()):
        raise io.Phase3BError("output directory must be a dedicated Phase 3B directory (not Phase 3A, processed data or the OOS directory)")
    known = SELECTION_FILES + ["run_manifest.json"]
    sp.check_final_dir(paths.outdir, known, overwrite)          # 1. validate before any calculation
    res = compute(cfg, paths, expect_manifest_sha256, audited)  # 2-3. complete snapshot + verification + calculation
    before = res["inputs_before"]
    before_full = {**before, **res["supplementary_hashes"]}

    def write_outputs(stage):                                   # 4. everything goes to the staging directory
        for name, df in res["tables"].items():
            write_csv(df, stage / name)
        after_full = sp.take_snapshot(lambda: io.full_snapshot(paths), 'Phase 3B selection')
        if after_full != before_full:
            raise sp.IntegrityError(f"a protected input changed while the selection ran: {sp.snapshot_diff(before_full, after_full)[:8]}")
        after = io.hash_inputs(paths)
        outhash = {n: io.sha256_file(stage / n) for n in sorted(res["tables"])}
        man = {"phase": "3B", "command": "selection", "spec_revision": 6, "run_status": "completed",
               "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "phase3a_directory_checks": res["checks"], "input_manifest_sha256": res["checks"]["input_manifest_sha256"],
               "inputs_sha256_before": before, "inputs_sha256_after": after, "inputs_unchanged": True,
               "supplementary_inputs": res["supplementary"], "supplementary_inputs_sha256_before": res["supplementary_hashes"],
               "supplementary_inputs_sha256_after": io.hash_supplementary(paths),
               "candidate_counts_recomputed": res["candidate_counts"], "candidate_counts_audited": res["audited"],
               "constants": {k: getattr(K, k) for k in ("RTOL", "ATOL", "MIN_FORMATION_OBS", "MIN_HALF_OBS", "HL_REGRESSION_OBS", "BETA_NEAR_ZERO", "OOS_REQUIRED_OBS")},
               "thresholds_from_config": {k: cfg["selection"][k] for k in ("half_life_min_days", "half_life_max_days", "min_zero_crossings",
                                                                           "max_hedge_ratio_drift", "max_pairs", "max_pairs_per_ticker")},
               "python": sys.version.split()[0], "platform": platform.platform(),
               "libraries": {"numpy": np.__version__, "pandas": pd.__version__},
               "candidate_pool_sha256": outhash["candidate_pool.csv"], "output_sha256": outhash}
        (stage / "run_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True, default=str), encoding="utf-8")
        res["manifest"] = man
        return outhash

    sp.publish_staged(paths.outdir, known_files=known, manifest_name="run_manifest.json", overwrite=overwrite, initial=before_full,
                      snapshot_fn=lambda: io.full_snapshot(paths), write_outputs=write_outputs, label="Phase 3B selection")
    log.info("Phase 3B selection completed: %s", res["candidate_counts"])
    return res
