"""Phase 3A orchestration: walk-forward statistical screening of both universes (no selection, no trading).

Per available formation window and universe:
  Stage 0 integration pretests (cached per ticker+window), descriptive correlation (not a gate), Engle-Granger both
  orderings (Bonferroni-2), Johansen (confirmatory), static OLS spread + descriptive diagnostics, then BH per universe/window.
Pair-level results are computed once per (window, pair) and shared by both universes when the pair is in both; the
multiple-testing accounting is nevertheless strictly per universe and per window.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statarb.config import get_period  # noqa: F401  (re-exported for callers)
from statarb.data import corporate_actions as ca
from statarb.logging_utils import get_logger
from statarb.selection import provenance as prov
from statarb.selection import windows as wf
from statarb.selection.fdr_accounting import build_fdr_table
from statarb.selection.pairs import candidate_pairs
from statarb.stats import _common as c
from statarb.stats import cointegration as coint_mod
from statarb.stats import integration as integ
from statarb.stats import johansen as joh_mod

log = get_logger(__name__)
UNIVERSES = ("primary", "expanded")

# Approved baseline (Phase 2 report / user brief). Compared with, never forced onto, the observed values.
APPROVED_BASELINE = {
    "primary": {"tickers": 59, "pairs": 111}, "expanded": {"tickers": 73, "pairs": 175},
    "windows_total": 32, "windows_available": 30, "windows_unavailable": 2,
    "expanded_slots": 5250, "expanded_excluded": 250, "expanded_eligible": 5000, "expanded_distinct_pairs_excluded": 50,
    "expanded_pairs_never_eligible": 0}


class Phase3AError(RuntimeError):
    """A stop condition: the run halts instead of working around the problem."""


# ---------------------------------------------------------------- inputs
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_processed(proc_dir: Path) -> dict[str, Any]:
    man = json.loads((proc_dir / "processed_manifest.json").read_text())
    bad = []
    for name, meta in man["files"].items():
        want = meta["sha256"] if isinstance(meta, dict) else meta
        if sha256_file(proc_dir / name) != want:
            bad.append(name)
    if bad:
        raise Phase3AError(f"processed files differ from processed_manifest.json: {bad}")
    return man


def load_inputs(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    proc = root / cfg["paths"]["processed_dir"]
    man = verify_processed(proc)
    rd = lambda n, **k: pd.read_csv(proc / n, index_col=0, parse_dates=True, **k)  # noqa: E731
    signal, splits = rd("prices_signal_adj_close.csv"), rd("splits.csv")
    filled = rd("filled_mask.csv").fillna(False).astype(bool)
    source = pd.read_csv(proc / "signal_series_source.csv")
    for name, df in (("signal", signal), ("splits", splits), ("filled", filled)):
        if not df.index.is_monotonic_increasing or df.index.has_duplicates:
            raise Phase3AError(f"{name} panel index is not strictly increasing")
    if set(source["ticker"]) != set(man["included"]) or not set(man["included"]) <= set(signal.columns):
        raise Phase3AError("signal_series_source / manifest / signal panel disagree on the included tickers")
    return {"manifest": man, "signal": signal, "splits": splits, "filled": filled, "source": source}


def spinoff_events(splits: pd.DataFrame, tickers: list[str], tol: float) -> pd.DataFrame:
    rows = []
    for t in tickers:
        s = splits[t].fillna(0.0)
        if (s != 0).any():
            ev = ca.classify_events(s, tol)
            rows += [{"ticker": t, "date": pd.Timestamp(r["date"]), "kind": r["kind"]} for _, r in ev.iterrows()]
    return pd.DataFrame(rows, columns=["ticker", "date", "kind"])


def load_universes(root: Path, cfg: dict[str, Any], panel_cols: list[str]) -> dict[str, list[str]]:
    mem = pd.read_csv(root / cfg["paths"]["tables_dir"] / "phase2_universes.csv")
    out = {u: sorted(mem.loc[mem[f"in_{u}"].astype(bool), "ticker"]) for u in UNIVERSES}
    for u, ts in out.items():
        missing = sorted(set(ts) - set(panel_cols))
        if missing:
            raise Phase3AError(f"{u} universe tickers missing from the signal panel: {missing}")
    if "VOO" in out["expanded"] or "VOO" in out["primary"]:
        raise Phase3AError("VOO must remain excluded")
    if not set(out["primary"]) <= set(out["expanded"]):
        raise Phase3AError("primary universe is not a subset of expanded")
    return out


# ---------------------------------------------------------------- per-window computations
def _window_slice(df: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    return df.loc[w["formation_start"]:w["formation_end"]]


def _ticker_data(prices: pd.Series, filled: pd.Series) -> dict[str, Any]:
    v = prices.to_numpy(dtype=float)
    if not np.isfinite(v).all():
        return {"status": "invalid_data", "reason": f"{int((~np.isfinite(v)).sum())} missing/non-finite price(s)", "logp": None,
                "n_obs": len(v), "n_filled": int(filled.sum())}
    if (v <= 0).any():
        return {"status": "invalid_data", "reason": f"{int((v <= 0).sum())} non-positive price(s)", "logp": None,
                "n_obs": len(v), "n_filled": int(filled.sum())}
    return {"status": c.OK, "reason": "", "logp": np.log(v), "n_obs": len(v), "n_filled": int(filled.sum())}


def evaluate_pair(ly: np.ndarray, lx: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    sel = cfg["selection"]
    ols = coint_mod.ols_hedge(ly, lx)
    eg = coint_mod.engle_granger(ly, lx, sel["engle_granger"]["trend"], sel["engle_granger"]["autolag"])
    joh = joh_mod.run_johansen(ly, lx, ols["beta"], sel["johansen"])
    sd = coint_mod.spread_diagnostics(ols["spread"], sel["spread_diagnostics"])
    ry, rx = np.diff(ly), np.diff(lx)
    corr = float(np.corrcoef(ry, rx)[0, 1]) if (ry.std() > 0 and rx.std() > 0) else np.nan
    return {"corr": corr, "ols": ols, "eg": eg, "joh": joh, "sd": sd}


def _blank_pair(status: str, reason: str) -> dict[str, Any]:
    e = coint_mod.engle_granger(np.array([]), np.array([]))
    e.update(status=status, status_y_on_x=status, status_x_on_y=status, reason=reason)
    return {"corr": np.nan,
            "ols": {"status": status, "reason": reason, "alpha": np.nan, "beta": np.nan, "spread": None, "resid_std": np.nan, "r_squared": np.nan},
            "eg": e, "joh": {"status": status, "reason": reason, "warnings": ""},
            "sd": {"adf": c.blank_test(status, reason), "kpss": c.blank_test(status, reason)}}


# ---------------------------------------------------------------- main
def run(root: Path, cfg: dict[str, Any], outdir: Path, only_windows: list[str] | None = None) -> dict[str, Any]:
    """Execute Phase 3A and return the in-memory result tables (writing is done by selection.outputs)."""
    sel = cfg["selection"]
    prov_files = prov.locate(root, cfg)
    prov_before = prov.observe(prov_files)            # hashed BEFORE the files are read
    missing = [n for n in prov.NAMES if prov_before.get(n) is None]
    if missing:                                       # explicit, before any read: a missing file never passes silently
        raise Phase3AError(f"Phase 3A: upstream provenance check failed: {'; '.join(n + ': file is missing' for n in missing)}")
    inp = load_inputs(root, cfg)
    rec_p2 = inp["manifest"].get("supplementary_files")
    try:
        prov.check(prov_before, rec_p2, record_present="supplementary_files" in inp["manifest"], stage="Phase 3A")
    except prov.ProvenanceError as exc:
        raise Phase3AError(str(exc)) from exc
    inp["supplementary"] = prov.record(prov_before, "observed_at_phase3a_run", rec_p2, "recorded_by_phase2" if rec_p2 else None)
    signal, filled, panel_cols = inp["signal"], inp["filled"], list(inp["signal"].columns)
    uni = load_universes(root, cfg, panel_cols)
    pairs = {u: candidate_pairs(cfg, uni[u], u) for u in UNIVERSES}
    for u in UNIVERSES:
        exp = APPROVED_BASELINE[u]
        if (len(uni[u]), len(pairs[u])) != (exp["tickers"], exp["pairs"]):
            raise Phase3AError(f"{u} universe is {len(uni[u])} tickers / {len(pairs[u])} pairs, approved baseline is "
                               f"{exp['tickers']} / {exp['pairs']}")
    if "DUK" in uni["primary"] or "CL" not in uni["primary"] or "T" not in uni["primary"]:
        raise Phase3AError("primary universe composition contradicts the approved rules (CL in, DUK out, T in)")
    src = inp["source"].set_index("ticker")["signal_source"]
    if src.get("T") == "yahoo_adj_close":
        raise Phase3AError("T must use its rebuilt signal series")

    wins = wf.walk_forward_windows(signal.index, cfg, formation_within_period=False)
    n_av = int(wins["available"].sum())
    if (len(wins), n_av) != (APPROVED_BASELINE["windows_total"], APPROVED_BASELINE["windows_available"]):
        raise Phase3AError(f"windows: {len(wins)} total / {n_av} available, approved 32 / 30")
    events = spinoff_events(inp["splits"], panel_cols, cfg["corporate_actions"]["integer_ratio_tolerance"])
    apply_rule = cfg["corporate_actions"]["exclude_pairs_with_spinoff_in_formation"]
    elig = {u: wf.spinoff_eligibility(wins, pairs[u].rename(columns={"ticker_y": "ticker_a", "ticker_x": "ticker_b"}),
                                      events, apply_rule) for u in UNIVERSES}
    elig_idx = {u: elig[u].set_index(["window_id", "ticker_a", "ticker_b"]) for u in UNIVERSES}

    pre_rows, scr_rows, eg_rows, joh_rows, sd_rows, fdr_in = [], [], [], [], [], []
    avail = wins[wins["available"]]
    if only_windows:
        avail = avail[avail["window_id"].isin(only_windows)]
    for _, w in avail.iterrows():
        prices, fl = _window_slice(signal, w), _window_slice(filled, w)
        if len(prices) != sel["formation_window_days"]:
            raise Phase3AError(f"{w['window_id']}: formation window has {len(prices)} sessions, expected {sel['formation_window_days']}")
        if prices.index.max() >= w["trading_start"]:
            raise Phase3AError(f"{w['window_id']}: formation window reaches the trading window (look-ahead)")
        tdata = {t: _ticker_data(prices[t], fl[t]) for t in uni["expanded"]}
        legs: dict[str, dict[str, Any]] = {}
        for t in uni["expanded"]:
            legs[t] = integ.integration_pretests(tdata[t]["logp"], sel["i1_pretest"]) if tdata[t]["logp"] is not None else {
                "adf_levels": c.blank_test("invalid_data", tdata[t]["reason"]), "adf_diff": c.blank_test("invalid_data", tdata[t]["reason"]),
                "kpss_levels": c.blank_test("invalid_data", tdata[t]["reason"]), "i1_status": "unavailable",
                "adf_levels_ok": None, "adf_diff_ok": None, "kpss_rejects_stationarity": None}
        pair_cache: dict[str, dict[str, Any]] = {}
        for u in UNIVERSES:
            log.info("window %s universe %s", w["window_id"], u)
            for t in uni[u]:
                for test in ("adf_levels", "adf_diff", "kpss_levels"):
                    r = legs[t][test]
                    pre_rows.append({"universe": u, "window_id": w["window_id"], "period": w["period"], "ticker": t,
                                     "formation_start": w["formation_start"], "formation_end": w["formation_end"],
                                     "data_status": tdata[t]["status"], "data_reason": tdata[t]["reason"], "n_obs": tdata[t]["n_obs"],
                                     "n_filled": tdata[t]["n_filled"], "test": test, **r, "leg_i1_status": legs[t]["i1_status"]})
            for _, p in pairs[u].iterrows():
                e = elig_idx[u].loc[(w["window_id"], p["ticker_y"], p["ticker_x"])]
                excluded = not bool(e["eligible"])
                base = {"universe": u, "window_id": w["window_id"], "period": w["period"], "group": p["group"],
                        "pair_id": p["pair_id"], "ticker_y": p["ticker_y"], "ticker_x": p["ticker_x"]}
                ty, tx = tdata[p["ticker_y"]], tdata[p["ticker_x"]]
                if excluded:
                    res, dstat, dreason = None, "not_tested", "spin-off-like event inside the formation window"
                elif ty["logp"] is None or tx["logp"] is None:
                    dstat = "invalid_data"
                    dreason = "; ".join(f"{k}: {v['reason']}" for k, v in (("y", ty), ("x", tx)) if v["logp"] is None)
                    res = _blank_pair(dstat, dreason)
                else:
                    dstat, dreason = c.OK, ""
                    if p["pair_id"] not in pair_cache:
                        try:
                            pair_cache[p["pair_id"]] = evaluate_pair(ty["logp"], tx["logp"], cfg)
                        except Exception as exc:  # noqa: BLE001 - recorded, run continues, nothing silently dropped
                            log.error("pair %s window %s failed: %s", p["pair_id"], w["window_id"], exc)
                            pair_cache[p["pair_id"]] = _blank_pair("error", f"{type(exc).__name__}: {exc}")
                    res = pair_cache[p["pair_id"]]
                ly_, lx_ = legs[p["ticker_y"]], legs[p["ticker_x"]]
                if excluded:
                    i1_pair = "not_run"
                elif ly_["i1_status"] == "pass" and lx_["i1_status"] == "pass":
                    i1_pair = "pass"
                elif "fail" in (ly_["i1_status"], lx_["i1_status"]):
                    i1_pair = "fail"
                else:
                    i1_pair = "unavailable"
                corr = res["corr"] if res else np.nan
                thr = sel["min_abs_correlation"]
                scr_rows.append({**base, "spinoff_excluded": excluded, "blocking_events": e["blocking_events"],
                                 "data_status": dstat, "data_reason": dreason, "n_obs": ty["n_obs"],
                                 "n_filled_y": ty["n_filled"], "n_filled_x": tx["n_filled"], "corr_logret": corr,
                                 "corr_threshold": thr, "corr_screen_pass": (bool(abs(corr) >= thr) if np.isfinite(corr) else None),
                                 "corr_screen_gates_fdr": False, "i1_status_y": ly_["i1_status"], "i1_status_x": lx_["i1_status"],
                                 "i1_status_pair": i1_pair, "eg_status": res["eg"]["status"] if res else "not_tested",
                                 "exclusion_reason": "spinoff_in_formation" if excluded else ("" if dstat == c.OK else dstat)})
                if res:
                    g = res["eg"]
                    eg_rows.append({**base, **{k: g.get(k, np.nan) for k in (
                        "stat_y_on_x", "p_y_on_x", "stat_x_on_y", "p_x_on_y", "p_adj_bonferroni2", "crit_5_y_on_x", "crit_5_x_on_y",
                        "status_y_on_x", "status_x_on_y", "status", "reason", "warnings")}})
                    o, j = res["ols"], res["joh"]
                    joh_rows.append({**base, **j, "ols_beta": o["beta"]})
                    sd_rows.append({**base, "ols_status": o["status"], "ols_alpha": o["alpha"], "ols_beta": o["beta"],
                                    "ols_r_squared": o["r_squared"], "spread_std": o["resid_std"],
                                    **{f"{t}_{k}": v for t in ("adf", "kpss") for k, v in res["sd"][t].items()}})
                fdr_in.append({**base, "spinoff_excluded": excluded, "i1_status_pair": i1_pair,
                               "eg_p_adjusted": res["eg"]["p_adj_bonferroni2"] if res else np.nan})
    fdr = build_fdr_table(pd.DataFrame(fdr_in), sel["fdr_level"])
    after_prov = prov.observe(prov_files)
    changed = sorted(n for n in prov.NAMES if after_prov.get(n) != prov_before.get(n))
    if changed:
        raise Phase3AError(f"upstream file(s) changed or disappeared while Phase 3A ran: {changed}")
    return {"inputs": inp, "universes": uni, "pairs": pairs, "windows": wins, "elig": elig, "events": events,
            "pretests": pd.DataFrame(pre_rows), "screening": pd.DataFrame(scr_rows), "eg": pd.DataFrame(eg_rows),
            "fdr": fdr, "johansen": pd.DataFrame(joh_rows), "spread": pd.DataFrame(sd_rows)}


def reconcile(res: dict[str, Any], full_run: bool = True) -> pd.DataFrame:
    """Observed-vs-approved checks, all derived from the data (spin-off counts are recomputed, not hardcoded)."""
    b, rows = APPROVED_BASELINE, []

    def add(name, exp, obs):
        rows.append({"check": name, "approved_baseline": exp, "observed": obs, "match": bool(exp == obs)})
    w = res["windows"]
    add("windows_total", b["windows_total"], len(w))
    add("windows_available", b["windows_available"], int(w["available"].sum()))
    add("windows_unavailable", b["windows_unavailable"], int((~w["available"]).sum()))
    for u in UNIVERSES:
        add(f"{u}_tickers", b[u]["tickers"], len(res["universes"][u]))
        add(f"{u}_candidate_pairs", b[u]["pairs"], len(res["pairs"][u]))
        el = res["elig"][u]
        slots, exc = len(el), int((~el["eligible"]).sum())
        info = {"slots": slots, "excluded": exc, "eligible": slots - exc,
                "distinct_pairs_excluded": el.loc[~el["eligible"], ["ticker_a", "ticker_b"]].drop_duplicates().shape[0],
                "pairs_never_eligible": int((el.groupby(["ticker_a", "ticker_b"])["eligible"].sum() == 0).sum())}
        add(f"{u}_slots_equal_pairs_x_available_windows", len(res["pairs"][u]) * int(w["available"].sum()), slots)
        if u == "expanded":
            add("expanded_pair_window_slots", b["expanded_slots"], slots)
            add("expanded_pair_window_exclusions", b["expanded_excluded"], exc)
            add("expanded_pair_window_eligible", b["expanded_eligible"], slots - exc)
            add("expanded_distinct_pairs_excluded", b["expanded_distinct_pairs_excluded"], info["distinct_pairs_excluded"])
            add("expanded_pairs_never_eligible", b["expanded_pairs_never_eligible"], info["pairs_never_eligible"])
        else:
            for k, v in info.items():     # no approved baseline for the primary universe's spin-off counts: reported, derived
                rows.append({"check": f"primary_{k}", "approved_baseline": "derived (no prior baseline)", "observed": v, "match": True})
        if full_run:
            fdr = res["fdr"][res["fdr"]["universe"] == u]
            d = fdr.groupby("window_id")["bh_denominator"].agg(["min", "max", "size"])
            add(f"{u}_bh_denominator_equals_gross_pairs_in_every_window", True,
                bool((d["min"] == len(res["pairs"][u])).all() and (d["max"] == len(res["pairs"][u])).all() and (d["size"] == len(res["pairs"][u])).all()))
    return pd.DataFrame(rows)
