"""Phase 3B out-of-sample persistence command (spec revision 6, section 7).

Run only after the selection pool is frozen. Reads the selection outputs (hash-verified, never modified), Phase 3A
window_manifest.csv and spread_diagnostics.csv, and the signal panel. Uses FORMATION alpha/beta from Phase 3A (no refit) to build
the spread on the trading window and reports ADF(c, aic) and KPSS(c, auto) as descriptive persistence diagnostics. It never
feeds back into eligibility, ranking or selection. Writes only to results/phase3b_oos/.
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
from statarb.selection import phase3b as p3b
from statarb.selection import phase3b_constants as K
from statarb.selection import phase3b_io as io
from statarb.selection import staged_publish as sp
from statarb.selection.outputs import write_csv
from statarb.stats import integration as integ

log = get_logger(__name__)
AVAIL_COLUMNS = ["universe", "window_id", "period", "n_trading_days", "n_pool_pairs", "window_status"]
PERSIST_COLUMNS = ["universe", "window_id", "period", "pool_rank", "pair_id", "n_trading_days_window", "n_expected", "n_obs", "status",
                   "reason", "adf_stat", "adf_p", "adf_lags", "adf_nobs", "adf_crit_5", "kpss_stat", "kpss_p", "kpss_lags", "kpss_crit_5", "warnings"]
OOS_FILES = ["oos_window_availability.csv", "oos_persistence.csv"]


def verify_selection(paths: io.Paths, p3a_manifest_sha256: str) -> dict[str, Any]:
    mp = paths.outdir / "run_manifest.json"
    if not mp.exists():
        raise io.Phase3BError(f"selection run_manifest.json not found in {paths.outdir}; run the selection command first")
    man = json.loads(mp.read_text())
    if man.get("run_status") != "completed" or man.get("command") != "selection":
        raise io.Phase3BError("selection manifest is not a completed Phase 3B selection run")
    bad = [n for n, w in man["output_sha256"].items() if not (paths.outdir / n).exists() or io.sha256_file(paths.outdir / n) != w]
    if bad:
        raise io.Phase3BError(f"selection outputs differ from output_sha256: {sorted(bad)}")
    pool_hash = io.sha256_file(paths.outdir / "candidate_pool.csv")
    if pool_hash != man["candidate_pool_sha256"]:
        raise io.Phase3BError("candidate_pool.csv hash differs from the selection manifest candidate_pool_sha256")
    if man["input_manifest_sha256"] != p3a_manifest_sha256:
        raise io.Phase3BError("selection manifest was produced from a different Phase 3A run_manifest.json than the one present now")
    return {"candidate_pool_sha256": pool_hash, "selection_manifest_sha256": io.sha256_file(mp), "man": man}


def verify_input_snapshot(paths: io.Paths, man: dict[str, Any]) -> int:
    """The data the OOS command reads must be the very snapshot the selection ran on (spec 8; hard stop before any output)."""
    before, after = man.get("inputs_sha256_before"), man.get("inputs_sha256_after")
    if man.get("inputs_unchanged") is not True:
        raise io.Phase3BError("selection manifest does not record inputs_unchanged == true")
    if not isinstance(before, dict) or not before or before != after:
        raise io.Phase3BError("selection manifest inputs_sha256_before and inputs_sha256_after are missing or differ")
    now = io.hash_inputs(paths)
    diff = sorted(k for k in set(now) | set(before) if now.get(k) != before.get(k))
    if diff:
        raise io.Phase3BError(f"current inputs differ from the snapshot the selection ran on: {diff[:5]}{' ...' if len(diff) > 5 else ''}")
    return len(now)


def _hash_all(paths: io.Paths, sel_names: list[str]) -> dict[str, str]:
    """COMPLETE protected-input snapshot for the OOS command (used for the initial AND the final comparison).

    = ``io.hash_inputs`` (Phase 3A manifest + all its listed outputs, processed manifest + all its listed files,
    config.yaml, frozen_methodology.json, dividend_units.py) + every selection output listed in the selection manifest
    + the selection run_manifest.json (repair r2: the earlier version omitted config, frozen and classifier files).
    """
    h = dict(io.hash_inputs(paths))
    for n in sel_names + ["run_manifest.json"]:
        h[f"phase3b/{n}"] = io.sha256_file(paths.outdir / n)
    h.update(io.hash_supplementary(paths))       # upstream provenance files (observed hashes; see provenance.py)
    return h


def compute(cfg: dict[str, Any], paths: io.Paths) -> dict[str, Any]:
    p3a_hash = io.sha256_file(paths.phase3a_dir / "run_manifest.json")
    sel = verify_selection(paths, p3a_hash)
    n_inputs_verified = verify_input_snapshot(paths, sel["man"])
    sel_names = sorted(sel["man"]["output_sha256"])
    before = _hash_all(paths, sel_names)
    # recorded hashes (if the selection or Phase 3A run recorded any) must match; otherwise they are recorded as observed NOW
    p3a_block = io.supplementary_block(json.loads((paths.phase3a_dir / "run_manifest.json").read_text()), "Phase 3A manifest")
    sel_block = io.supplementary_block(sel["man"], "selection manifest")     # absent key = legacy; null/malformed = error
    # verified against the Phase 3A record (historically recorded) AND the selection run's record (observed at selection time)
    supplementary = io.verify_supplementary(paths, [p3a_block, sel_block], "observed_at_oos_run")
    wm = pd.read_csv(paths.phase3a_dir / "window_manifest.csv")
    wm["available"] = wm["available"].astype(bool)
    av = wm[wm["available"]].reset_index(drop=True)
    sd = pd.read_csv(paths.phase3a_dir / "spread_diagnostics.csv", usecols=io.KEY + ["ols_status", "ols_alpha", "ols_beta"])
    pool = pd.read_csv(paths.outdir / "candidate_pool.csv")
    panel = io.load_signal_panel(paths)
    over = av[av["n_trading_days"] > K.OOS_REQUIRED_OBS]
    if len(over):
        raise io.Phase3BError(f"n_trading_days > {K.OOS_REQUIRED_OBS} for windows {over['window_id'].tolist()}: no truncation is performed")
    spans = {}
    for _, w in av.iterrows():
        sp = panel.loc[pd.Timestamp(w["trading_start"]):pd.Timestamp(w["trading_end"])]
        if len(sp) != int(w["n_trading_days"]):
            raise io.Phase3BError(f"{w['window_id']}: panel has {len(sp)} sessions in the trading span, window_manifest says {w['n_trading_days']}")
        spans[w["window_id"]] = sp
    acfg, kcfg = cfg["selection"]["spread_diagnostics"]["adf"], cfg["selection"]["spread_diagnostics"]["kpss"]
    arows, prow = [], []
    sdi = sd.set_index(io.KEY)
    for u in K.UNIVERSES:
        for _, w in av.iterrows():
            g = pool[(pool["universe"] == u) & (pool["window_id"] == w["window_id"])].sort_values("pool_rank")
            n, npairs = int(w["n_trading_days"]), len(g)
            status = ("no_selected_candidates" if npairs == 0 else
                      "available" if n == K.OOS_REQUIRED_OBS else "unavailable_insufficient_trading_observations")
            arows.append({"universe": u, "window_id": w["window_id"], "period": w["period"], "n_trading_days": n, "n_pool_pairs": npairs, "window_status": status})
            for _, r in g.iterrows():
                base = {"universe": u, "window_id": w["window_id"], "period": w["period"], "pool_rank": int(r["pool_rank"]), "pair_id": r["pair_id"],
                        "n_trading_days_window": n, "n_expected": K.OOS_REQUIRED_OBS}
                blank = {c: np.nan for c in PERSIST_COLUMNS[10:-1]} | {"warnings": ""}
                if status != "available":
                    prow.append({**base, "n_obs": n, "status": "unavailable", "reason": f"{n} trading observations < {K.OOS_REQUIRED_OBS}", **blank})
                    continue
                d = sdi.loc[(u, w["window_id"], r["pair_id"])]
                yt, xt = r["pair_id"].split("|")
                sp = spans[w["window_id"]]
                py, px = sp[yt].to_numpy(float), sp[xt].to_numpy(float)
                good = np.isfinite(py) & np.isfinite(px) & (py > 0) & (px > 0)
                if not good.all() or len(py) != K.OOS_REQUIRED_OBS:
                    prow.append({**base, "n_obs": int(good.sum()), "status": "unavailable",
                                 "reason": f"{int(good.sum())} valid trading observations < {K.OOS_REQUIRED_OBS} (non-finite or non-positive price in the trading window)", **blank})
                    continue
                spread = np.log(py) - float(d["ols_alpha"]) - float(d["ols_beta"]) * np.log(px)
                a = integ.run_adf(spread, acfg["regression"], acfg["autolag"])
                k = integ.run_kpss(spread, kcfg["regression"], kcfg["nlags"])
                ok = a["status"] == "ok" and k["status"] == "ok"
                prow.append({**base, "n_obs": K.OOS_REQUIRED_OBS, "status": "ok" if ok else "test_failed",
                             "reason": "" if ok else "; ".join(f"{n_}:{x['status']} {x['reason']}" for n_, x in (("adf", a), ("kpss", k)) if x["status"] != "ok"),
                             "adf_stat": a["statistic"], "adf_p": a["pvalue"], "adf_lags": a["lags"], "adf_nobs": a["nobs"], "adf_crit_5": a["crit_5"],
                             "kpss_stat": k["statistic"], "kpss_p": k["pvalue"], "kpss_lags": k["lags"], "kpss_crit_5": k["crit_5"],
                             "warnings": " | ".join(x for x in (a["warnings"], k["warnings"]) if x)})
    return {"availability": pd.DataFrame(arows, columns=AVAIL_COLUMNS), "persistence": pd.DataFrame(prow, columns=PERSIST_COLUMNS),
            "sel": sel, "before": before, "supplementary": supplementary, "sel_names": sel_names, "n_inputs_verified": n_inputs_verified}


def run_oos(cfg: dict[str, Any], paths: io.Paths, overwrite: bool = False) -> dict[str, Any]:
    if paths.oos_outdir.resolve() in (paths.outdir.resolve(), paths.phase3a_dir.resolve(), paths.processed_dir.resolve()):
        raise io.Phase3BError("OOS output directory must be dedicated (not the selection, Phase 3A or processed directory)")
    known = OOS_FILES + ["oos_run_manifest.json"]
    sp.check_final_dir(paths.oos_outdir, known, overwrite)
    res = compute(cfg, paths)
    before = res["before"]

    def write_outputs(stage):
        write_csv(res["availability"], stage / OOS_FILES[0])
        write_csv(res["persistence"], stage / OOS_FILES[1])
        after = sp.take_snapshot(lambda: _hash_all(paths, res["sel_names"]), "Phase 3B OOS")
        if after != before:
            raise sp.IntegrityError(f"a selection or Phase 3A input changed while the OOS command ran: {sp.snapshot_diff(before, after)[:8]}")
        av = res["availability"]
        outhash = {n: io.sha256_file(stage / n) for n in OOS_FILES}
        man = {"phase": "3B", "command": "oos", "spec_revision": 6, "run_status": "completed",
               "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "candidate_pool_sha256": res["sel"]["candidate_pool_sha256"], "selection_manifest_sha256": res["sel"]["selection_manifest_sha256"],
               "selection_input_snapshot_verified": True, "n_selection_inputs_verified": res["n_inputs_verified"],
               "inputs_sha256_before": before, "inputs_sha256_after": after, "selection_files_unchanged": True,
               "supplementary_inputs": res["supplementary"],
               "window_status_counts": av.groupby(["universe", "window_status"]).size().rename("n").reset_index().to_dict("records"),
               "persistence_status_counts": res["persistence"].groupby("status").size().to_dict(),
               "python": sys.version.split()[0], "platform": platform.platform(),
               "libraries": {"numpy": np.__version__, "pandas": pd.__version__, **_sm()},
               "output_sha256": outhash}
        (stage / "oos_run_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True, default=str), encoding="utf-8")
        res["manifest"] = man
        return outhash

    sp.publish_staged(paths.oos_outdir, known_files=known, manifest_name="oos_run_manifest.json", overwrite=overwrite, initial=before,
                      snapshot_fn=lambda: _hash_all(paths, res["sel_names"]), write_outputs=write_outputs, label="Phase 3B OOS")
    return res


def _sm() -> dict[str, str]:
    try:
        import statsmodels
        return {"statsmodels": statsmodels.__version__}
    except ImportError:
        return {}
