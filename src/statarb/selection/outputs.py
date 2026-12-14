"""Deterministic writers, schemas and run manifest for Phase 3A."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statarb.selection.fdr_accounting import FDR_COLUMNS
from statarb.selection.pairs import PAIR_COLUMNS
from statarb.stats import _common as c

OUTPUT_FILES = ["candidate_pairs.csv", "window_manifest.csv", "integration_pretests.csv", "pair_screening.csv",
                "engle_granger_results.csv", "fdr_results.csv", "johansen_results.csv", "spread_diagnostics.csv",
                "reconciliation.csv", "universe_comparison.csv", "pair_stability.csv", "phase3a_summary.md"]

_TEST = ["statistic", "pvalue", "lags", "nobs", "crit_1", "crit_2_5", "crit_5", "crit_10", "status", "reason", "warnings"]
_KEY = ["universe", "window_id", "period", "group", "pair_id", "ticker_y", "ticker_x"]
SCHEMAS: dict[str, list[str]] = {
    "candidate_pairs.csv": PAIR_COLUMNS,
    "integration_pretests.csv": ["universe", "window_id", "period", "ticker", "formation_start", "formation_end", "data_status",
                                 "data_reason", "n_obs", "n_filled", "test"] + _TEST + ["leg_i1_status"],
    "pair_screening.csv": _KEY + ["spinoff_excluded", "blocking_events", "data_status", "data_reason", "n_obs", "n_filled_y",
                                  "n_filled_x", "corr_logret", "corr_threshold", "corr_screen_pass", "corr_screen_gates_fdr",
                                  "i1_status_y", "i1_status_x", "i1_status_pair", "eg_status", "exclusion_reason"],
    "engle_granger_results.csv": _KEY + ["stat_y_on_x", "p_y_on_x", "stat_x_on_y", "p_x_on_y", "p_adj_bonferroni2", "crit_5_y_on_x",
                                         "crit_5_x_on_y", "status_y_on_x", "status_x_on_y", "status", "reason", "warnings"],
    "fdr_results.csv": FDR_COLUMNS,
}
WINDOW_COLUMNS = ["window_id", "period", "available", "unavailable_reason", "formation_start", "formation_end", "trading_start",
                  "trading_end", "n_trading_days"] + [f"{u}_{k}" for u in ("primary", "expanded") for k in ("gross", "spinoff_excluded", "eligible")]


def _sorted(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[cols].sort_values(by, kind="mergesort").reset_index(drop=True)


def window_manifest(res: dict[str, Any], fw: int) -> pd.DataFrame:
    w = res["windows"].copy()
    w["unavailable_reason"] = np.where(w["available"], "", f"fewer than {fw} sessions of history precede the trading window (formation window NOT shortened)")
    for u in ("primary", "expanded"):
        el = res["elig"][u].groupby("window_id").agg(g=("eligible", "size"), e=("eligible", lambda x: int((~x).sum())))
        w[f"{u}_gross"] = w["window_id"].map(el["g"])
        w[f"{u}_spinoff_excluded"] = w["window_id"].map(el["e"])
        w[f"{u}_eligible"] = w[f"{u}_gross"] - w[f"{u}_spinoff_excluded"]
    return w[WINDOW_COLUMNS]


def tables(res: dict[str, Any], fw: int) -> dict[str, pd.DataFrame]:
    P = pd.concat([res["pairs"]["primary"], res["pairs"]["expanded"]], ignore_index=True)
    t = {"candidate_pairs.csv": _sorted(P, SCHEMAS["candidate_pairs.csv"], ["universe", "group", "pair_id"]),
         "window_manifest.csv": window_manifest(res, fw),
         "integration_pretests.csv": _sorted(res["pretests"], SCHEMAS["integration_pretests.csv"], ["universe", "window_id", "ticker", "test"]),
         "pair_screening.csv": _sorted(res["screening"], SCHEMAS["pair_screening.csv"], ["universe", "window_id", "group", "pair_id"]),
         "engle_granger_results.csv": _sorted(res["eg"], SCHEMAS["engle_granger_results.csv"], ["universe", "window_id", "group", "pair_id"]),
         "fdr_results.csv": _sorted(res["fdr"], FDR_COLUMNS, ["universe", "window_id", "group", "pair_id"])}
    jc = list(res["johansen"].columns) if len(res["johansen"]) else _KEY
    t["johansen_results.csv"] = res["johansen"].sort_values(["universe", "window_id", "group", "pair_id"], kind="mergesort").reset_index(drop=True) if len(res["johansen"]) else pd.DataFrame(columns=_KEY)
    t["spread_diagnostics.csv"] = res["spread"].sort_values(["universe", "window_id", "group", "pair_id"], kind="mergesort").reset_index(drop=True) if len(res["spread"]) else pd.DataFrame(columns=_KEY)
    return t


def status_counts(res: dict[str, Any]) -> pd.DataFrame:
    """Successful / failed / unavailable tests per universe and test kind."""
    rows = []

    def add(u, name, s):
        for st, n in s.value_counts().items():
            rows.append({"universe": u, "test": name, "status": st, "class": c.status_class(st), "n": int(n)})
    for u in ("primary", "expanded"):
        pre = res["pretests"][res["pretests"]["universe"] == u]
        for tname, g in pre.groupby("test"):
            add(u, tname, g["status"])
        eg = res["eg"][res["eg"]["universe"] == u]
        add(u, "eg_y_on_x", eg["status_y_on_x"]); add(u, "eg_x_on_y", eg["status_x_on_y"]); add(u, "eg_pair", eg["status"])
        add(u, "johansen", res["johansen"][res["johansen"]["universe"] == u]["status"])
        sd = res["spread"][res["spread"]["universe"] == u]
        add(u, "spread_adf", sd["adf_status"]); add(u, "spread_kpss", sd["kpss_status"])
    return pd.DataFrame(rows, columns=["universe", "test", "status", "class", "n"])


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")


def file_hashes(outdir: Path) -> dict[str, str]:
    return {n: hashlib.sha256((outdir / n).read_bytes()).hexdigest() for n in sorted(OUTPUT_FILES) if (outdir / n).exists()}


def build_manifest(cfg: dict[str, Any], cfg_path: Path, inputs: dict[str, Any], status: str, outdir: Path,
                   counts: pd.DataFrame, recon: pd.DataFrame, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    import scipy
    try:
        import statsmodels
        sm = statsmodels.__version__
    except ImportError:
        sm = None
    frozen = json.loads((cfg_path.parent / "frozen_methodology.json").read_text())
    return {
        "phase": "3A", "run_status": status, "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": None, "random_seed_note": "no stochastic component in Phase 3A; project seed (42) unused",
        "config_file_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "frozen_methodology_sha256_recorded": frozen["sha256"],
        "processed_processing_fingerprint": inputs["manifest"]["processing_fingerprint"],
        "processed_raw_config_fingerprint": inputs["manifest"]["raw_config_fingerprint"],
        "python": sys.version.split()[0], "platform": platform.platform(),
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "statsmodels": sm},
        "test_status_counts": counts.to_dict(orient="records"),
        "reconciliation_all_match": bool(recon["match"].all()),
        "output_sha256": file_hashes(outdir),
        **({"supplementary_inputs": inputs["supplementary"]} if inputs.get("supplementary") else {}), **(extra or {})}
