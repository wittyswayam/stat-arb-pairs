"""Phase 4 baseline run: load frozen inputs, run one account per universe, build reports, publish (roadmap T10).

Nothing here tunes, sweeps or selects: the single pre-registered baseline configuration is run once per universe.
Final results are published only for status ``completed`` with every per-leg 5 bp audit within tolerance; any other
status is written to a separate ``results/phase4_nonfinal`` directory with a banner and is never called final.
"""
from __future__ import annotations

import contextlib
from filelock import FileLock, Timeout
import psutil
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from statarb.backtest import reporting
from statarb.backtest.engine import EngineInputs, PairSpec, PeriodSpec, WindowSpec, run_account
from statarb.config import load_config
from statarb.evaluation import metrics as M
from statarb.strategy.phase4_config import (APPROVED_PHASE4_CONFIG_SHA256, DEFAULT_PHASE4_PATH, load_phase4_config,
                                            sha256_file)

ROLE = {"train": "in_sample_dev", "validation": "validation", "test": "test_no_eligible_pairs"}
EVALUATION_NOTE = ("Descriptive only. 3 (primary) / 4 (expanded) active windows, no test-period trades, no profitability claim. "
                   "No controls or sensitivity runs were made in Phase 4: no claim that the economic filters beat random alternatives.")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hash(root: Path) -> dict[str, Any]:
    files = sorted(p for d in ("strategy", "backtest", "evaluation") for p in (root / "src/statarb" / d).glob("*.py"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode()); h.update(p.read_bytes())
    return {"files": {str(p.relative_to(root)): _sha(p) for p in files}, "combined_sha256": h.hexdigest(),
            "vcs": "no git repository in this project; the code archive hash identifies the code version"}


def input_files(root: Path, c4: dict) -> dict[str, Path]:
    p4 = c4["phase4"]
    d = root / "data/processed"
    out = {k: root / p4[k] for k in ("pool_file", "coef_file", "windows_file", "forced_exit_file", "dividend_status_file")}
    out.update({f"data/processed/{n}.csv": d / f"{n}.csv" for n in (
        "prices_close", "prices_adj_close", "prices_signal_adj_close", "prices_traded_close_reconstructed",
        "traded_close_reliability", "dividends")})
    out["results/tables/phase2_universes.csv"] = root / "results/tables/phase2_universes.csv"
    out["config/config.yaml"] = root / "config/config.yaml"
    out["config/phase4.yaml"] = DEFAULT_PHASE4_PATH if root == DEFAULT_PHASE4_PATH.parents[1] else root / "config/phase4.yaml"
    return out


def load_inputs(root: Path, universe: str, c4: dict) -> tuple[EngineInputs, dict]:
    root = Path(root)
    p4 = c4["phase4"]
    rd = lambda n: pd.read_csv(root / "data/processed" / f"{n}.csv", index_col=0, parse_dates=True)
    close, adj, sig = rd("prices_close"), rd("prices_adj_close"), rd("prices_signal_adj_close")
    trad, rel, div = rd("prices_traded_close_reconstructed"), rd("traded_close_reliability"), rd("dividends")
    cal = close.index
    pool = pd.read_csv(root / p4["pool_file"])
    coef = pd.read_csv(root / p4["coef_file"])
    # A2 provenance: the pool file must equal the recorded Phase 3B hash
    rec = json.loads((root / "results/phase3b/run_manifest.json").read_text())["candidate_pool_sha256"]
    if _sha(root / p4["pool_file"]) != rec:
        raise RuntimeError("candidate_pool.csv differs from the Phase 3B recorded hash")
    wtab = pd.read_csv(root / p4["windows_file"], parse_dates=["formation_end", "trading_start", "trading_end"])
    wtab = wtab[wtab["available"].astype(bool)].sort_values("trading_start")
    if (wtab["formation_end"] >= wtab["trading_start"]).any():
        raise RuntimeError("provenance gate: formation_end < trading_start violated")
    pool = pool[pool["universe"] == universe].merge(
        coef[["universe", "window_id", "pair_id", "ols_alpha_3a", "ols_beta_3a"]], on=["universe", "window_id", "pair_id"], how="left")
    if pool["ols_alpha_3a"].isna().any():
        raise RuntimeError("pool rows without formation alpha/beta")
    windows = []
    for _, w in wtab.iterrows():
        a, b = cal.get_loc(w["trading_start"]), cal.get_loc(w["trading_end"])
        pr = tuple(PairSpec(r.pair_id, r.ticker_y, r.ticker_x, float(r.ols_alpha_3a), float(r.ols_beta_3a), int(r.pool_rank))
                   for r in pool[pool["window_id"] == w["window_id"]].itertuples())
        windows.append(WindowSpec(w["window_id"], w["period"], int(a), int(b), pr))
    base = load_config(root / "config/config.yaml")
    periods = []
    for name in ("train", "validation", "test"):
        end = pd.Timestamp(base["periods"][name]["end"])
        periods.append(PeriodSpec(name, int(cal.searchsorted(end, side="right") - 1)))
    if cal[-1] < pd.Timestamp(base["periods"]["test"]["end"]) - pd.Timedelta(days=4):
        raise RuntimeError("data end earlier than the test period end")
    fx = pd.read_csv(root / p4["forced_exit_file"], parse_dates=["ex_date"])
    spin: dict[str, list[int]] = {}
    for r in fx.itertuples():
        spin.setdefault(r.ticker, []).append(int(cal.get_loc(r.ex_date)))
    inp = EngineInputs(cal=cal, close=close, signal=sig, dividends=div, traded_close=trad, traded_reliability=rel,
                       windows=windows, periods=periods, spinoff_ex_idx=spin, start_idx=windows[0].start_idx,
                       end_idx=periods[-1].last_idx, cfg=c4, universe=universe)
    uni = pd.read_csv(root / "results/tables/phase2_universes.csv")
    col = "in_primary" if universe == "primary" else "in_expanded"
    extras = {"adj": adj, "close": close, "div": div, "spin": spin, "uni_tickers": [t for t in uni.loc[uni[col].astype(bool), "ticker"] if t in adj.columns],
              "wtab": wtab}
    return inp, extras


def build_reports(res: dict, inp: EngineInputs, ex: dict, root: Path, c4: dict) -> dict[str, Any]:
    cal = inp.cal
    status_tab = pd.read_csv(root / c4["phase4"]["dividend_status_file"])
    flagged = reporting.flagged_tickers(status_tab)
    vol = pd.read_csv(root / "data/processed/volume.csv", index_col=0, parse_dates=True)
    dvol = (ex["close"] * vol.reindex(index=ex["close"].index, columns=ex["close"].columns))
    legs = reporting.leg_table(res, cal, flagged, dvol)
    trades = reporting.trade_table(res, legs, cal)
    rec = reporting.reconcile_legs(res, legs, ex["close"], ex["adj"], ex["div"], cal, float(c4["reconciliation"]["tolerance_bps"]),
                                   c4["reconciliation"]["convention"], {k: [cal[i] for i in v] for k, v in ex["spin"].items()}) if len(legs) else pd.DataFrame()
    if len(rec) and not rec["within_tolerance"].all() and res["status"] == "completed":
        res["status"] = "reconciliation_failed"
    return {"legs": legs, "trades": trades, "flagged": reporting.flagged_dividend_report(legs), "recon": rec, "flagged_set": sorted(flagged)}


def compute_metrics(res: dict, inp: EngineInputs, ex: dict, rep: dict, c4: dict) -> dict[str, Any]:
    ev = c4["evaluation"]
    L = res["ledger"].set_index("date")
    init = res["initial_capital"]
    had_events = bool(res["stale_ever"] or res["orphan_ever"])
    rel = M.reliability(res["status"], had_events)
    tdpy = int(ev["trading_days_per_year"])
    r_all = M.equity_returns(L["equity"], init)
    spy = M.benchmark_spy(ex["adj"], L.index)
    out = {"reliability": rel, "label": M.LABEL if had_events else None, "evaluation_note": EVALUATION_NOTE, "spans": {}}
    spans = {"all_periods": L.index == L.index} | {p: (L["period"] == p).to_numpy() for p in ("train", "validation", "test")}
    for name, mask in spans.items():
        idx = L.index[mask]
        if not len(idx):
            continue
        r = r_all.loc[idx]
        eq = L.loc[idx, "equity"]
        e_prev = init if name in ("all_periods", "train") else float(L["equity"].loc[:idx[0]].iloc[-2]) if len(L.loc[:idx[0]]) > 1 else init
        tr = rep["trades"]
        if len(tr):
            sel = tr[(tr["period"] == name)] if name != "all_periods" else tr
        else:
            sel = tr
        d: dict[str, Any] = {"role": ROLE.get(name, "all"), "n_sessions": int(len(idx)),
                             "perf": M.perf(r, eq, e_prev, tdpy, float(ev["risk_free_rate_annual"]), float(ev["sortino_mar_annual"])),
                             "trade_stats": M.trade_stats(sel) if len(sel) else {"n_trades": 0},
                             "active_windows": int(sel["window_id"].nunique()) if len(sel) else 0}
        d["meaningful"] = M.meaningful(d["trade_stats"].get("n_trades", 0), d["active_windows"], int(ev["min_trades_meaningful"]), int(ev["min_clusters_meaningful"]))
        gprev = L["gross"].shift(1).fillna(0.0).loc[idx]
        rg = float(L.loc[idx, "d_equity"].sum() / gprev.sum()) if gprev.sum() > 0 else float("nan")
        d["capital_efficiency_diagnostics"] = {
            "note": "diagnostics only, never headline; R_G is not an achievable return",
            "avg_gross_frac": float(L.loc[idx, "gross_frac"].mean()),
            "avg_gross_frac_invested_sessions": float(L.loc[idx, "gross_frac"][gprev > 0].mean()) if (gprev > 0).any() else float("nan"),
            "fraction_invested": float((L.loc[idx, "n_pairs"] > 0).mean()),
            "R_G_pnl_per_gross_dollar_session": rg, "R_G_annualised_x252": rg * 252 if np.isfinite(rg) else float("nan"),
            "max_gross_frac": float(L.loc[idx, "gross_frac"].max()), "max_abs_net_frac": float(L.loc[idx, "net_frac"].abs().max()),
            "max_open_pairs": int(L.loc[idx, "n_pairs"].max())}
        lg = rep["legs"]
        if len(lg):
            lg = lg[lg["period"] == name] if name != "all_periods" else lg
            traded = float((lg["q_panel"].abs() * lg["entry_price"]).sum() + (lg["q_panel"].abs() * lg["exit_price"].fillna(0.0)).sum())
            yrs = len(idx) / tdpy
            d["turnover_annualised"] = traded / float(L.loc[idx, "equity"].mean()) / yrs if yrs > 0 else float("nan")
        d["benchmarks"] = {"spy_buy_hold": M.perf(spy.loc[idx], (1 + spy.loc[idx]).cumprod(), 1.0, tdpy),
                           "equal_weight_universe": M.perf(M.benchmark_equal_weight(ex["adj"], idx, ex["uni_tickers"]), (1 + M.benchmark_equal_weight(ex["adj"], idx, ex["uni_tickers"])).cumprod(), 1.0, tdpy),
                           "cash": {"total_return": 0.0}}
        if len(idx) > 20 and r.std() > 0:
            d["beta_to_spy_all_sessions"] = M.beta_to_spy(r, spy.loc[idx], int(ev["newey_west_lag"]), tdpy)
            inv = (L["gross"].shift(1).fillna(0) > 0).loc[idx]
            d["beta_to_spy_invested_sessions"] = M.beta_to_spy(r, spy.loc[idx], int(ev["newey_west_lag"]), tdpy, inv)
        else:
            d["beta_to_spy_all_sessions"] = {"note": "no variation (no trades) or too few sessions"}
        if name == "all_periods" and r.std() > 0:
            h = M.hedged_returns(r, spy.loc[idx], int(ev["causal_beta_lookback_sessions"]))
            d["hedged_returns"] = {"beta_full": h["beta_full"], "expost_total": float((1 + h["expost"]).prod() - 1),
                                   "causal_total": float((1 + h["causal"]).prod() - 1)}
        out["spans"][name] = d
    div = reporting.dividend_split(rep["legs"])
    wt = ex["wtab"]
    n_w = len(wt)
    out["windows"] = {"available": int(n_w), "with_selected_pairs": int(sum(1 for w in inp.windows if w.pairs)),
                      "share_with_zero_eligible_pairs": float(sum(1 for w in inp.windows if not w.pairs) / n_w)}
    out["dividends_flagged_vs_other"] = div | {"note": reporting.FLAG_NOTE}
    # D15d: fields of families classified "suppressed" are omitted, not labelled (nothing changes for a clean run)
    removed = M.apply_reliability(out, rel)
    if removed:
        out["omitted_metric_fields"] = {"reason": "classified 'suppressed' (stale-marked interim valuation); omitted, not merely labelled",
                                        "fields": removed}
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def _context_from_rows(rows: list[dict], run_id: str, config_sha: str) -> dict[str, Any]:
    """Execution-count semantics of the append-only registry (audit MJ-3, reservations added by the D21 hardening).

    * ``execution_round``: one round = one run_id (reserved or completed; both universes of one invocation share it), counting
      rounds that were never registered (``record_type == "unregistered_execution_round"``) before the registered ones.
    * ``configurations_examined``: number of DISTINCT Phase 4 configuration hashes seen in the registry (plus this run). It is
      NOT the number of executions; several rounds can examine the same single configuration.
    """
    unregistered = sum(1 for r in rows if r.get("record_type") == "unregistered_execution_round")
    ids: list[str] = []
    cfgs: set[str] = {config_sha}
    for r in rows:
        if r.get("record_type") in (None, "execution", "execution_reserved"):
            if r["run_id"] not in ids:
                ids.append(r["run_id"])
            cfgs.add(r["config_phase4_sha256"])
        elif r.get("record_type") == "unregistered_execution_round" and r.get("config_phase4_sha256"):
            cfgs.add(r["config_phase4_sha256"])
    rnd = unregistered + (ids.index(run_id) + 1 if run_id in ids else len(ids) + 1)
    return {"execution_round": rnd, "execution_rounds_total_including_this": unregistered + len(set(ids) | {run_id}),
            "unregistered_prior_rounds": unregistered, "configurations_examined": len(cfgs),
            "configurations_examined_semantics": "distinct Phase 4 configuration hashes examined; not the number of executions"}


def registry_context(reg: Path, run_id: str, config_sha: str) -> dict[str, Any]:
    rows = []
    if reg.is_file():
        for line in reg.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return _context_from_rows(rows, run_id, config_sha)


# --------------------------------------------------------------------------------------------------------------------
# D21 run-history and rerun protection (closure pass).
# A Phase 4 execution for a universe is registered in the append-only registry. The registry, not the existence of an
# output directory, decides whether a run for that universe already happened: deleting results/phase4/<universe> does
# not make a rerun possible. A deliberate new execution needs (a) a run_id never seen in the registry and (b) a
# recorded, single-use authorization naming exactly the registered runs it supersedes. An authorized rerun is published
# in its own directory (results/phase4_rerun/<run_id>/<universe>); published outputs are never overwritten or moved.
# --------------------------------------------------------------------------------------------------------------------
class HistoryAnchor(NamedTuple):
    """Independent, in-source anchors of the project's published Phase 4 history (not stored in any file it protects)."""
    line_sha256: tuple[str, ...]                      # sha256 of each historical registry line incl. its newline (records 1-4)
    pool_sha256: str                                  # frozen Phase 3B candidate pool of THIS project (identifies the production root)
    manifest_sha256: tuple[tuple[str, str], ...]      # (relative path, sha256) of the two published baseline run manifests


PRODUCTION_ANCHOR = HistoryAnchor(
    line_sha256=(
        "8c8177e137bcf67d0c3e7fdcdcd5693d10366c395219896209b5bd5f37e9d874",
        "baf2f4f499731cf7bb01e890a9401b88024e643b1f1a585dcb86fdb97b70f0f1",
        "f5b5ead8218c1f0bff3bd91cd973b54b5ae9a6125e06dacf7e3e0289e454af51",
        "c5ea37b317d60860135cd9ca5810bf58363b455a89c0401121a8c5e69272a361",
    ),
    pool_sha256="7f301be608e6113296a4fc055a78cfe27855edd26a6f8c5c09ccd2c0f0eb43c2",
    manifest_sha256=(
        ("results/phase4/primary/run_manifest.json", "56a780ba1fb9c119ec0523cd8be728da88936b66b5aab0f5627a128e904d1597"),
        ("results/phase4/expanded/run_manifest.json", "52f606615de9eedf8ce09ee94388a953a5b868f8b4eb2694349bcdd7b45ca280"),
    ),
)
AUTHORIZATION_FIELDS = ("universes", "new_run_id", "supersedes_run_ids", "reason", "authorized_by", "authorized_at")
REGISTRY_NAME = "phase4_registry.jsonl"
REGISTRY_LOCK_NAME = "phase4_registry.lock"
EXEC_TYPES = (None, "execution", "execution_reserved")        # records that register a run_id for a universe (None = legacy)


class RerunRefused(RuntimeError):
    """A Phase 4 execution was refused by the run-history guard."""


_fault_hook = None          # failure-injection hook for tests only: called with a point name; inert (None) in production


def _fault(point: str) -> None:
    if _fault_hook is not None:
        _fault_hook(point)


def _production_triggers(raw: list[str], root: Path | None, out_base: Path | None, anchor: HistoryAnchor) -> list[str]:
    """Independent reasons to treat this registry as the project's production history (any ONE suffices).

    The trigger must not depend on the very record an attacker may have changed, so several independent signals are used:
    any historical registry line that still matches its anchor, and (only at the canonical location ``<root>/results``) the
    frozen candidate pool and the two published baseline manifests. Synthetic roots match none of them.
    """
    why = []
    for i, want in enumerate(anchor.line_sha256):
        if i < len(raw) and hashlib.sha256(raw[i].encode()).hexdigest() == want:
            why.append(f"registry line {i + 1} matches its historical anchor")
    if root is not None and out_base is not None and Path(out_base).resolve() == (Path(root) / "results").resolve():
        pool = Path(root) / "results/phase3b/candidate_pool.csv"
        if pool.is_file() and _sha(pool) == anchor.pool_sha256:
            why.append("frozen candidate pool of the production project")
        for rel, want in anchor.manifest_sha256:
            f = Path(root) / rel
            if f.is_file() and _sha(f) == want:
                why.append(f"published baseline manifest {rel}")
    return why


def verify_registry_history(reg: Path, raw: list[str], root: Path | None = None, out_base: Path | None = None,
                            anchor: HistoryAnchor | None = None) -> None:
    """The four historical records must be present and byte-identical whenever ANY independent production signal is found.

    Detection does not rely on the first record's own fields (run_id, universe, record_type), so changing them cannot
    switch the check off. A production root whose registry is missing or empty is refused as well.
    """
    anchor = anchor or PRODUCTION_ANCHOR
    why = _production_triggers(raw, root, out_base, anchor)
    if not why:
        return
    n = len(anchor.line_sha256)
    if len(raw) < n:
        raise RerunRefused(f"{reg.name} is missing or truncated: the {n} historical records are not all present ({why[0]})")
    for i, want in enumerate(anchor.line_sha256):
        if hashlib.sha256(raw[i].encode()).hexdigest() != want:
            raise RerunRefused(f"{reg.name} historical record {i + 1} was altered ({why[0]})")


def _parse_registry(reg: Path, raw: list[str]) -> list[dict]:
    """Rows of the registry. A malformed line is refused unless it is a torn fragment that a later, verified
    ``registry_torn_write_marker`` record accounts for (written by :func:`recover_registry`)."""
    rows, bad = [], None
    for n, line in enumerate(raw, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            if bad is not None:
                raise RerunRefused(f"{reg.name} line {n} is not valid JSON ({e}); the registry must stay append-only and intact") from e
            bad = (n, line.rstrip("\n"), e)
            continue
        if bad is not None:
            if rec.get("record_type") == "registry_torn_write_marker" and rec.get("fragment_sha256") == hashlib.sha256(bad[1].encode()).hexdigest():
                bad = None
            else:
                raise RerunRefused(f"{reg.name} line {bad[0]} is not valid JSON ({bad[2]}); the registry must stay append-only and intact")
        rows.append(rec)
    if bad is not None:
        raise RerunRefused(f"{reg.name} ends with a torn (incomplete) record at line {bad[0]}: an earlier execution was interrupted "
                           "while writing the registry; run `scripts/run_phase4.py --recover` before any new execution")
    return rows


def read_registry(reg: Path, root: Path | None = None, out_base: Path | None = None, anchor: HistoryAnchor | None = None) -> list[dict]:
    """Parse and verify the registry. A missing file is an empty history unless this is the production project's registry."""
    raw = reg.read_text().splitlines(keepends=True) if reg.is_file() else []
    verify_registry_history(reg, raw, root, out_base, anchor)
    return _parse_registry(reg, raw)


def execution_states(rows: list[dict]) -> dict[tuple[str, str], str]:
    """State of every (run_id, universe): completed | failed | abandoned | reserved_unfinished. Later records win."""
    st: dict[tuple[str, str], str] = {}
    for r in rows:
        k = (r.get("run_id"), r.get("universe"))
        rt = r.get("record_type")
        if rt in (None, "execution"):
            st[k] = "completed"
        elif rt == "execution_reserved":
            st[k] = "reserved_unfinished"
        elif rt == "execution_failed":
            st[k] = "failed"
        elif rt == "execution_abandoned":
            st[k] = "abandoned"
    return st


@contextlib.contextmanager
def registry_lock(out_base: Path, timeout_s: float = 120.0):
    """Exclusive OS-backed inter-process lock; released when the holder dies."""
    out_base = Path(out_base)
    out_base.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(out_base / REGISTRY_LOCK_NAME), timeout=timeout_s)
    try:
        lock.acquire()
    except Timeout as exc:
        raise RerunRefused(f"could not obtain the registry lock within {timeout_s:.0f}s (another Phase 4 process holds it)") from exc
    try:
        yield
    finally:
        lock.release()


def _append_records(reg: Path, records: list[dict], torn_point: str | None = None) -> None:
    """Append whole records with one O_APPEND write and fsync (append-only; nothing is ever rewritten)."""
    lines = [json.dumps(_jsonable(r)) + "\n" for r in records]
    data = "".join(lines).encode()
    fd = os.open(reg, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if _fault_hook is None or torn_point is None:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
        else:                                                    # failure injection: stop in the middle of the last record
            cut = len(data) - max(1, len(lines[-1].encode()) // 2)
            os.write(fd, data[:cut])
            _fault(torn_point)
            os.write(fd, data[cut:])
        os.fsync(fd)
    finally:
        os.close(fd)


def _load_authorization(authorization) -> tuple[dict, str]:
    if isinstance(authorization, dict):
        body = authorization
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    else:
        raw = Path(authorization).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RerunRefused(f"rerun authorization is not valid JSON: {e}") from e
    if not isinstance(body, dict):
        raise RerunRefused("rerun authorization must be a JSON object")
    unknown = sorted(set(body) - set(AUTHORIZATION_FIELDS))
    missing = [k for k in AUTHORIZATION_FIELDS if k not in body]
    if unknown or missing:
        raise RerunRefused(f"rerun authorization fields wrong (unknown {unknown}, missing {missing})")
    for k in ("new_run_id", "reason", "authorized_by", "authorized_at"):
        if not isinstance(body[k], str) or not body[k].strip():
            raise RerunRefused(f"rerun authorization field {k!r} must be a non-empty string")
    if len(body["reason"].strip()) < 20:
        raise RerunRefused("rerun authorization reason must explain why a new execution is needed (at least 20 characters)")
    for k in ("universes", "supersedes_run_ids"):
        v = body[k]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
            raise RerunRefused(f"rerun authorization field {k!r} must be a non-empty list of strings")
    return body, digest


def check_rerun_guard(rows: list[dict], root_out: Path, universe: str, run_id: str, authorization=None) -> dict | None:
    """Refuse an execution that would silently repeat or overwrite a registered one.

    Returns None for a first execution of ``universe`` and the registry authorization record for an authorized rerun.
    """
    registered = [r for r in rows if r.get("record_type") in EXEC_TYPES and r.get("universe") == universe]     # reserved or completed
    states = {k[0]: v for k, v in execution_states(rows).items() if k[1] == universe}
    seen_ids = {r.get("run_id") for r in rows if r.get("run_id")} | {r.get("new_run_id") for r in rows if r.get("new_run_id")}
    standing = [root_out / "phase4" / universe, root_out / "phase4_nonfinal" / universe]
    if any(r.get("run_id") == run_id for r in registered):
        raise RerunRefused(f"run_id {run_id!r} is already registered for the {universe} universe: a run identity is never reused")
    if authorization is None:
        existing = [str(d) for d in standing if d.exists()]
        if existing:                                                                            # attempted overwrite
            raise FileExistsError(f"{existing[0]} already exists; Phase 4 never overwrites a published run")
        if registered:                                                                          # output deleted, history remains
            raise RerunRefused(
                f"the {universe} universe already has registered Phase 4 execution(s) {sorted(states.items())}; "
                "(a 'reserved_unfinished' state means an earlier execution was interrupted: run `scripts/run_phase4.py --recover`); "
                "a new execution needs a recorded rerun authorization and a new run_id (deleting the output directory does not "
                "authorize a rerun)")
        return None
    body, digest = _load_authorization(authorization)
    if not registered:
        raise RerunRefused(f"rerun authorization given but the {universe} universe has no registered execution to supersede")
    if universe not in body["universes"]:
        raise RerunRefused(f"rerun authorization does not cover the {universe} universe")
    if body["new_run_id"] != run_id:
        raise RerunRefused(f"rerun authorization is for run_id {body['new_run_id']!r}, not {run_id!r}")
    if run_id in seen_ids:
        raise RerunRefused(f"run_id {run_id!r} already appears in the registry: an authorized rerun needs a genuinely new run identity")
    want = sorted({r["run_id"] for r in registered})
    if sorted(set(body["supersedes_run_ids"])) != want:
        raise RerunRefused(f"rerun authorization must name exactly the registered runs it supersedes {want}, not {sorted(set(body['supersedes_run_ids']))}")
    # An authorization is single-use by construction: it names ONE new_run_id, and that run_id is refused above once it appears
    # anywhere in the registry (a successful rerun writes both the authorization and the execution record).
    dest = [root_out / "phase4_rerun" / run_id / universe, root_out / "phase4_rerun_nonfinal" / run_id / universe]
    if any(d.exists() for d in dest):
        raise FileExistsError(f"{[d for d in dest if d.exists()][0]} already exists; Phase 4 never overwrites a published run")
    return {"record_type": "rerun_authorization", "universe": universe, "authorization_sha256": digest, "authorization": body,
            "supersedes_run_ids": want, "run_id": None, "new_run_id": run_id}


def reserve_execution(root: Path, out_base: Path, universe: str, run_id: str, config_sha: str, authorization=None) -> dict:
    """Atomically (under the registry lock) re-check the guard and append the reservation (and authorization) records.

    After this returns the registry records the run as RESERVED: from that moment no other execution of the universe can be
    authorized, whether this process completes, fails or is killed.
    """
    reg = Path(out_base) / REGISTRY_NAME
    with registry_lock(out_base):
        rows = read_registry(reg, root, out_base)
        auth_rec = check_rerun_guard(rows, out_base, universe, run_id, authorization)
        if _RESERVE_DELAY_S:
            time.sleep(_RESERVE_DELAY_S)                                  # test hook: widens the check-to-append window
        rid = uuid.uuid4().hex
        rec = {"record_type": "execution_reserved", "run_id": run_id, "universe": universe, "status": "reserved", "reservation_id": rid,
               "reserved_at": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(), "pid": os.getpid(),
               "authorized_rerun": auth_rec is not None, "config_phase4_sha256": config_sha, "purpose": "baseline_only_phase4",
               **_context_from_rows(rows, run_id, config_sha)}
        _append_records(reg, ([auth_rec] if auth_rec is not None else []) + [rec], torn_point="mid_append_reservation")
    return rec


_RESERVE_DELAY_S = 0.0


def _open_reservation(rows: list[dict], run_id: str, universe: str, reservation_id: str) -> dict:
    if execution_states(rows).get((run_id, universe)) != "reserved_unfinished":
        raise RerunRefused(f"the reservation for {run_id!r}/{universe} is no longer open (it was completed, failed or abandoned)")
    res = [r for r in rows if r.get("record_type") == "execution_reserved" and r["run_id"] == run_id and r["universe"] == universe]
    if not res or res[-1]["reservation_id"] != reservation_id:
        raise RerunRefused(f"reservation id mismatch for {run_id!r}/{universe}")
    return res[-1]


def publish_and_complete(root: Path, out_base: Path, stage: Path, out: Path, resv: dict, manifest: dict, final: bool, status: str) -> None:
    """Publish the staged directory and append the completion record as ONE critical section under the registry lock.

    An interruption anywhere inside leaves the reservation open (and possibly a published directory): both are recovered
    explicitly by :func:`recover_registry`; neither permits a silent rerun.
    """
    reg = Path(out_base) / REGISTRY_NAME
    with registry_lock(out_base):
        rows = read_registry(reg, root, out_base)
        _open_reservation(rows, resv["run_id"], resv["universe"], resv["reservation_id"])
        if out.exists():
            raise FileExistsError(f"{out} already exists; Phase 4 never overwrites a published run")
        _fault("before_publication")
        os.rename(stage, out)
        _fault("after_publication")
        rec = {"record_type": "execution", "run_id": resv["run_id"], "universe": resv["universe"], "status": status, "published_as_final": final,
               "reservation_id": resv["reservation_id"], "recovered_completion": False, "authorized_rerun": resv["authorized_rerun"],
               "config_phase4_sha256": manifest["config_phase4_sha256"], "code_sha256": manifest["code"]["combined_sha256"],
               **_context_from_rows(rows, resv["run_id"], manifest["config_phase4_sha256"]), "purpose": "baseline_only_phase4",
               "output_dir": str(out.relative_to(out_base)), "output_manifest_sha256": _sha(out / "run_manifest.json")}
        _append_records(reg, [rec], torn_point="mid_append_completion")


def _record_failure(out_base: Path, resv: dict, exc: BaseException) -> None:
    with contextlib.suppress(Exception):
        with registry_lock(out_base, timeout_s=10):
            reg = Path(out_base) / REGISTRY_NAME
            rows = read_registry(reg)
            if execution_states(rows).get((resv["run_id"], resv["universe"])) == "reserved_unfinished":
                _append_records(reg, [{"record_type": "execution_failed", "run_id": resv["run_id"], "universe": resv["universe"],
                                       "reservation_id": resv["reservation_id"], "published": False, "error_type": type(exc).__name__,
                                       "error": str(exc)[:500], "failed_at": datetime.now(timezone.utc).isoformat()}])


def _pid_alive(pid) -> bool:
    try:
        return psutil.pid_exists(int(pid))
    except (TypeError, ValueError, OverflowError):
        return True


def recover_registry(out_base: Path, root: Path | None = None, *, force: bool = False) -> list[dict]:
    """Explicitly resolve interrupted executions, append-only. Never deletes, rewrites or reruns anything.

    * A torn trailing record is terminated and accounted for by a ``registry_torn_write_marker`` (fragment hash + text).
    * Every open reservation whose owner is not alive gets exactly one terminal record: ``execution`` (with
      ``recovered_completion: true``) when its published output directory exists and verifies against its own manifest,
      otherwise ``execution_abandoned`` (interrupted before publication, or the output no longer exists / does not verify).
    * A reservation owned by a live process (same host) is left alone; on another host it is left alone unless ``force``.
    A recovered universe is still registered: a new execution still needs a rerun authorization naming the run.
    """
    out_base = Path(out_base)
    reg = out_base / REGISTRY_NAME
    actions: list[dict] = []
    with registry_lock(out_base):
        if reg.is_file():
            text = reg.read_text()
            body = [ln for ln in text.splitlines() if ln.strip()]
            frag, torn = (body[-1], False) if body else ("", False)
            if body:
                try:
                    json.loads(frag)
                except json.JSONDecodeError:
                    torn = True
            if text and not text.endswith("\n"):
                with reg.open("a") as fh:
                    fh.write("\n")
                if not torn:
                    actions.append({"action": "newline_terminated_complete_record"})
            if torn:
                mk = {"record_type": "registry_torn_write_marker", "fragment_sha256": hashlib.sha256(frag.encode()).hexdigest(),
                      "fragment_bytes": len(frag.encode()), "fragment_text": frag[:2000], "recorded_at": datetime.now(timezone.utc).isoformat()}
                _append_records(reg, [mk])
                actions.append({"action": "torn_fragment_marked", "fragment_sha256": mk["fragment_sha256"]})
        rows = read_registry(reg, root, out_base)
        states = execution_states(rows)
        for (rid, uni), state in states.items():
            if state != "reserved_unfinished":
                continue
            resv = [r for r in rows if r.get("record_type") == "execution_reserved" and r["run_id"] == rid and r["universe"] == uni][-1]
            same_host = resv.get("host") == socket.gethostname()
            if not force and ((same_host and _pid_alive(resv.get("pid"))) or not same_host):
                actions.append({"action": "left_open", "run_id": rid, "universe": uni,
                                "why": "owner process still alive" if same_host else "reservation belongs to another host (use force)"})
                continue
            cands = [out_base / "phase4" / uni, out_base / "phase4_nonfinal" / uni,
                     out_base / "phase4_rerun" / rid / uni, out_base / "phase4_rerun_nonfinal" / rid / uni]
            found = None
            for d in cands:
                mf = d / "run_manifest.json"
                if mf.is_file():
                    try:
                        m = json.loads(mf.read_text())
                    except json.JSONDecodeError:
                        continue
                    if m.get("reservation_id") == resv["reservation_id"] and m.get("run_id") == rid:
                        found = (d, m)
            if found is not None:
                d, m = found
                ok = all((d / name).is_file() and _sha(d / name) == h for name, h in m.get("output_sha256", {}).items()) and bool(m.get("output_sha256"))
                if ok:
                    rec = {"record_type": "execution", "run_id": rid, "universe": uni, "status": m["status"], "published_as_final": m["published_as_final"],
                           "reservation_id": resv["reservation_id"], "recovered_completion": True, "authorized_rerun": resv["authorized_rerun"],
                           "config_phase4_sha256": m["config_phase4_sha256"], "code_sha256": m["code"]["combined_sha256"],
                           **{k: resv[k] for k in ("execution_round", "execution_rounds_total_including_this", "unregistered_prior_rounds",
                                                   "configurations_examined", "configurations_examined_semantics")},
                           "purpose": "baseline_only_phase4", "output_dir": str(d.relative_to(out_base)),
                           "output_manifest_sha256": _sha(d / "run_manifest.json"), "recovered_at": datetime.now(timezone.utc).isoformat()}
                    _append_records(reg, [rec])
                    actions.append({"action": "completed_from_published_output", "run_id": rid, "universe": uni})
                    continue
                reason, present = "published output present but does not verify against its manifest (left in place)", True
            else:
                reason, present = "no published output found: interrupted before publication, or the output directory was removed", False
            _append_records(reg, [{"record_type": "execution_abandoned", "run_id": rid, "universe": uni, "reservation_id": resv["reservation_id"],
                                   "published": present, "reason": reason, "recovered_at": datetime.now(timezone.utc).isoformat()}])
            actions.append({"action": "abandoned", "run_id": rid, "universe": uni, "output_present": present})
    return actions


def run_universe(root: Path, universe: str, run_id: str, out_root: Path | None = None, rerun_authorization=None) -> dict[str, Any]:
    root = Path(root)
    out_base = Path(out_root) if out_root else root / "results"
    reg = out_base / REGISTRY_NAME
    # D21: the registry decides whether this universe was already run (cheap pre-flight; the authoritative check is made
    # again under the registry lock when the reservation is written)
    check_rerun_guard(read_registry(reg, root, out_base), out_base, universe, run_id, rerun_authorization)
    # audit MJ-2: the pre-registered config.yaml is mandatory and must itself be the recorded Phase 3B version
    base_path = root / "config/config.yaml"
    recorded_base = json.loads((root / "results/phase3b/run_manifest.json").read_text()).get("inputs_sha256_after", {}).get("config/config.yaml")
    if recorded_base is None or _sha(base_path) != recorded_base:
        raise RuntimeError("config/config.yaml differs from the hash recorded in the Phase 3B manifest (or none is recorded)")
    base = load_config(base_path)
    # the approved file must equal the hash anchored in source code (not only the sidecar), then it is validated
    # against the strict allow-list and the pre-registered values; the sidecar must agree as well
    c4 = load_phase4_config(root / "config/phase4.yaml", base)
    rec_hash = (root / "config/phase4.yaml.sha256").read_text().split()[0]
    if rec_hash != sha256_file(root / "config/phase4.yaml"):
        raise RuntimeError("config/phase4.yaml differs from its frozen hash")
    files = input_files(root, c4)
    before = {k: _sha(p) for k, p in files.items()}
    inp, ex = load_inputs(root, universe, c4)
    # D21 protocol step 1: RESERVE (append-only, locked). Everything below is covered by the reservation.
    resv = reserve_execution(root, out_base, universe, run_id, sha256_file(root / "config/phase4.yaml"), rerun_authorization)
    _fault("after_reservation")
    out = stage = None
    try:
        res = run_account(inp)
        rep = build_reports(res, inp, ex, root, c4)
        met = compute_metrics(res, inp, ex, rep, c4)
        after = {k: _sha(p) for k, p in files.items()}
        if before != after:
            raise RuntimeError("an input file changed during the run: nothing published")
        final = res["status"] == "completed"
        if rerun_authorization is None:
            out = out_base / ("phase4" if final else "phase4_nonfinal") / universe
        else:
            out = out_base / ("phase4_rerun" if final else "phase4_rerun_nonfinal") / run_id / universe
        if out.exists():
            raise FileExistsError(f"{out} already exists; Phase 4 never overwrites a published run")
        stage = out.parent / f".staging_{universe}_{uuid.uuid4().hex[:8]}"
        stage.mkdir(parents=True)
        L = res["ledger"].copy()
        L.to_csv(stage / "ledger_daily.csv", index=False)
        res["events"].to_csv(stage / "events.csv", index=False)
        rep["trades"].to_csv(stage / "trades.csv", index=False)
        rep["legs"].to_csv(stage / "legs.csv", index=False)
        rep["flagged"].to_csv(stage / "flagged_dividends_by_leg.csv", index=False)
        rep["recon"].to_csv(stage / "reconciliation_5bp_by_leg.csv", index=False)
        if len(rep["trades"]):
            rep["trades"].groupby("window_id").agg(n_trades=("pid", "size"), net_pnl=("net_pnl", "sum")).reset_index().to_csv(stage / "by_window.csv", index=False)
        else:
            pd.DataFrame(columns=["window_id", "n_trades", "net_pnl"]).to_csv(stage / "by_window.csv", index=False)
        if len(rep["trades"]):
            rep["trades"].groupby("pair_id").agg(n_trades=("pid", "size"), net_pnl=("net_pnl", "sum")).reset_index().to_csv(stage / "by_pair.csv", index=False)
        (stage / "metrics.json").write_text(json.dumps(_jsonable(met), indent=2))
        banner = ("FINAL (status completed). " if final else f"NOT FINAL / INCOMPLETE: status {res['status']}. Diagnostics only. ") + EVALUATION_NOTE
        (stage / "STATUS.txt").write_text(banner + "\n")
        manifest = {"run_id": run_id, "reservation_id": resv["reservation_id"], "phase": "phase4_baseline", "universe": universe,
                    "status": res["status"], "published_as_final": final,
                    "halt_detail": res["halt_detail"], "config_phase4_sha256": sha256_file(root / "config/phase4.yaml"),
                    "config_phase4_anchor_sha256": APPROVED_PHASE4_CONFIG_SHA256,
                    "config_base_sha256": _sha(base_path),
                    "evaluation_parameters": c4["evaluation"], "missing_data": c4["missing_data"],
                    "inputs_sha256_before": before, "inputs_sha256_after": after, "inputs_unchanged": before == after,
                    "code": code_hash(root), "python": sys.version, "platform": platform.platform(),
                    "event_counters": res["counters"], "flagged_dividend_tickers": rep["flagged_set"],
                    "n_trades": int(len(rep["trades"])), "n_legs": int(len(rep["legs"])),
                    "reconciliation_all_within_5bp": bool(rep["recon"]["within_tolerance"].all()) if len(rep["recon"]) else True,
                    "note": reporting.FLAG_NOTE}
        manifest["output_sha256"] = {p.name: _sha(p) for p in sorted(stage.iterdir())}
        (stage / "run_manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2))
        # protocol steps 2-3: publish + completion record, one critical section under the registry lock
        publish_and_complete(root, out_base, stage, out, resv, manifest, final, res["status"])
    except BaseException as exc:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        published = out is not None and (out / "run_manifest.json").is_file() and stage is not None and not stage.exists() and \
            json.loads((out / "run_manifest.json").read_text()).get("reservation_id") == resv["reservation_id"]
        if not published:
            _record_failure(out_base, resv, exc)            # nothing was published: the failure is recorded, the run id stays used
        raise
    return {"status": res["status"], "out": str(out), "result": res, "reports": rep, "metrics": met, "manifest": manifest}
