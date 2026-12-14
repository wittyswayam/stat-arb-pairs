"""Phase 6 P6.3 controls. Phase 4 inputs and publication history are read-only."""
from dataclasses import dataclass, replace
import json
import platform
from pathlib import Path
import tempfile
import shutil
import os

import numpy as np
import pandas as pd
from filelock import FileLock

from statarb.backtest.engine import PairSpec, run_account
from statarb.backtest.phase4_run import build_reports, compute_metrics, load_inputs, _jsonable
from statarb.config import load_config
from statarb.experiments.phase6 import load_spec, restrict, sha, snapshot
from statarb.stats.cointegration import ols_hedge
from statarb.strategy.phase4_config import load_phase4_config

CODES = {"primary": 0, "expanded": 1}
PHASE3A = ("candidate_pairs.csv", "pair_screening.csv", "fdr_results.csv",
           "engle_granger_results.csv", "spread_diagnostics.csv", "window_manifest.csv")
KEY = ["window_id", "pair_id"]


def greedy(candidates, target):
    used, chosen = set(), []
    for p in candidates:
        if len(chosen) == target:
            break
        if p.ticker_y in used or p.ticker_x in used:
            continue
        used.update((p.ticker_y, p.ticker_x))
        chosen.append(replace(p, rank=len(chosen) + 1))
    return tuple(chosen)


def random_windows(windows, candidates, universe, draw):
    if universe not in CODES or type(draw) is not int or not 0 <= draw < 1000:
        raise ValueError("universe or draw outside the approved design")
    rng = np.random.default_rng(np.random.SeedSequence([42, CODES[universe], draw]))
    return [
        replace(w, pairs=greedy((rows[i] for i in rng.permutation(len(rows))), len(w.pairs)))
        if w.pairs else w
        for w in windows
        for rows in [tuple(sorted(candidates.get(w.window_id, ()), key=lambda p: p.pair_id))]
    ]


@dataclass
class ControlContext:
    root: Path
    inp: object
    extras: dict
    random_candidates: dict
    fdr_candidates: dict
    hashes: dict


def _phase3a_hashes(root):
    path = root / "results/phase3a"
    manifest = json.loads((path / "run_manifest.json").read_text())
    out = {}
    for name in PHASE3A:
        p = path / name
        h = sha(p)
        if h != manifest["output_sha256"][name]:
            raise ValueError(f"Phase 3A provenance mismatch: {name}")
        out[str(p.relative_to(root))] = h
    out["results/phase3a/run_manifest.json"] = sha(path / "run_manifest.json")
    return out


def _pairs(frame):
    return [PairSpec(r.pair_id, r.ticker_y, r.ticker_x, float(r.ols_alpha), float(r.ols_beta), 0)
            for r in frame.itertuples()]


def prepare(root, universe):
    root = Path(root).resolve()
    spec = load_spec(root)
    if universe not in CODES or universe not in spec["universes"]:
        raise ValueError("unsupported universe")
    base_file = root / "config/config.yaml"
    p4_file = root / "config/phase4.yaml"
    m3b = json.loads((root / "results/phase3b/run_manifest.json").read_text())
    if sha(base_file) != m3b["inputs_sha256_after"]["config/config.yaml"]:
        raise ValueError("Phase 3B configuration provenance mismatch")
    if sha(p4_file) != spec["baseline_sha256"]:
        raise ValueError("Phase 4 baseline configuration mismatch")
    cfg = load_phase4_config(p4_file, load_config(base_file))
    hashes = _control_hashes(root, cfg)
    base_inputs, ex = load_inputs(root, universe, cfg)
    inp, ex = restrict(base_inputs, ex, cfg)
    path = root / "results/phase3a"

    def read(name):
        d = pd.read_csv(path / name)
        return d.loc[d["universe"].eq(universe)].copy()

    eligible = read("candidate_pairs.csv").sort_values("pair_id")
    if eligible.pair_id.duplicated().any():
        raise ValueError("duplicated Phase 3A candidate pairs")
    screen = read("pair_screening.csv").set_index(KEY)
    windows = pd.read_csv(path / "window_manifest.csv", parse_dates=["formation_start", "formation_end"]).set_index("window_id")
    if not screen.index.is_unique or not windows.index.is_unique:
        raise ValueError("duplicate Phase 3A screen or window keys")
    fdr = read("fdr_results.csv")
    fdr = fdr.loc[fdr["fdr_reject_selection"].eq(True), KEY]
    eg = read("engle_granger_results.csv")[KEY + ["p_adj_bonferroni2"]]
    diag = read("spread_diagnostics.csv")[KEY + ["ticker_y", "ticker_x", "ols_alpha", "ols_beta"]]
    selected = fdr.merge(eg, on=KEY, how="left", validate="one_to_one").merge(diag, on=KEY, how="left", validate="one_to_one")
    rc, fc = {}, {}
    for w in inp.windows:
        if not w.pairs:
            continue
        wrow = windows.loc[w.window_id]
        if wrow["period"] != w.period:
            raise ValueError(f"period mismatch in {w.window_id}")
        i, j = (inp.cal.get_loc(wrow[col]) for col in ("formation_start", "formation_end"))
        if j - i + 1 != 504 or j >= w.start_idx:
            raise ValueError(f"invalid formation interval in {w.window_id}")
        prices = inp.signal.iloc[i:j + 1]
        logs = {}
        for t in (set(eligible.ticker_y) | set(eligible.ticker_x)) & set(prices.columns):
            x = prices[t].to_numpy(dtype=float)
            if np.isfinite(x).all() and (x > 0).all():
                logs[t] = np.log(x)
        rows = []
        for r in eligible.itertuples():
            excluded = screen.loc[(w.window_id, r.pair_id), "spinoff_excluded"]
            if not isinstance(excluded, (bool, np.bool_)):
                raise ValueError(f"unknown spin-off eligibility: {w.window_id} {r.pair_id}")
            if excluded or r.ticker_y not in logs or r.ticker_x not in logs:
                continue
            h = ols_hedge(logs[r.ticker_y], logs[r.ticker_x])
            if np.isfinite(h["alpha"]) and np.isfinite(h["beta"]) and h["beta"] > 0:
                rows.append(PairSpec(r.pair_id, r.ticker_y, r.ticker_x, h["alpha"], h["beta"], 0))
        missing = {p.pair_id for p in w.pairs} - {p.pair_id for p in rows}
        if missing:
            raise ValueError(f"real-pool pairs missing from random eligible set: {w.window_id} {sorted(missing)}")
        rc[w.window_id] = tuple(rows)
        f = selected.loc[selected.window_id.eq(w.window_id)].copy()
        if f.p_adj_bonferroni2.isna().any() or f.ticker_y.isna().any() or f.ticker_x.isna().any():
            raise ValueError(f"missing FDR statistics in {w.window_id}")
        f = f.loc[np.isfinite(f.ols_alpha) & np.isfinite(f.ols_beta) & f.ols_beta.gt(0)]
        fc[w.window_id] = tuple(_pairs(f.sort_values(["p_adj_bonferroni2", "pair_id"])))
    if _control_hashes(root, cfg) != hashes:
        raise RuntimeError("inputs changed during control preparation")
    return ControlContext(root, inp, ex, rc, fc, hashes)


def _control_hashes(root, cfg):
    paths = ("scripts/run_phase6_controls.py",)
    return (snapshot(root, cfg) | _phase3a_hashes(root)
            | {p: sha(root / p) for p in paths})


def _runtime():
    from importlib.metadata import version
    return {"python": platform.python_version(), **{
        p: version(p) for p in ("numpy", "pandas", "statsmodels", "scipy", "filelock")}}


def _verify_resume(out, identity):
    manifest = json.loads((out / "manifest.json").read_text())
    for k, v in identity.items():
        if manifest.get(k) != v:
            raise RuntimeError(f"checkpoint identity mismatch: {out.name} {k}")
    files = manifest.get("output_sha256", {})
    expected = {"metrics.json"} | {n + ".csv.gz" for n in ("ledger", "events", "trades", "legs", "flagged", "recon")}
    if set(files) != expected or {p.name for p in out.iterdir()} != expected | {"manifest.json"}:
        raise RuntimeError(f"incomplete checkpoint file set: {out.name}")
    for name, digest in files.items():
        if sha(out / name) != digest:
            raise RuntimeError(f"output checksum mismatch: {out.name}/{name}")


def run(ctx, control, draw=None, *, scope="validation_smoke", resume=False):
    if control == "random":
        windows = random_windows(ctx.inp.windows, ctx.random_candidates, ctx.inp.universe, draw)
        key = f"random_{draw:04d}"
        seed = [42, CODES[ctx.inp.universe], draw]
    elif control == "fdr" and draw is None:
        windows = [replace(w, pairs=greedy(ctx.fdr_candidates.get(w.window_id, ()), 20))
                   for w in ctx.inp.windows]
        key, seed = "fdr", None
    else:
        raise ValueError("unsupported control or FDR draw supplied")
    if scope not in {"validation_smoke", "production_train_validation"}:
        raise ValueError("invalid output scope")
    inp = replace(ctx.inp, windows=windows)
    cfg = inp.cfg
    directory = "stage_b" if scope == "production_train_validation" else "stage_b_smoke"
    out = ctx.root / "results/phase6" / directory / inp.universe / key
    identity = dict(universe=inp.universe, control=control, draw=draw, seed=seed, scope=scope,
                    runtime=_runtime(), input_sha256=ctx.hashes)
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out.parent / f".{key}.lock"), timeout=30):
        if out.exists():
            if not resume or scope != "production_train_validation":
                raise FileExistsError(out)
            if _control_hashes(ctx.root, cfg) != ctx.hashes:
                raise RuntimeError("inputs changed; refusing to resume")
            _verify_resume(out, identity)
            return out
        result = run_account(inp)
        reports = build_reports(result, inp, ctx.extras, ctx.root, cfg)
        metrics = compute_metrics(result, inp, ctx.extras, reports, cfg)
        metrics["evaluation_note"] = f"{scope}; train/validation only, descriptive controls, no p-values."
        if "test" in metrics["spans"] or (result["ledger"]["idx"] > inp.end_idx).any():
            raise RuntimeError("holdout leakage in controls")
        eligibility = ctx.random_candidates if control == "random" else ctx.fdr_candidates
        assignments = []
        for original, w in zip(ctx.inp.windows, windows, strict=True):
            if original.pairs:
                target = len(original.pairs) if control == "random" else 20
                assignments.append(dict(window=w.window_id, period=w.period, eligible=len(eligibility[w.window_id]),
                                        target_or_cap=target, matched_shortfall=max(0,target-len(w.pairs)) if control=="random" else None,
                                        pairs=[vars(p) for p in w.pairs]))
        stage = Path(tempfile.mkdtemp(prefix=f".{key}_", dir=out.parent))
        try:
            frames = {"ledger": result["ledger"], "events": result["events"], **{
                      k: reports[k] for k in ("trades", "legs", "flagged", "recon")}}
            for name, frame in frames.items():
                suffix = ".csv.gz" if scope == "production_train_validation" else ".csv"
                compression = {"method": "gzip", "compresslevel": 1, "mtime": 0} if suffix.endswith(".gz") else None
                frame.to_csv(stage / f"{name}{suffix}", index=False, compression=compression)
            (stage / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2))
            if _control_hashes(ctx.root, cfg) != ctx.hashes:
                raise RuntimeError("input or source changed; nothing published")
            manifest = identity | dict(status=result["status"], assignments=assignments,
                                       output_sha256={p.name: sha(p) for p in sorted(stage.iterdir())})
            (stage / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2))
            os.rename(stage, out)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return out
