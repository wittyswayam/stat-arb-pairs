"""Builds a tiny synthetic project root (files only) for end-to-end Phase 4 integration tests."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REAL = Path(__file__).resolve().parents[1]


def make_project(tmp: Path, seed=11, missing_xx_at=None, divs=None, spinoff_xx_ex=None):
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    n = len(cal)
    rng = np.random.default_rng(seed)
    lx = np.cumsum(rng.normal(0, 0.008, n)) + np.log(100)
    ou = np.zeros(n)
    for k in range(1, n):
        ou[k] = 0.90 * ou[k - 1] + rng.normal(0, 0.02)
    px = pd.DataFrame({"XX": np.exp(lx), "YY": np.exp(0.9 * lx + ou + 0.5), "SPY": np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)) + 4.5)}, index=cal)
    close = px.copy()
    dv = pd.DataFrame(0.0, index=cal, columns=px.columns)
    for (tk, k), a in (divs or {}).items():
        dv.iloc[k, dv.columns.get_loc(tk)] = a
    adj = close.copy()
    for tk in close.columns:                       # prev_close adjustment convention: ratio_t = C_t / (C_{t-1} - D_t)
        ratio = close[tk] / (close[tk].shift(1) - dv[tk])
        ratio.iloc[0] = 1.0
        adj[tk] = close[tk].iloc[0] * ratio.cumprod()
    cm, sg = close.copy(), adj.copy()
    if missing_xx_at:
        for k in missing_xx_at:
            cm.iloc[k, cm.columns.get_loc("XX")] = np.nan
            sg.iloc[k, sg.columns.get_loc("XX")] = np.nan
    rel = pd.DataFrame("as_reported", index=cal, columns=px.columns)
    pdir = tmp / "data/processed"; pdir.mkdir(parents=True)
    for name, df in (("prices_close", cm), ("prices_adj_close", adj), ("prices_signal_adj_close", sg),
                     ("prices_traded_close_reconstructed", cm), ("traded_close_reliability", rel), ("dividends", dv)):
        df.to_csv(pdir / f"{name}.csv")
    pd.DataFrame(1_000_000.0, index=cal, columns=px.columns).to_csv(pdir / "volume.csv")
    (tmp / "config").mkdir()
    for f in ("config.yaml", "phase4.yaml", "phase4.yaml.sha256"):
        shutil.copy(REAL / "config" / f, tmp / "config" / f)
    t0 = 504
    v0 = int(cal.searchsorted(pd.Timestamp("2018-01-01")))
    s0 = int(cal.searchsorted(pd.Timestamp("2021-01-01")))
    wrows = []
    for per, wid, a in (("train", "train-02", t0), ("validation", "validation-00", v0), ("test", "test-00", s0)):
        wrows.append({"period": per, "window_id": wid, "formation_start": cal[a - 504], "formation_end": cal[a - 1],
                      "trading_start": cal[a], "trading_end": cal[a + 125], "n_trading_days": 126, "available": True})
    tdir = tmp / "results/tables"; tdir.mkdir(parents=True)
    pd.DataFrame(wrows).to_csv(tdir / "phase2_windows_lookback.csv", index=False)
    if spinoff_xx_ex is None:
        fx = pd.DataFrame({"ex_date": [], "flat_at_close": [], "exit_signal_date": [], "reason": [], "ticker": []})
    else:
        k = spinoff_xx_ex
        fx = pd.DataFrame({"ex_date": [cal[k]], "flat_at_close": [cal[k - 1]], "exit_signal_date": [cal[k - 2]], "reason": ["forced_spinoff"], "ticker": ["XX"]})
    fx.to_csv(tdir / "phase2_forced_exit_schedule.csv", index=False)
    pd.DataFrame({"ticker": ["XX", "YY", "SPY"], "dividend_units_status": ["unverified", "no_adjustment_applied", "no_adjustment_applied"],
                  "dividend_units_assessment": ["unverified", "no_adjustment_applied", "no_adjustment_applied"]}).to_csv(tdir / "phase2_dividend_units_status.csv", index=False)
    pd.DataFrame({"ticker": ["XX", "YY", "SPY"], "in_primary": [True] * 3, "in_expanded": [True] * 3}).to_csv(tdir / "phase2_universes.csv", index=False)
    b3 = tmp / "results/phase3b"; b3.mkdir(parents=True)
    pool_rows, coef_rows = [], []
    for u in ("primary", "expanded"):
        for wid in ("train-02", "validation-00"):
            pool_rows.append({"universe": u, "window_id": wid, "pair_id": "YY|XX", "ticker_y": "YY", "ticker_x": "XX", "pool_rank": 1})
            # formation (alpha, beta) fitted by OLS on the real formation window of this synthetic panel
            a = t0 if wid == "train-02" else v0
            ly, lxx = np.log(px["YY"].iloc[a - 504:a]), np.log(px["XX"].iloc[a - 504:a])
            beta, alpha = np.polyfit(lxx, ly, 1)
            coef_rows.append({"universe": u, "window_id": wid, "pair_id": "YY|XX", "ols_alpha_3a": alpha, "ols_beta_3a": beta})
    pd.DataFrame(pool_rows).to_csv(b3 / "candidate_pool.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(b3 / "economic_filters.csv", index=False)
    h = hashlib.sha256((b3 / "candidate_pool.csv").read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256((tmp / "config/config.yaml").read_bytes()).hexdigest()
    (b3 / "run_manifest.json").write_text(json.dumps({"candidate_pool_sha256": h, "inputs_sha256_after": {"config/config.yaml": cfg_sha}}))
    return tmp
