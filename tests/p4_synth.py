"""Synthetic fixtures for the Phase 4 engine tests (deterministic, no files read)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import yaml

from statarb.backtest.engine import EngineInputs, PairSpec, PeriodSpec, WindowSpec
from statarb.strategy.phase4_config import DEFAULT_PHASE4_PATH


def base_cfg(**over):
    cfg = yaml.safe_load(DEFAULT_PHASE4_PATH.read_text())
    cfg = copy.deepcopy(cfg)
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return cfg


def make_inputs(n=200, tickers=("YY", "XX"), beta=1.0, z_by_idx=None, win=(0, 150), period_last=None, price=None,
                divs=None, missing=None, spinoff_ex=None, start=0, end=None, cfg=None, pairs=None, windows=None,
                first_date="2020-01-01", traded=None):
    cal = pd.bdate_range(first_date, periods=n)
    price = price or {}
    close = pd.DataFrame({t: np.full(n, 100.0) for t in tickers}, index=cal)
    for tk, arr in price.items():
        close[tk] = arr
    sig = close.copy()
    if missing:
        for tk, idxs in missing.items():
            for k in idxs:
                close.iloc[k, close.columns.get_loc(tk)] = np.nan
                sig.iloc[k, sig.columns.get_loc(tk)] = np.nan
    dv = pd.DataFrame(0.0, index=cal, columns=tickers)
    for (tk, k), amt in (divs or {}).items():
        dv.iloc[k, dv.columns.get_loc(tk)] = amt
    trad = traded if traded is not None else close.copy()
    pairs = pairs if pairs is not None else (PairSpec(f"{tickers[0]}|{tickers[1]}", tickers[0], tickers[1], 0.0, beta, 1),)
    pl = period_last if period_last is not None else n - 1
    windows = windows or [WindowSpec("w0", "train", win[0], win[1], tuple(pairs))]
    z = pd.Series(np.nan, index=cal)
    for k, v in (z_by_idx or {}).items():
        z.iloc[k] = v
    zo = {(p.ticker_y, p.ticker_x): z for p in pairs}
    # default: z = 1.0 (inside no band: no entry, no target, no stop) wherever not scripted
    zdef = z.fillna(1.0)
    zo = {k: zdef for k in zo}
    return EngineInputs(cal=cal, close=close, signal=sig, dividends=dv, traded_close=trad, traded_reliability=None,
                        windows=windows, periods=[PeriodSpec("train", pl)], spinoff_ex_idx=spinoff_ex or {},
                        start_idx=start, end_idx=end if end is not None else pl, cfg=cfg or base_cfg(), z_override=zo)
