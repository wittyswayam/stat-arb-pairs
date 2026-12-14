"""Candidate-pair construction for Phase 3A: canonical (alphabetical) identity, same-group only, no duplicates."""
from __future__ import annotations

import pandas as pd

from statarb.selection import windows as wf

PAIR_COLUMNS = ["universe", "group", "pair_id", "ticker_y", "ticker_x"]


def canonical_pair(a: str, b: str) -> tuple[str, str]:
    """A pair is unordered: (A,B) and (B,A) are the same pair. Y is the alphabetically first ticker."""
    if a == b:
        raise ValueError(f"a pair needs two different tickers, got {a}")
    return (a, b) if a < b else (b, a)


def candidate_pairs(cfg, tickers: list[str], universe: str) -> pd.DataFrame:
    raw = wf.candidate_pairs(cfg, tickers)           # within-group only; never cross-group
    rows = []
    for _, r in raw.iterrows():
        y, x = canonical_pair(r["ticker_a"], r["ticker_b"])
        rows.append({"universe": universe, "group": r["group"], "pair_id": f"{y}|{x}", "ticker_y": y, "ticker_x": x})
    df = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if df["pair_id"].duplicated().any():
        raise ValueError("duplicate canonical pairs")
    return df.sort_values(["group", "pair_id"]).reset_index(drop=True)
