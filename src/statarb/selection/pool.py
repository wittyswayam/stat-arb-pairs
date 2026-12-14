"""Pool construction (spec section 4): rank, ticker exclusivity, cap. Pure pandas; no statistics."""
from __future__ import annotations

import pandas as pd


def build_pool(eligible: pd.DataFrame, max_pairs: int, max_per_ticker: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """eligible: rows of ONE (universe, window) with pair_id, ticker_y, ticker_x, p_adj_bonferroni2.

    Order: p_adj_bonferroni2 ascending, then pair_id ascending (ASCII, case-sensitive code-point order).
    Greedy: once ``max_pairs`` are accepted every later pair is 'skipped_cap'; otherwise a pair is accepted only if neither
    ticker already appears in ``max_per_ticker`` accepted pairs (config 1 = exclusive), else it is
    'skipped_ticker_used_by:<best-ranked accepted pair holding that ticker>'.
    Returns (pool with pool_rank, log with eligible_rank and disposition).
    """
    cols = ["pair_id", "ticker_y", "ticker_x", "p_adj_bonferroni2"]
    e = eligible.sort_values(["p_adj_bonferroni2", "pair_id"], kind="mergesort").reset_index(drop=True)
    used: dict[str, list[str]] = {}
    accepted: list[int] = []
    log = []
    for i, r in e.iterrows():
        if len(accepted) >= max_pairs:
            disp = "skipped_cap"
        else:
            blockers = [used[t][0] for t in (r["ticker_y"], r["ticker_x"]) if len(used.get(t, [])) >= max_per_ticker]
            if blockers:
                disp = "skipped_ticker_used_by:" + sorted(blockers, key=lambda p: e.index[e["pair_id"] == p][0])[0]
            else:
                disp = "selected"
                accepted.append(i)
                for t in (r["ticker_y"], r["ticker_x"]):
                    used.setdefault(t, []).append(r["pair_id"])
        log.append({"pair_id": r["pair_id"], "eligible_rank": i + 1, "disposition": disp})
    pool = e.loc[accepted].copy()
    pool["pool_rank"] = range(1, len(pool) + 1)
    return pool.reset_index(drop=True), pd.DataFrame(log, columns=["pair_id", "eligible_rank", "disposition"])
