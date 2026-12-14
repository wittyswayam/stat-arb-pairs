"""Pool construction and comparison tests. SYNTHETIC."""
import numpy as np
import pandas as pd
import pytest

from statarb.selection import phase3b_compare as cmp
from statarb.selection.phase3b_io import Phase3BError
from statarb.selection.pool import build_pool


def _e(rows):
    return pd.DataFrame(rows, columns=["pair_id", "ticker_y", "ticker_x", "p_adj_bonferroni2"])


def test_rank_tiebreak_and_ticker_rule():
    e = _e([("B|C", "B", "C", 0.01), ("A|C", "A", "C", 0.01), ("D|E", "D", "E", 0.02), ("A|D", "A", "D", 0.005)])
    pool, log = build_pool(e, 20, 1)
    assert list(log["pair_id"]) == ["A|D", "A|C", "B|C", "D|E"]
    assert list(pool["pair_id"]) == ["A|D", "B|C"]
    d = dict(zip(log["pair_id"], log["disposition"]))
    assert d["A|C"] == "skipped_ticker_used_by:A|D" and d["D|E"] == "skipped_ticker_used_by:A|D" and d["B|C"] == "selected"
    assert list(pool["pool_rank"]) == [1, 2]


def test_ascii_case_sensitive_tiebreak():
    pool, _ = build_pool(_e([("a|b", "a", "b", 0.1), ("B|C", "B", "C", 0.1)]), 20, 1)
    assert list(pool["pair_id"]) == ["B|C", "a|b"]


def test_cap_checked_first():
    rows = [(f"T{i:02d}|U{i:02d}", f"T{i:02d}", f"U{i:02d}", 0.001 * (i + 1)) for i in range(25)]
    rows.append(("T00|Z", "T00", "Z", 0.9))
    pool, log = build_pool(_e(rows), 20, 1)
    assert len(pool) == 20
    d = dict(zip(log["pair_id"], log["disposition"]))
    assert d["T20|U20"] == "skipped_cap" and d["T00|Z"] == "skipped_cap"


def test_empty_pool():
    pool, log = build_pool(_e([]), 20, 1)
    assert len(pool) == 0 and len(log) == 0


W = pd.DataFrame({"window_id": ["train-00", "train-01", "validation-00", "test-00"], "period": ["train", "train", "validation", "test"]})


def test_two_measures_and_jaccard():
    p = {("train-00", "A|B"), ("train-01", "A|B")}
    e = {("train-00", "A|B"), ("validation-00", "C|D")}
    f = cmp.comparison_frame(p, e, W)
    obs = f[(f["unit"] == "pair_window_observation") & (f["scope_type"] == "period") & (f["scope"] == "all_periods")].iloc[0]
    dis = f[(f["unit"] == "distinct_pair") & (f["scope"] == "all_periods")].iloc[0]
    assert (obs["n_union"], obs["overlap"]) == (3, 1) and (dis["n_union"], dis["overlap"]) == (2, 1)
    assert obs["jaccard"] == pytest.approx(1 / 3) and dis["jaccard"] == pytest.approx(0.5)


def test_jaccard_undefined_when_union_empty():
    f = cmp.comparison_frame(set(), set(), W)
    assert (~f["jaccard_defined"].astype(bool)).all() and f["jaccard"].isna().all()


def test_sensitivity_frame_columns():
    f = cmp.comparison_frame({("train-00", "A|B")}, {("train-00", "A|B")}, W)
    s = cmp.sensitivity_frame(f, cmp.comparison_frame(set(), set(), W))
    assert "n_primary_main" in s.columns and "n_primary_without" in s.columns


def test_common_candidate_difference_hard_stop():
    base = {"window_id": "train-00", "pair_id": "A|B", "eligible": True, "beta_full": 1.0, "beta_half1": 1.0, "beta_half2": 1.1, "drift": 0.1,
            "ticker_y": "A", "ticker_x": "B", "period": "train", "group": "g", "p_adj_bonferroni2": 0.01, "q_selection": 0.01,
            "hl_sessions": 5.0, "zero_crossings": 20, "fail_reasons": ""}
    ok = pd.DataFrame([{**base, "universe": "primary"}, {**base, "universe": "expanded"}])
    cmp.pair_comparison_table(ok, {("primary", "train-00"): ["A|B"], ("expanded", "train-00"): ["A|B"]})
    bad = ok.copy()
    bad.loc[1, "beta_half2"] = 1.1000001
    with pytest.raises(Phase3BError):
        cmp.pair_comparison_table(bad, {("primary", "train-00"): [], ("expanded", "train-00"): []})
