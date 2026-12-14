import numpy as np
import pandas as pd
import pytest

from statarb import universes as uni
from statarb.config import ConfigError, load_config
from statarb.data import independent_check as ic
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = {"tolerance_rel": 0.01, "abs_slack": 0.0006, "ex_date_window_days": 3, "record_date_window_days": 5,
     "min_informative": 8, "share_confirm": 0.9, "share_reject": 0.1}


def _setup(n_div=12, nsplit_factor=2.0):
    idx = pd.bdate_range("2015-01-01", periods=1500)
    div = pd.Series(0.0, index=idx)
    spl = pd.Series(0.0, index=idx)
    spl.iloc[1200] = nsplit_factor  # 2:1 split late in sample: earlier dividends are rescaled by 1/2 if scaled
    dates = idx[40:40 + 80 * n_div:80]
    return idx, div, spl, dates


def _records(dates, amt, basis="traded_unadjusted"):
    return pd.DataFrame({"ticker": "X", "source": "s", "source_url": "u", "retrieved": "2026-12-01", "amount_basis": basis,
                         "date_kind": "ex_date", "date": dates, "amount": amt})


def test_confirms_scaled_and_unscaled():
    idx, div, spl, dates = _setup()
    d_scaled = div.copy(); d_scaled.loc[dates] = 0.25   # published 0.50, Yahoo stored back-adjusted
    _, s = ic.compare_source(_records(dates, 0.50), d_scaled, spl, P)
    assert s["verdict"] == "independent_confirms_scaled"
    d_un = div.copy(); d_un.loc[dates] = 0.50
    _, s = ic.compare_source(_records(dates, 0.50), d_un, spl, P)
    assert s["verdict"] == "independent_confirms_unscaled"


def test_date_offset_and_no_match():
    idx, div, spl, dates = _setup()
    d = div.copy(); d.loc[dates] = 0.25
    shifted = _records(dates + pd.Timedelta(days=2), 0.50)
    det, s = ic.compare_source(shifted, d, spl, P)
    assert det["matched"].all() and s["verdict"] == "independent_confirms_scaled"
    far = _records(dates + pd.Timedelta(days=20), 0.50)
    _, s = ic.compare_source(far, d, spl, P)
    assert s["verdict"] == "no_matches"


def test_uninformative_after_last_action():
    idx, div, spl, _ = _setup()
    late = idx[1300:1300 + 80 * 10:80]
    d = div.copy(); d.loc[late] = 0.5
    _, s = ic.compare_source(_records(late, 0.5), d, spl, P)
    assert s["verdict"].startswith("uninformative")


def test_partial_fit_is_inconclusive_not_forced():
    idx, div, spl, dates = _setup(n_div=14)
    d = div.copy(); d.loc[dates] = 0.25
    d.loc[dates[:3]] = 0.31     # three rows fit neither hypothesis: 11/14 = 0.79 < 0.9
    _, s = ic.compare_source(_records(dates, 0.50), d, spl, P)
    assert s["verdict"] == "inconclusive_mixed"


def test_split_adjusted_basis_conversion():
    idx, div, spl, dates = _setup()
    d = div.copy(); d.loc[dates] = 0.25
    # source already adjusted to current shares (genuine split): published 0.25 == scaled expectation
    _, s = ic.compare_source(_records(dates, 0.25, "split_adjusted_to_current_shares"), d, spl, P)
    assert s["verdict"] == "independent_confirms_scaled"


def test_run_all_no_source():
    idx, div, spl, dates = _setup()
    d = pd.DataFrame({"X": div, "Y": div}); sp = pd.DataFrame({"X": spl, "Y": spl})
    _, s = ic.run_all(_records(dates, 0.5), ["X", "Y"], d, sp, P)
    assert s.set_index("ticker").loc["Y", "verdict"] == "no_independent_source_retrieved"


def test_config_universes_validation():
    cfg = load_config(ROOT / "config" / "config.yaml")
    assert cfg["universes"]["fdr_scope"] == "per_universe"
    import copy, yaml
    from statarb.config import _validate_universes
    bad = copy.deepcopy(cfg); bad["universes"]["primary"]["include_dividend_unit_assessments"].append("unverified_insufficient_evidence")
    with pytest.raises(ConfigError):
        _validate_universes(bad)
    bad = copy.deepcopy(cfg); bad["universes"]["fdr_scope"] = "pooled"
    with pytest.raises(ConfigError):
        _validate_universes(bad)


def _mem_inputs(cfg):
    q = pd.DataFrame({"ticker": ["T", "USO", "CL", "BAD", "SPIN"], "included": [True, True, True, True, True],
                      "n_split_events": [1, 1, 1, 0, 1], "n_spinoff_like": [1, 0, 0, 0, 1],
                      "dividend_units_assessment": ["verified_unscaled_reconstructable", "no_dividends_in_adjusted_history",
                                                    "unverified_insufficient_evidence", "no_adjustment_applied",
                                                    "no_dividends_in_adjusted_history"],
                      "dividend_units_status": ["x"] * 5,
                      "signal_source": ["rebuilt_from_close_and_rescaled_dividends"] + ["yahoo_adj_close"] * 4})
    return q, pd.DataFrame(columns=["ticker", "date", "kind", "value", "detail"])


def test_membership_rules():
    cfg = load_config(ROOT / "config" / "config.yaml")
    q, fl = _mem_inputs(cfg)
    m = uni.build_membership(q, fl, cfg).set_index("ticker")
    assert m.loc["T", "in_primary"] and m.loc["USO", "in_primary"] and m.loc["BAD", "in_primary"]
    assert not m.loc["CL", "in_primary"]                 # unverified stays out of primary ...
    assert m["in_expanded"].all()                        # ... but in expanded
    assert not m.loc["SPIN", "in_primary"]               # no-dividend class with spin-off events is not suitable
    assert (m["independent_validation"] == "no_independent_source_retrieved").all()


def test_independent_confirmation_qualifies_without_changing_classifier():
    cfg = load_config(ROOT / "config" / "config.yaml")
    q, fl = _mem_inputs(cfg)
    ind = pd.DataFrame({"ticker": ["CL", "DUK"], "verdict": ["independent_confirms_scaled", "inconclusive_mixed"]})
    q.loc[len(q)] = ["DUK", True, 1, 0, "unverified_insufficient_evidence", "x", "yahoo_adj_close"]
    m = uni.build_membership(q, fl, cfg, ind).set_index("ticker")
    assert m.loc["CL", "in_primary"] and "independent validation" in m.loc["CL", "primary_reason"]
    assert m.loc["CL", "dividend_units_assessment"] == "unverified_insufficient_evidence"   # frozen result untouched
    assert not m.loc["DUK", "in_primary"]                                                    # inconclusive does not qualify


def test_independent_confirmation_with_spinoff_does_not_qualify():
    cfg = load_config(ROOT / "config" / "config.yaml")
    q, fl = _mem_inputs(cfg)
    q.loc[q.ticker == "CL", "n_spinoff_like"] = 1
    ind = pd.DataFrame({"ticker": ["CL"], "verdict": ["independent_confirms_scaled"]})
    assert not uni.build_membership(q, fl, cfg, ind).set_index("ticker").loc["CL", "in_primary"]
