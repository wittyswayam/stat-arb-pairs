"""EDA and report tests on synthetic data, plus the end-to-end Phase 2 script on a synthetic raw folder."""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from statarb.config import load_config
from statarb.data import clean as cl
from statarb.data import download as dl
from statarb.data import eda
from synthetic import make_market, to_raw_yahoo_columns

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cfg():
    c = copy.deepcopy(load_config())
    c["data"]["start_date"], c["data"]["end_date"] = "2021-01-04", "2021-12-31"
    c["periods"] = {"train": {"start": "2021-01-04", "end": "2021-04-30"},
                    "validation": {"start": "2021-05-01", "end": "2021-08-31"},
                    "test": {"start": "2021-09-01", "end": "2021-12-31"}}
    return c


@pytest.fixture()
def result(cfg):
    raw = {t: make_market(seed=i, dividends={100: 1.0}, ex_day_move=0.01).frame
           for i, t in enumerate(["SPY", "IVV", "VOO", "XOM", "CVX"], start=1)}
    raw["^VIX"] = make_market(seed=9).frame
    return cl.clean_panel(raw, [], cfg)


def test_return_summary_and_coverage(result, cfg):
    s = eda.return_summary(result)
    assert set(s.index) == set(result.included) and (s["n_obs"] == len(result.calendar) - 1).all()
    cov = eda.coverage_table(result)
    assert cov.loc["SPY", 2021] == len(result.calendar)
    pc = eda.period_coverage(result, cfg)
    assert pc["tickers_complete"].max() == len(result.included)


def test_group_correlations_only_within_groups(result, cfg):
    g = {"etf": ["SPY", "IVV", "VOO"], "energy": ["XOM", "CVX", "COP"]}   # COP absent: ignored
    t = eda.group_correlation_table(result, g)
    assert len(t) == 3 + 1 and set(t.group) == {"etf", "energy"}


def test_figures_are_written(result, cfg, tmp_path):
    paths = eda.make_figures(result, cfg, tmp_path)
    assert len(paths) == 5 and all(Path(p).stat().st_size > 1000 for p in paths)


def _load_script():
    spec = importlib.util.spec_from_file_location("run_phase2", ROOT / "scripts" / "run_phase2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_script_refuses_without_raw_data(tmp_path, cfg, capsys, monkeypatch):
    mod = _load_script()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    import yaml
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump(cfg))
    assert mod.main(["--config", str(cfgp)]) == 1
    assert "No raw data available" in capsys.readouterr().err
    assert not (tmp_path / "data" / "processed" / "prices_adj_close.csv").exists()


def test_end_to_end_on_synthetic_raw_folder(tmp_path, cfg, monkeypatch):
    import yaml
    full = copy.deepcopy(cfg)
    names = ["SPY", "IVV", "XOM", "CVX", "^VIX"]
    frames = {t: to_raw_yahoo_columns(make_market(seed=i, dividends={100: 1.0}, ex_day_move=0.01).frame)
              for i, t in enumerate(names, start=1)}
    dl.download_all(full, tmp_path, tickers=names, fetcher=lambda tk, *_: frames[tk], sleep=lambda s: None)
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump(full))
    mod = _load_script()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    assert mod.main(["--config", str(cfgp)]) == 0
    rep = (tmp_path / "reports" / "data_quality_report.md").read_text()
    assert "Download status" in rep and "missing_raw_file" in rep and "SPY" in rep
    assert (tmp_path / "data" / "processed" / "processed_manifest.json").exists()
    assert len(list((tmp_path / "results" / "figures").glob("eda_*.png"))) == 5


# ---------------------------------------------------------------------------
# Real-data analysis helpers, tested on synthetic data
# ---------------------------------------------------------------------------
from statarb.data import reconcile as rc  # noqa: E402


@pytest.fixture()
def result2(cfg):
    raw = {"SPY": make_market(seed=1, dividends={60: 1.0, 180: 1.0}, splits={120: 2.0}, ex_day_move=0.01).frame,
           "XOM": make_market(seed=3, dividends={60: 0.5}, splits={150: 1.042}, ex_day_move=0.01).frame,
           "^VIX": make_market(seed=9).frame}
    return raw, cl.clean_panel(raw, [], cfg)


def test_corporate_actions_table_classifies_split_and_fractional_factor(result2, cfg):
    raw, res = result2
    t = eda.corporate_actions_table(raw, res.calendar, cfg, ["SPY", "XOM"])
    kinds = t.set_index("ticker")[["kind", "check"]]
    assert kinds.loc["SPY", "kind"] == "genuine_split" and kinds.loc["SPY", "check"] == "ok"
    assert kinds.loc["XOM", "kind"] == "spinoff_like"
    assert kinds.loc["XOM", "check"] == "declared_split_small_ratio"
    assert (t["adj_close_ratio"] / t["close_ratio"] - 1).abs().max() < 1e-9


def test_ledger_reconciliation_table_long_short_mirror_and_data_gap_zero(result2, cfg):
    _, res = result2
    t = eda.ledger_reconciliation_table(res, cfg)
    assert set(t.side) == {"long", "short"} and t.within_tolerance.all()
    assert t.data_gap_bps.abs().max() < 1e-6
    full = t[t.window == "full"].set_index(["ticker", "side"])
    for tk in res.included:
        assert full.loc[(tk, "short"), "dividend_pct"] == pytest.approx(-full.loc[(tk, "long"), "dividend_pct"])
        assert full.loc[(tk, "short"), "dividend_pct"] < 0
        assert full.loc[(tk, "short"), "ledger_total_pct"] == pytest.approx(-full.loc[(tk, "long"), "ledger_total_pct"])


def test_holding_window_gaps_match_single_position_reconciliation(result2, cfg):
    _, res = result2
    h = 40
    g = eda.holding_window_gaps(res, cfg, horizon=h).set_index("ticker")
    tk = "SPY"
    close, div, adj = res.close[tk], res.dividends[tk], res.adj_close[tk]
    conv = res.quality.set_index("ticker").loc[tk, "adjustment_convention"]
    worst = 0.0
    for s in range(0, len(close) - h):
        r = rc.reconcile_position(close, div, adj, 1.0, close.index[s], close.index[s + h], convention=conv)
        worst = max(worst, abs(r.cash_vs_tr_bps))
    assert g.loc[tk, "max_abs_convention_gap_bps"] == pytest.approx(worst, rel=1e-9)
    assert g.loc[tk, "max_abs_data_gap_bps"] < 1e-6
    assert g.loc[tk, "n_windows"] == len(close) - h


def test_largest_moves_and_counters(result2, cfg):
    _, res = result2
    m = eda.largest_moves_table(res, n=5)
    assert len(m) == 5 and m["log_return"].abs().is_monotonic_decreasing
    c = eda.quality_counters(res).set_index("check")
    assert c.loc["nonpositive_price_rows", "total"] == 0 and c.loc["n_split_events", "total"] == 2
    assert c.loc["n_dividend_events", "total"] == 3
