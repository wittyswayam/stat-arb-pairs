"""Offline tests for the raw download module (network replaced by a fake fetcher)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from statarb.config import load_config
from statarb.data import download as dl


@pytest.fixture()
def cfg():
    return load_config()


def make_frame(n=10, tz=True, drop=None, dup=False):
    idx = pd.bdate_range("2020-01-02", periods=n)
    if tz:
        idx = idx.tz_localize("America/New_York")
    px = 100 + np.arange(n, dtype=float)
    df = pd.DataFrame({
        "Open": px, "High": px + 1, "Low": px - 1, "Close": px, "Adj Close": px * 0.98,
        "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)
    df.iloc[3, df.columns.get_loc("Dividends")] = 0.5
    df.iloc[5, df.columns.get_loc("Stock Splits")] = 2.0
    if dup:
        df = pd.concat([df, df.iloc[[0]]])
    if drop:
        df = df.drop(columns=drop)
    return df


def fake_fetcher(calls):
    def f(ticker, start, end_excl):
        calls.append((ticker, start, end_excl))
        return make_frame()
    return f


def no_sleep(_):
    return None


# ---------- helpers ----------
def test_filenames_are_windows_safe():
    assert dl.ticker_to_filename("SPY") == "SPY.csv"
    assert dl.ticker_to_filename("^VIX") == "_VIX.csv"
    assert dl.ticker_to_filename("BRK-B") == "BRK-B.csv"
    assert dl.ticker_to_filename("CON") == "_CON.csv"
    assert dl.ticker_to_filename("aux") == "_aux.csv"
    assert not any(ch in dl.ticker_to_filename("A:B*C?") for ch in ':*?')


def test_end_date_is_made_inclusive():
    assert dl.end_exclusive("2025-12-31") == "2026-01-01"


def test_standardise_strips_timezone_and_keeps_values():
    raw = make_frame()
    out = dl.standardise_raw_frame(raw, ["Open", "High", "Low", "Close", "Adj Close",
                                          "Volume", "Dividends", "Stock Splits"])
    assert out.index.tz is None and out.index.name == "Date"
    assert out["Close"].tolist() == raw["Close"].tolist()
    assert out["Adj Close"].tolist() == raw["Adj Close"].tolist()


def test_standardise_rejects_empty_missing_and_duplicate():
    cols = ["Close", "Adj Close"]
    with pytest.raises(dl.DownloadError, match="no rows"):
        dl.standardise_raw_frame(pd.DataFrame(), cols)
    with pytest.raises(dl.DownloadError, match="required columns"):
        dl.standardise_raw_frame(make_frame(drop=["Adj Close"]), cols)
    with pytest.raises(dl.DownloadError, match="duplicate"):
        dl.standardise_raw_frame(make_frame(dup=True), cols)


def test_fingerprint_changes_with_universe_and_dates(cfg):
    base = dl.config_fingerprint(cfg)
    assert base == dl.config_fingerprint(copy.deepcopy(cfg))
    changed = copy.deepcopy(cfg)
    changed["data"]["end_date"] = "2025-06-30"
    assert dl.config_fingerprint(changed) != base
    changed = copy.deepcopy(cfg)
    changed["universe"]["groups"]["payments"].append("AXP")
    assert dl.config_fingerprint(changed) != base


def test_all_tickers_includes_benchmarks_without_duplicates(cfg):
    tickers = dl._all_tickers(cfg)
    assert "^VIX" in tickers and "SPY" in tickers
    assert len(tickers) == len(set(tickers))


# ---------- download_all ----------
def test_download_writes_files_and_manifest(cfg, tmp_path):
    calls = []
    m = dl.download_all(cfg, tmp_path, tickers=["SPY", "^VIX"], fetcher=fake_fetcher(calls), sleep=no_sleep)
    out = tmp_path / "data" / "raw" / "yahoo"
    assert (out / "SPY.csv").exists() and (out / "_VIX.csv").exists()
    assert m["n_failed"] == 0 and m["n_tickers"] == 2
    assert calls[0][1:] == ("2009-01-01", "2026-01-01")
    disk = json.loads((out / "manifest.json").read_text())
    rec = {t["ticker"]: t for t in disk["tickers"]}["SPY"]
    assert rec["rows"] == 10 and rec["n_dividend_events"] == 1 and rec["n_split_events"] == 1
    assert rec["sha256"] == dl.sha256_file(out / "SPY.csv")
    assert disk["config_fingerprint"] == dl.config_fingerprint(cfg)
    assert not list(out.glob("*.part"))


def test_saved_csv_round_trips_unmodified(cfg, tmp_path):
    dl.download_all(cfg, tmp_path, tickers=["SPY"], fetcher=fake_fetcher([]), sleep=no_sleep)
    back = pd.read_csv(tmp_path / "data/raw/yahoo/SPY.csv", index_col="Date", parse_dates=True)
    src = make_frame(tz=False)
    pd.testing.assert_series_equal(back["Close"], src["Close"], check_freq=False, check_names=False)
    pd.testing.assert_series_equal(back["Adj Close"], src["Adj Close"], check_freq=False, check_names=False)


def test_existing_files_are_kept_unless_forced(cfg, tmp_path):
    calls = []
    dl.download_all(cfg, tmp_path, tickers=["SPY"], fetcher=fake_fetcher(calls), sleep=no_sleep)
    m = dl.download_all(cfg, tmp_path, tickers=["SPY"], fetcher=fake_fetcher(calls), sleep=no_sleep)
    assert len(calls) == 1 and m["tickers"][0]["status"] == "existing"
    dl.download_all(cfg, tmp_path, tickers=["SPY"], force=True, fetcher=fake_fetcher(calls), sleep=no_sleep)
    assert len(calls) == 2


def test_failure_is_recorded_and_does_not_abort_run(cfg, tmp_path):
    def flaky(ticker, start, end_excl):
        if ticker == "BAD":
            raise ConnectionError("boom")
        return make_frame()
    m = dl.download_all(cfg, tmp_path, tickers=["BAD", "SPY"], fetcher=flaky, sleep=no_sleep)
    status = {t["ticker"]: t["status"] for t in m["tickers"]}
    assert status == {"BAD": "failed", "SPY": "downloaded"}
    assert m["n_failed"] == 1
    assert not (tmp_path / "data/raw/yahoo/BAD.csv").exists()


def test_retries_then_succeeds(cfg, tmp_path):
    attempts = {"n": 0}
    waits = []
    def flaky(ticker, start, end_excl):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TimeoutError("slow")
        return make_frame()
    m = dl.download_all(cfg, tmp_path, tickers=["SPY"], fetcher=flaky, sleep=waits.append)
    assert m["n_failed"] == 0 and attempts["n"] == 3
    assert waits[:2] == [2.0, 4.0]  # exponential backoff


def test_empty_source_response_is_a_failure(cfg, tmp_path):
    m = dl.download_all(cfg, tmp_path, tickers=["SPY"], fetcher=lambda *a: pd.DataFrame(), sleep=no_sleep)
    assert m["tickers"][0]["status"] == "failed"
