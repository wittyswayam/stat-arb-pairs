"""Raw price download from Yahoo Finance.

Design goals
------------
* Raw means raw: values are stored exactly as the source returns them
  (Close = split-adjusted, Adj Close = split+dividend-adjusted, plus Dividends
  and Stock Splits). The only transformation is writing the index as a plain
  ``YYYY-MM-DD`` date.
* Reproducible: a ``manifest.json`` records the download time, library
  versions, a hash of the data configuration and, per ticker, the row count,
  date range and SHA-256 of the saved file.
* Resumable: existing files are kept unless ``force`` is set, so an interrupted
  run can simply be re-executed.
* Testable offline: the network call lives in one injectable ``fetcher``.
* Windows-safe: file names avoid reserved characters and device names.

Cleaning, alignment and validation are Phase 2 and are NOT done here.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from statarb.config import get_universe_tickers
from statarb.logging_utils import get_logger

log = get_logger("data.download")

Fetcher = Callable[[str, str, str], pd.DataFrame]
MANIFEST_NAME = "manifest.json"
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}
REQUIRED_COLUMNS = ("Close", "Adj Close")


class DownloadError(RuntimeError):
    """Raised when a ticker cannot be downloaded or fails basic sanity checks."""


@dataclass
class TickerRecord:
    ticker: str
    status: str                     # downloaded | existing | failed
    file: str | None = None
    rows: int = 0
    first_date: str | None = None
    last_date: str | None = None
    sha256: str | None = None
    n_dividend_events: int = 0
    n_split_events: int = 0
    missing_columns: list[str] = field(default_factory=list)
    error: str | None = None


def ticker_to_filename(ticker: str) -> str:
    """Filesystem-safe CSV name. '^VIX' -> '_VIX.csv'; Windows device names are prefixed."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", ticker.replace("^", "_"))
    if safe.upper() in _WINDOWS_RESERVED:
        safe = "_" + safe
    return f"{safe}.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Hash of everything that determines WHAT gets downloaded."""
    payload = {
        "data": {k: cfg["data"][k] for k in ("primary_source", "start_date", "end_date",
                                              "frequency", "download", "raw_columns")},
        "universe": cfg["universe"],
        "benchmarks": cfg["benchmarks"],
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def end_exclusive(end_date: str) -> str:
    """Yahoo's `end` is exclusive, so add one day to include the configured end date."""
    return (pd.Timestamp(end_date) + timedelta(days=1)).strftime("%Y-%m-%d")


def yfinance_fetcher(ticker: str, start: str, end_excl: str) -> pd.DataFrame:
    """Download one ticker with auto_adjust=False and actions=True (needs yfinance)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise DownloadError(
            "yfinance is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return yf.Ticker(ticker).history(
        start=start, end=end_excl, interval="1d", auto_adjust=False, actions=True
    )


def standardise_raw_frame(df: pd.DataFrame, raw_columns: list[str]) -> pd.DataFrame:
    """Validate a fetched frame and make its index a plain, unique, sorted date.

    No price values are altered.
    """
    if df is None or df.empty:
        raise DownloadError("source returned no rows")
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise DownloadError(f"required columns missing: {missing_required}")

    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    if out.index.has_duplicates:
        raise DownloadError("duplicate dates in source data")
    out = out.sort_index()
    keep = [c for c in raw_columns if c in out.columns]
    return out[keep]


def _record_from_file(ticker: str, path: Path, status: str, raw_columns: list[str]) -> TickerRecord:
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    div = int((df["Dividends"] > 0).sum()) if "Dividends" in df.columns else 0
    spl = int((df["Stock Splits"] > 0).sum()) if "Stock Splits" in df.columns else 0
    return TickerRecord(
        ticker=ticker,
        status=status,
        file=path.name,
        rows=len(df),
        first_date=df.index.min().strftime("%Y-%m-%d"),
        last_date=df.index.max().strftime("%Y-%m-%d"),
        sha256=sha256_file(path),
        n_dividend_events=div,
        n_split_events=spl,
        missing_columns=[c for c in raw_columns if c not in df.columns],
    )


def _fetch_with_retries(fetcher: Fetcher, ticker: str, start: str, end_excl: str,
                        retries: int, backoff: float, sleep: Callable[[float], None]) -> pd.DataFrame:
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fetcher(ticker, start, end_excl)
        except Exception as exc:  # network and parsing errors vary by library version
            last = exc
            log.warning("%s: attempt %d/%d failed: %s", ticker, attempt, retries, exc)
            if attempt < retries:
                sleep(backoff * (2 ** (attempt - 1)))
    raise DownloadError(f"{ticker}: all {retries} attempts failed: {last}")


def download_all(
    cfg: dict[str, Any],
    project_root: str | Path,
    tickers: list[str] | None = None,
    force: bool = False,
    fetcher: Fetcher | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Download every universe ticker plus benchmarks into <raw_dir>/<raw_subdir>/.

    Returns the manifest dict (also written to disk). A failed ticker never
    aborts the run; it is recorded in the manifest and the caller decides.
    """
    fetch = fetcher or yfinance_fetcher
    data_cfg = cfg["data"]
    out_dir = Path(project_root) / cfg["paths"]["raw_dir"] / data_cfg["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = tickers or _all_tickers(cfg)
    start, end_excl = data_cfg["start_date"], end_exclusive(data_cfg["end_date"])
    dl = data_cfg["download"]
    raw_columns = list(data_cfg["raw_columns"])
    records: list[TickerRecord] = []

    log.info("Downloading %d tickers to %s (%s to %s)", len(wanted), out_dir, start, data_cfg["end_date"])
    for i, ticker in enumerate(wanted, start=1):
        path = out_dir / ticker_to_filename(ticker)
        try:
            if path.exists() and not force:
                rec = _record_from_file(ticker, path, "existing", raw_columns)
                log.info("[%d/%d] %s: kept existing file (%d rows)", i, len(wanted), ticker, rec.rows)
            else:
                frame = _fetch_with_retries(fetch, ticker, start, end_excl,
                                            dl["max_retries"], dl["retry_backoff_seconds"], sleep)
                frame = standardise_raw_frame(frame, raw_columns)
                tmp = path.with_suffix(".csv.part")
                frame.to_csv(tmp, date_format="%Y-%m-%d")
                os.replace(tmp, path)  # atomic: never leave a half-written CSV
                rec = _record_from_file(ticker, path, "downloaded", raw_columns)
                log.info("[%d/%d] %s: %d rows %s..%s", i, len(wanted), ticker, rec.rows,
                         rec.first_date, rec.last_date)
                if i < len(wanted):
                    sleep(dl["pause_between_tickers_seconds"])
        except Exception as exc:
            log.error("[%d/%d] %s: FAILED: %s", i, len(wanted), ticker, exc)
            rec = TickerRecord(ticker=ticker, status="failed", error=str(exc))
        records.append(rec)

    manifest = _build_manifest(cfg, records)
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    failed = [r.ticker for r in records if r.status == "failed"]
    log.info("Done: %d ok, %d failed %s", len(records) - len(failed), len(failed), failed or "")
    return manifest


def _all_tickers(cfg: dict[str, Any]) -> list[str]:
    extra = [cfg["benchmarks"]["equity"], cfg["benchmarks"]["volatility"]]
    seen = dict.fromkeys(get_universe_tickers(cfg) + extra)
    return list(seen)


def _lib_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _build_manifest(cfg: dict[str, Any], records: list[TickerRecord]) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": cfg["data"]["primary_source"],
        "start_date": cfg["data"]["start_date"],
        "end_date": cfg["data"]["end_date"],
        "config_fingerprint": config_fingerprint(cfg),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": _lib_version("pandas"),
            "numpy": _lib_version("numpy"),
            "yfinance": _lib_version("yfinance"),
        },
        "n_tickers": len(records),
        "n_failed": sum(r.status == "failed" for r in records),
        "tickers": [asdict(r) for r in records],
    }
