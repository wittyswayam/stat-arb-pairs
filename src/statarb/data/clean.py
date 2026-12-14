"""Load, validate, clean and align raw price data (Phase 2).

Principles
----------
* Raw files are never modified.
* Nothing is invented. The only repair is forward-filling price gaps of at most
  ``max_ffill_days`` consecutive sessions INSIDE a ticker's observed span; every filled
  value is recorded in a boolean mask. Leading and trailing gaps stay missing. No
  dividend or split is ever created or moved.
* Quality problems are FLAGGED (kept in the data, listed in ``flagged``) unless they make
  the price series structurally unusable, in which case the ticker is EXCLUDED with a
  recorded reason. Every exclusion rule is a config value.
* The calendar is the set of dates on which the reference ticker (SPY) has a valid price
  (no exchange-calendar package is used). Dates other tickers have but the calendar lacks
  are dropped for them and counted, and suspicious calendar gaps are reported.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statarb.config import get_universe_tickers
from statarb.data import corporate_actions as ca
from statarb.data import dividend_units as du
from statarb.data import dividend_units_r2 as du2
from statarb.data import reconcile as rc
from statarb.data.download import MANIFEST_NAME, sha256_file, ticker_to_filename
from statarb.logging_utils import get_logger

log = get_logger("data.clean")

COLUMN_MAP = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
    "Volume": "volume", "Dividends": "dividends", "Stock Splits": "stock_splits",
}
NORMALISED = list(COLUMN_MAP.values())
EXCLUSION_REASONS = (
    "missing_raw_file", "no_valid_data", "insufficient_history", "too_many_missing",
    "gap_longer_than_ffill_limit", "split_adjustment_inconsistent", "structural_price_inconsistency",
    "dividend_units_unreconstructable",
)


def _is_r2(classifier_revision: str) -> bool:
    """``r1`` (default, frozen historical classifier) or ``r2`` (same-day split/dividend observations excluded)."""
    if classifier_revision not in ("r1", "r2"):
        raise ValueError(f"unknown classifier_revision {classifier_revision!r}; expected 'r1' or 'r2'")
    return classifier_revision == "r2"


class DataError(RuntimeError):
    """Raised when raw data cannot be loaded or trusted."""


# ---------------------------------------------------------------------------
# Loading and integrity
# ---------------------------------------------------------------------------
def raw_dir_for(cfg: dict[str, Any], project_root: str | Path) -> Path:
    return Path(project_root) / cfg["paths"]["raw_dir"] / cfg["data"]["raw_subdir"]


def load_raw_frame(path: str | Path) -> pd.DataFrame:
    """Read one raw CSV and normalise column names. Prices are not altered."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = df.rename(columns=COLUMN_MAP)
    missing_required = [c for c in ("close", "adj_close") if c not in df.columns]
    if missing_required:
        raise DataError(f"{Path(path).name}: required columns missing: {missing_required}")
    if df.index.has_duplicates:
        raise DataError(f"{Path(path).name}: duplicate dates")
    for col in NORMALISED:
        if col not in df.columns:
            df[col] = np.nan
    df = df[NORMALISED].apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


def load_raw_manifest(raw_dir: Path) -> dict[str, Any]:
    path = raw_dir / MANIFEST_NAME
    if not path.is_file():
        raise DataError(f"No manifest at {path}. Run scripts/download_data.py first (and copy "
                        f"manifest.json together with the CSV files).")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_raw_integrity(raw_dir: Path) -> pd.DataFrame:
    """Compare every file's SHA-256 with the manifest. Returns one row per manifest ticker."""
    manifest = load_raw_manifest(raw_dir)
    rows = []
    for rec in manifest["tickers"]:
        t = rec["ticker"]
        if rec["status"] == "failed":
            rows.append({"ticker": t, "status": "failed_download", "file_exists": False, "hash_ok": False})
            continue
        f = raw_dir / ticker_to_filename(t)
        exists = f.is_file()
        rows.append({"ticker": t, "status": rec["status"], "file_exists": exists,
                     "hash_ok": bool(exists and sha256_file(f) == rec["sha256"])})
    return pd.DataFrame(rows)


def load_raw_panel(raw_dir: Path, tickers: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    panel: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for t in tickers:
        f = raw_dir / ticker_to_filename(t)
        if not f.is_file():
            missing.append(t)
            continue
        panel[t] = load_raw_frame(f)
    return panel, missing


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def build_calendar(raw: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> tuple[pd.DatetimeIndex, dict[str, Any]]:
    """Calendar = dates with a valid reference-ticker price, within the configured range."""
    d = cfg["data"]
    ref = d["calendar_reference"]
    if ref not in raw:
        raise DataError(f"Calendar reference ticker {ref} has no raw data; cannot build calendar")
    start, end = pd.Timestamp(d["start_date"]), pd.Timestamp(d["end_date"])
    df = raw[ref]
    valid = (df["close"] > 0) & (df["adj_close"] > 0)
    cal = df.index[valid & (df.index >= start) & (df.index <= end)]
    if len(cal) == 0:
        raise DataError(f"{ref} has no valid prices in {start.date()}..{end.date()}")
    cal = pd.DatetimeIndex(cal).sort_values()

    # dates (not in calendar) where at least half of the other tickers have a valid price
    others = [t for t in raw if t != ref]
    suspects: list[str] = []
    if others:
        counts = pd.Series(0, index=pd.DatetimeIndex([]), dtype=int)
        for t in others:
            f = raw[t]
            ok = f.index[(f["close"] > 0) & (f.index >= start) & (f.index <= end)]
            counts = counts.add(pd.Series(1, index=ok), fill_value=0)
        extra = counts[~counts.index.isin(cal)]
        suspects = [str(x.date()) for x in extra[extra >= 0.5 * len(others)].index]

    info = {
        "reference": ref, "start": str(cal[0].date()), "end": str(cal[-1].date()), "n_days": int(len(cal)),
        "weekend_dates": int((cal.dayofweek >= 5).sum()),
        "dates_missing_from_reference_but_in_most_tickers": suspects,
    }
    return cal, info


# ---------------------------------------------------------------------------
# Per-ticker processing
# ---------------------------------------------------------------------------
@dataclass
class TickerResult:
    ticker: str
    report: dict[str, Any]
    flagged: pd.DataFrame
    cleaned: pd.DataFrame | None        # on the calendar; None when excluded
    filled: pd.Series | None
    exclusion_reasons: list[str] = field(default_factory=list)
    events: pd.DataFrame | None = None          # classified Stock Splits entries (split vs spin-off-like)
    scale_check: pd.DataFrame | None = None     # dividend unit-consistency test per segment
    traded: pd.DataFrame | None = None          # reconstructed traded close + reliability (included only)


def _max_run(mask: pd.Series) -> int:
    """Longest run of consecutive True values."""
    if not mask.any():
        return 0
    grp = (mask != mask.shift()).cumsum()
    return int(mask.groupby(grp).sum().max())


def _flag_rows(ticker: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ticker", "date", "kind", "value", "detail"])


def process_ticker(ticker: str, df: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: dict[str, Any],
                   classifier_revision: str = "r1") -> TickerResult:
    d, q, pm = cfg["data"], cfg["data"]["quality"], cfg["price_methodology"]
    start, end = pd.Timestamp(d["start_date"]), pd.Timestamp(d["end_date"])
    rep: dict[str, Any] = {"ticker": ticker}
    flags: list[dict[str, Any]] = []

    df = df.loc[(df.index >= start) & (df.index <= end)]
    rep["raw_rows"] = int(len(df))
    outside = df.index.difference(calendar)
    rep["rows_outside_calendar"] = int(len(outside))
    ev_out = df.loc[outside]
    rep["events_outside_calendar"] = int(((ev_out["dividends"].fillna(0) > 0)
                                          | (ev_out["stock_splits"].fillna(0) > 0)).sum())

    rep["nonpositive_price_rows"] = int(((df["close"] <= 0) | (df["adj_close"] <= 0)).sum())
    valid_raw = (df["close"] > 0) & (df["adj_close"] > 0)
    aligned = df.reindex(calendar)
    valid = valid_raw.reindex(calendar).fillna(False).astype(bool)
    close = aligned["close"].where(valid)
    adj = aligned["adj_close"].where(valid)
    div = aligned["dividends"].fillna(0.0)
    spl = aligned["stock_splits"].fillna(0.0)

    n_cal, n_valid = len(calendar), int(valid.sum())
    rep.update(calendar_days=n_cal, valid_days=n_valid, history_fraction=n_valid / n_cal)
    if n_valid == 0:
        rep.update(first_valid=None, last_valid=None, internal_missing_days=0, internal_missing_fraction=np.nan,
                   max_gap_run=0, filled_days=0)
        return TickerResult(ticker, rep, _flag_rows(ticker, flags), None, None, ["no_valid_data"])

    first, last = valid.idxmax(), valid[::-1].idxmax()
    in_span = (calendar >= first) & (calendar <= last)
    span_missing = (~valid) & in_span
    rep.update(
        first_valid=str(first.date()), last_valid=str(last.date()),
        internal_missing_days=int(span_missing.sum()),
        internal_missing_fraction=float(span_missing.sum() / in_span.sum()),
        max_gap_run=_max_run(pd.Series(span_missing, index=calendar)),
    )

    # --- exclusion rules driven by completeness ---------------------------------------
    reasons: list[str] = []
    if rep["history_fraction"] < d["min_history_fraction"]:
        reasons.append("insufficient_history")
    if rep["internal_missing_fraction"] > d["max_missing_fraction"]:
        reasons.append("too_many_missing")
    if rep["max_gap_run"] > d["max_ffill_days"]:
        reasons.append("gap_longer_than_ffill_limit")

    # --- flags on valid, unfilled observations ----------------------------------------
    vol = aligned["volume"]
    rep["zero_volume_days"] = int(((vol == 0) & valid).sum()) if vol.notna().any() else 0
    hi, lo = aligned["high"], aligned["low"]
    if hi.notna().any() and lo.notna().any():
        tol = q["ohlc_tolerance"]
        bad_ohlc = valid & ((hi < lo) | (close > hi * (1 + tol)) | (close < lo * (1 - tol)))
        rep["ohlc_inconsistent_days"] = int(bad_ohlc.sum())
        for dt in calendar[bad_ohlc.to_numpy()][:50]:
            flags.append(dict(ticker=ticker, date=dt, kind="ohlc_inconsistent", value=float(close.loc[dt]),
                              detail="close outside [low, high] or high < low"))
    else:
        rep["ohlc_inconsistent_days"] = 0
    rep["max_stale_run"] = int(_max_run(close.diff().eq(0) & valid) + 1) if valid.any() else 0
    if rep["max_stale_run"] >= q["stale_price_run_days"]:
        flags.append(dict(ticker=ticker, date=pd.NaT, kind="stale_prices", value=rep["max_stale_run"],
                          detail="longest run of identical consecutive closes"))

    ret = np.log(adj / adj.shift(1))
    big = ret[ret.abs() > d["max_abs_daily_return"]]
    rep["large_return_days"] = int(len(big))
    for dt, r in big.items():
        ctx = ("declared_split" if spl.loc[dt] > 0 else "dividend" if div.loc[dt] > 0 else "unexplained")
        flags.append(dict(ticker=ticker, date=dt, kind="large_return", value=float(r), detail=ctx))

    # --- price-methodology checks (Close vs Adj Close vs Dividends vs Splits) ---------
    rep["n_dividend_events"] = int((div > 0).sum())
    rep["n_split_events"] = int(((spl > 0) & (spl != 1.0)).sum())
    fit = rc.fit_adjustment_convention(close, div, adj)
    conv = fit["preferred"] if pm["adjustment_convention"] == "auto" else pm["adjustment_convention"]
    rep.update(adjustment_convention=conv, rms_bps_prev_close=fit["rms_bps_prev_close"],
               rms_bps_ex_close=fit["rms_bps_ex_close"])

    resid = rc.reconciliation_residual(close, div, adj, conv).dropna()
    rep["max_abs_residual_bps"] = float(resid.abs().max() * 1e4) if len(resid) else 0.0
    rep["cumulative_gap_bps"] = rc.cumulative_gap_bps(resid)
    breaks = rc.classify_residual_breaks(close, div, spl, adj, q["adjustment_tolerance_bps"], conv)
    rep["adjustment_breaks"] = int(len(breaks))
    for _, b in breaks.iterrows():
        flags.append(dict(ticker=ticker, date=b["date"], kind=f"adjustment_break_{b['kind']}",
                          value=float(b["residual_bps"]), detail="Adj Close vs Close+Dividends residual (bps)"))
    if rep["max_abs_residual_bps"] > q["structural_residual_bps"]:
        reasons.append("structural_price_inconsistency")

    splits = rc.check_splits(close, spl, q["split_ratio_tolerance"], q["undeclared_split_min_abs_return"],
                             q["undeclared_split_tolerance"])
    rep["split_findings"] = int(len(splits))
    for _, s in splits.iterrows():
        flags.append(dict(ticker=ticker, date=s["date"], kind=s["kind"], value=float(s["close_ratio"]),
                          detail=f"split ratio {s['split_ratio']}"))
    if splits["kind"].isin(["declared_split_not_adjusted", "declared_split_double_adjusted"]).any():
        reasons.append("split_adjustment_inconsistent")

    # --- corporate actions: split vs spin-off-like, dividend units ---------------------
    cacfg = cfg["corporate_actions"]
    events = ca.classify_events(spl, cacfg["integer_ratio_tolerance"])
    r2 = _is_r2(classifier_revision)
    scale = ca.dividend_scale_check(div, spl, cacfg["dividend_scale_min_dividends"], exclude_same_day=r2)
    if r2:
        sd = ca.same_day_dividend_dates(div, spl)
        rep["same_day_dividends_excluded"] = int(len(sd))
        rep["same_day_dividends_excluded_detail"] = ";".join(
            f"{pd.Timestamp(d).date()}:dividend={float(div.loc[d]):.6g}:split_ratio={float(spl.loc[d]):.6g}" for d in sd)
    verdict = ca.dividend_scale_summary(scale)
    n_spin = int((events["kind"] == ca.SPINOFF).sum())
    rep.update(n_genuine_splits=int((events["kind"] == ca.GENUINE).sum()), n_spinoff_like=n_spin,
               spinoff_affected=bool(n_spin), dividend_scale_verdict=verdict)
    for _, e in events[events["kind"] == ca.SPINOFF].iterrows():
        flags.append(dict(ticker=ticker, date=e["date"], kind="spinoff_like_event", value=float(e["ratio"]),
                          detail=f"factor {e['ratio']}; distributed value fraction {e['value_fraction']:.3f}; "
                                 "not a stock split: spun-off security not in data"))
    justified = ca.rebuild_justified(scale)
    status = ca.dividend_units_status(rep["n_split_events"], verdict, justified)
    rep["dividend_units_status"] = status
    rep["signal_source"] = "yahoo_adj_close"
    if status in ("unscaled_rebuilt", "unscaled_unreconstructable"):
        bad = scale[scale["verdict"] == "unscaled_inconsistent"]
        flags.append(dict(ticker=ticker, date=bad["segment_start"].iloc[0], kind="dividend_units_inconsistent",
                          value=float(bad["factor"].iloc[0]),
                          detail="Dividends are unscaled while Close is back-adjusted; Yahoo Adj Close overstates "
                                 "total return before the last event"))
    if status == "unscaled_rebuilt" and cacfg["dividend_inconsistency_action"] == "rebuild_separate":
        rep["signal_source"] = "rebuilt_from_close_and_rescaled_dividends"
    elif status == "unscaled_unreconstructable":
        reasons.append("dividend_units_unreconstructable")
    if status == "unverified":
        flags.append(dict(ticker=ticker, date=pd.NaT, kind="dividend_units_unverified", value=np.nan,
                          detail="dividend-unit test indeterminate: NOT verified consistent with Close; "
                                 "Yahoo Adj Close used as is"))

    prev = close.shift(1)
    yld = (div / prev).where(div > 0)
    big_div = yld[yld > q["special_dividend_yield_flag"]]
    rep["large_dividend_events"] = int(len(big_div))
    for dt, y in big_div.items():
        flags.append(dict(ticker=ticker, date=dt, kind="large_dividend", value=float(y),
                          detail="dividend / previous close"))

    # --- fill (only when kept): short internal gaps, recorded in a mask -----------------
    if reasons:
        rep["filled_days"] = 0
        return TickerResult(ticker, rep, _flag_rows(ticker, flags), None, None, reasons, events, scale)

    close_f = close.ffill(limit=d["max_ffill_days"])
    adj_f = adj.ffill(limit=d["max_ffill_days"])
    after_last = calendar > last
    close_f[after_last] = np.nan
    adj_f[after_last] = np.nan
    filled = close.isna() & close_f.notna()
    rep["filled_days"] = int(filled.sum())
    volume = aligned["volume"].fillna(0.0).where(~filled, 0.0)
    signal = adj_f
    if rep["signal_source"] != "yahoo_adj_close":
        signal = ca.rebuilt_adj_close(close_f, div, spl, scale_dividends=True)
    cleaned = pd.DataFrame({"close": close_f, "adj_close": adj_f, "signal_adj_close": signal, "volume": volume,
                            "dividends": div, "stock_splits": spl}, index=calendar)
    traded = ca.reconstruct_traded_close(close_f, spl, events)
    return TickerResult(ticker, rep, _flag_rows(ticker, flags), cleaned, filled, [], events, scale, traded)


def process_context_series(ticker: str, df: pd.DataFrame, calendar: pd.DatetimeIndex,
                           cfg: dict[str, Any]) -> tuple[pd.Series, dict[str, Any]]:
    """Context series that is never traded (^VIX): close only, same fill rule, no price-methodology checks."""
    d = cfg["data"]
    start, end = pd.Timestamp(d["start_date"]), pd.Timestamp(d["end_date"])
    df = df.loc[(df.index >= start) & (df.index <= end)]
    s = df["close"].where(df["close"] > 0).reindex(calendar)
    n_valid = int(s.notna().sum())
    first, last = (s.first_valid_index(), s.last_valid_index())
    filled = s.ffill(limit=d["max_ffill_days"])
    if last is not None:
        filled[calendar > last] = np.nan
    rep = {"ticker": ticker, "role": "context_series", "valid_days": n_valid,
           "history_fraction": n_valid / len(calendar),
           "first_valid": str(first.date()) if first is not None else None,
           "last_valid": str(last.date()) if last is not None else None,
           "filled_days": int((s.isna() & filled.notna()).sum())}
    return filled.rename(ticker), rep


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
@dataclass
class CleanResult:
    calendar: pd.DatetimeIndex
    calendar_info: dict[str, Any]
    adj_close: pd.DataFrame
    close: pd.DataFrame
    dividends: pd.DataFrame
    splits: pd.DataFrame
    volume: pd.DataFrame
    filled_mask: pd.DataFrame
    context: pd.DataFrame
    quality: pd.DataFrame
    flagged: pd.DataFrame
    exclusions: pd.DataFrame
    context_quality: pd.DataFrame
    corporate_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    dividend_scale: pd.DataFrame = field(default_factory=pd.DataFrame)
    traded_close: pd.DataFrame = field(default_factory=pd.DataFrame)
    traded_reliability: pd.DataFrame = field(default_factory=pd.DataFrame)
    traded_rel_error: pd.DataFrame = field(default_factory=pd.DataFrame)
    signal_adj_close: pd.DataFrame = field(default_factory=pd.DataFrame)
    dividend_assessment: pd.DataFrame = field(default_factory=pd.DataFrame)
    evidence_accounting: pd.DataFrame = field(default_factory=pd.DataFrame)   # r2 only (empty under r1)
    classifier_revision: str = "r1"

    @property
    def included(self) -> list[str]:
        return list(self.adj_close.columns)


def _strict_dividend_assessment(results: dict[str, TickerResult], universe: list[str], cfg: dict[str, Any],
                                classifier_revision: str = "r1", accounting_out: list | None = None) -> pd.DataFrame:
    """Stricter dividend-unit classification for every kept ticker with Stock Splits entries.

    Records ``dividend_units_assessment`` in each report; a ticker rebuilt by the first pass but found
    inconsistent here is excluded (the approved rule: no rebuild without unanimous evidence); a ticker the strict
    assessment classifies as verified unscaled and reconstructable is rebuilt separately like T. Yahoo data are
    never modified.
    """
    params = du.assess_params(cfg)
    assess, n_adj = ((du2.assess_ticker, du2.n_dividends_in_adjusted_history) if _is_r2(classifier_revision)
                     else (du.assess_ticker, du.n_dividends_in_adjusted_history))
    ref = cfg["data"]["calendar_reference"]
    market = results[ref].cleaned["close"] if ref in results and results[ref].cleaned is not None else None
    action = cfg["corporate_actions"]["dividend_inconsistency_action"]
    parts = []
    for t in universe:
        r = results.get(t)
        if r is None or r.cleaned is None:
            continue
        c = r.cleaned
        n_ev = r.report.get("n_split_events", 0)
        seg = assess(t, c["close"], c["dividends"], c["stock_splits"], None if t == ref else market, params)
        n_div = n_adj(c["dividends"], c["stock_splits"])
        cls = du.classify_ticker(list(seg["segment_call"]), n_ev, n_div)
        r.report["dividend_units_assessment"] = cls
        if _is_r2(classifier_revision):
            _record_r2_audit(t, r, c, seg, cls, n_ev, n_div, params, accounting_out)
        if len(seg):
            parts.append(seg)
        extra = []
        if cls == du.UNVERIFIED:
            extra.append(("dividend_units_strict_unverified", "stricter assessment: insufficient evidence; NOT verified, Yahoo Adj Close used as is"))
        elif cls == du.INCONSISTENT:
            extra.append(("dividend_units_strict_inconsistent", "stricter assessment: contradictory evidence; unreconstructable, flagged (not excluded)"))
        for kind, detail in extra:
            r.flagged = pd.concat([r.flagged, _flag_rows(t, [dict(ticker=t, date=pd.NaT, kind=kind, value=np.nan, detail=detail)])],
                                  ignore_index=True)
        first = r.report.get("dividend_units_status")
        if first == "unscaled_rebuilt" and cls == du.INCONSISTENT:
            r.exclusion_reasons = ["dividend_units_unreconstructable"]
            r.cleaned = None
            r.filled = None
            r.traded = None
            continue
        if cls == du.VERIFIED_UNSCALED and r.report.get("signal_source") == "yahoo_adj_close" and action == "rebuild_separate":
            c["signal_adj_close"] = ca.rebuilt_adj_close(c["close"], c["dividends"], c["stock_splits"], scale_dividends=True)
            r.report["signal_source"] = "rebuilt_from_close_and_rescaled_dividends"
    return pd.concat(parts, ignore_index=True)[du.SEGMENT_COLUMNS] if parts else pd.DataFrame(columns=du.SEGMENT_COLUMNS)


def _record_r2_audit(t: str, r: TickerResult, c: pd.DataFrame, seg: pd.DataFrame, cls: str, n_ev: int, n_div: int,
                     params: dict[str, Any], accounting_out: list | None) -> None:
    """r2 only: per-observation / per-segment evidence accounting and the classification reason (nothing changes for r1)."""
    acc = du2.evidence_accounting(t, c["dividends"], c["stock_splits"], params)
    n_insuff = int((acc["status"] == "insufficient_evidence").sum()) if len(acc) else 0
    cls2, reason = du2.classification_reason(list(seg["segment_call"]), n_ev, n_div, n_insuff)
    assert cls2 == cls                                   # r2 reasons never alter the r1 class
    ex = du2.excluded_same_day(c["dividends"], c["stock_splits"])
    r.report["dividend_units_assessment_reason"] = reason
    r.report["n_insufficient_segments"] = n_insuff
    r.report["same_day_dividends_excluded"] = int(len(ex))
    r.report["same_day_dividends_excluded_detail"] = ";".join(
        f"{pd.Timestamp(d).date()}:dividend={a:.6g}:split_ratio={k:.6g}" for d, a, k in zip(ex["date"], ex["dividend"], ex["split_ratio"]))
    if accounting_out is not None and len(acc):
        accounting_out.append(acc)
    rows = [dict(ticker=t, date=pd.Timestamp(d), kind="same_day_dividend_excluded", value=float(a),
                 detail=f"dividend on the exact split date (ratio {k:.6g}); unit ambiguous; excluded from classification evidence")
            for d, a, k in zip(ex["date"], ex["dividend"], ex["split_ratio"])]
    frac = du2.unresolved_ratio_events(c["stock_splits"], params["integer_ratio_tolerance"])
    r.report["unresolved_fractional_ratio_events"] = ";".join(f"{pd.Timestamp(d).date()}:ratio={k:.6g}" for d, k in zip(frac["date"], frac["ratio"]))
    for d, k in zip(frac["date"], frac["ratio"]):
        rows.append(dict(ticker=t, date=pd.Timestamp(d), kind="fractional_ratio_event_unresolved", value=float(k),
                         detail=f"ratio {k:.6g} is labelled spin-off-like by the frozen rule; a genuine fractional split cannot be "
                                "distinguished without an explicit override or independent evidence (not reclassified)"))
    if accounting_out is not None and len(frac):
        accounting_out.append(pd.DataFrame({"ticker": t, "kind": "event", "date_or_segment_start": frac["date"], "segment_end": pd.NaT,
                                            "factor": frac["ratio"], "n_dividends": 0, "n_excluded_same_day": 0,
                                            "status": "fractional_ratio_unresolved", "detail": frac["resolution"]},
                                           columns=du2.ACCOUNTING_COLUMNS))
    if n_insuff:
        rows.append(dict(ticker=t, date=pd.NaT, kind="dividend_units_insufficient_segments", value=float(n_insuff),
                         detail=f"{n_insuff} segment(s) below min_dividends skipped (not evidence); reason: {reason}"))
    if rows:
        r.flagged = pd.concat([r.flagged, _flag_rows(t, rows)], ignore_index=True)


def _stack_events(results: dict[str, TickerResult], universe: list[str]) -> pd.DataFrame:
    parts = []
    for t in universe:
        r = results.get(t)
        if r is not None and r.events is not None and len(r.events):
            parts.append(r.events.assign(ticker=t, included=r.cleaned is not None))
    cols = ["ticker", "date", "ratio", "kind", "value_fraction", "factor_decimals", "factor_rel_error", "included"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def _stack_scale(results: dict[str, TickerResult], universe: list[str]) -> pd.DataFrame:
    parts = []
    for t in universe:
        r = results.get(t)
        if r is not None and r.scale_check is not None and len(r.scale_check):
            parts.append(r.scale_check.assign(ticker=t))
    cols = ["ticker", "segment_start", "segment_end", "factor", "n_dividends", "grid",
            "hit_scaled", "hit_unscaled", "verdict"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def clean_panel(raw: dict[str, pd.DataFrame], missing_files: list[str], cfg: dict[str, Any],
                classifier_revision: str = "r1") -> CleanResult:
    calendar, cal_info = build_calendar(raw, cfg)
    universe = get_universe_tickers(cfg)
    results: dict[str, TickerResult] = {}
    for t in universe:
        if t in raw:
            results[t] = process_ticker(t, raw[t], calendar, cfg, classifier_revision)

    acc_parts: list[pd.DataFrame] = []
    assessment = _strict_dividend_assessment(results, universe, cfg, classifier_revision, acc_parts)

    quality_rows, excl_rows, flagged_parts = [], [], []
    for t in universe:
        if t in missing_files or t not in raw:
            quality_rows.append({"ticker": t, "included": False})
            excl_rows.append({"ticker": t, "reasons": "missing_raw_file"})
            continue
        r = results[t]
        quality_rows.append({**r.report, "included": r.cleaned is not None})
        if r.cleaned is None:
            excl_rows.append({"ticker": t, "reasons": ";".join(r.exclusion_reasons)})
        if len(r.flagged):
            flagged_parts.append(r.flagged)

    kept = [t for t in universe if t in results and results[t].cleaned is not None]

    def wide(col: str) -> pd.DataFrame:
        return pd.DataFrame({t: results[t].cleaned[col] for t in kept}, index=calendar)

    ctx_cols, ctx_rows = {}, []
    vix = cfg["benchmarks"]["volatility"]
    if vix in raw:
        s, rep = process_context_series(vix, raw[vix], calendar, cfg)
        ctx_cols[vix] = s
        ctx_rows.append(rep)
    elif vix in missing_files or vix not in raw:
        ctx_rows.append({"ticker": vix, "role": "context_series", "valid_days": 0, "history_fraction": 0.0})

    flagged = (pd.concat(flagged_parts, ignore_index=True) if flagged_parts
               else _flag_rows("", []))
    result = CleanResult(
        calendar=calendar, calendar_info=cal_info,
        adj_close=wide("adj_close"), close=wide("close"), dividends=wide("dividends"),
        splits=wide("stock_splits"), volume=wide("volume"),
        filled_mask=pd.DataFrame({t: results[t].filled for t in kept}, index=calendar).astype(bool),
        context=pd.DataFrame(ctx_cols, index=calendar),
        quality=pd.DataFrame(quality_rows),
        flagged=flagged,
        exclusions=pd.DataFrame(excl_rows, columns=["ticker", "reasons"]),
        context_quality=pd.DataFrame(ctx_rows),
        corporate_events=_stack_events(results, universe),
        dividend_scale=_stack_scale(results, universe),
        traded_close=pd.DataFrame({t: results[t].traded["traded_close"] for t in kept}, index=calendar),
        traded_reliability=pd.DataFrame({t: results[t].traded["reliability"] for t in kept}, index=calendar),
        traded_rel_error=pd.DataFrame({t: results[t].traded["rel_error_bound"] for t in kept}, index=calendar),
        signal_adj_close=wide("signal_adj_close"),
        dividend_assessment=assessment,
        evidence_accounting=(pd.concat(acc_parts, ignore_index=True) if acc_parts else pd.DataFrame(columns=du2.ACCOUNTING_COLUMNS)),
        classifier_revision=classifier_revision,
    )
    log.info("Cleaned %d of %d universe tickers (%d excluded)", len(kept), len(universe), len(universe) - len(kept))
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
PROCESSED_FILES = {
    "adj_close": "prices_adj_close.csv", "close": "prices_close.csv", "dividends": "dividends.csv",
    "splits": "splits.csv", "volume": "volume.csv", "filled_mask": "filled_mask.csv",
    "context": "context_series.csv",
    "traded_close": "prices_traded_close_reconstructed.csv",
    "traded_reliability": "traded_close_reliability.csv",
    "traded_rel_error": "traded_close_rel_error_bound.csv",
    "signal_adj_close": "prices_signal_adj_close.csv",
}
TABLE_FILES = {"quality": "quality_by_ticker.csv", "flagged": "flagged_events.csv",
               "exclusions": "exclusions.csv", "context_quality": "context_quality.csv",
               "corporate_events": "corporate_events.csv", "dividend_scale": "dividend_scale_check.csv",
               "dividend_assessment": "dividend_units_assessment_segments.csv"}


def processing_fingerprint(cfg: dict[str, Any]) -> str:
    keys = ("start_date", "end_date", "min_history_fraction", "max_missing_fraction", "max_ffill_days",
            "max_abs_daily_return", "calendar", "calendar_reference", "quality")
    payload = {"data": {k: cfg["data"][k] for k in keys}, "price_methodology": cfg["price_methodology"], "corporate_actions": cfg["corporate_actions"],
               "universe": cfg["universe"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def save_processed(result: CleanResult, cfg: dict[str, Any], project_root: str | Path,
                   raw_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write processed wide tables, quality tables and a manifest. Raw data is untouched."""
    root = Path(project_root)
    out = root / cfg["paths"]["processed_dir"]
    tables = root / cfg["paths"]["tables_dir"]
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict[str, Any]] = {}
    for attr, name in PROCESSED_FILES.items():
        frame: pd.DataFrame = getattr(result, attr)
        path = out / name
        frame.to_csv(path, index_label="Date", date_format="%Y-%m-%d")
        files[name] = {"sha256": sha256_file(path), "rows": int(frame.shape[0]), "columns": int(frame.shape[1])}
    for attr, name in TABLE_FILES.items():
        getattr(result, attr).to_csv(tables / name, index=False, date_format="%Y-%m-%d")

    if result.classifier_revision == "r2":      # additional audit table, written only under r2 (r1 outputs are exactly as before)
        result.evidence_accounting.to_csv(tables / "dividend_units_r2_evidence_accounting.csv", index=False, date_format="%Y-%m-%d")

    conv = result.quality.get("adjustment_convention")
    manifest = {
        "phase": 2,
        "processing_fingerprint": processing_fingerprint(cfg),
        "raw_config_fingerprint": (raw_manifest or {}).get("config_fingerprint"),
        "raw_download_time_utc": (raw_manifest or {}).get("created_utc"),
        "calendar": result.calendar_info,
        "n_included": len(result.included),
        "n_excluded": int(len(result.exclusions)),
        "included": result.included,
        "excluded": result.exclusions.to_dict("records"),
        "adjustment_convention_counts": (conv.value_counts().to_dict() if conv is not None else {}),
        "files": files,
    }
    if result.classifier_revision == "r2":
        name = "dividend_units_r2_evidence_accounting.csv"
        manifest["classifier_revision"] = "r2"
        manifest["r2_audit_table"] = {"path": f"{cfg['paths']['tables_dir']}/{name}", "sha256": sha256_file(tables / name)}
    (out / "processed_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def record_supplementary_files(cfg: dict[str, Any], project_root: str | Path) -> dict[str, Any]:
    """Add ``supplementary_files`` (hashes of ``signal_series_source.csv`` and ``phase2_universes.csv``) to the processed manifest.

    For FUTURE Phase 2 runs only (called by scripts/run_phase2.py after both files are written). It adds a key; ``files`` and every
    other entry are unchanged, so ``verify_processed`` and ``hash_inputs`` behave as before. Historical manifests are never touched
    by this repair; they simply lack the key.
    """
    from statarb.selection import provenance as prov
    files = prov.locate(Path(project_root), cfg)
    obs = prov.observe(files)
    missing = [n for n, h in obs.items() if h is None]
    if missing:
        raise DataError(f"cannot record supplementary files, missing: {missing}")
    mp = Path(project_root) / cfg["paths"]["processed_dir"] / "processed_manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["supplementary_files"] = {n: {"sha256": h, "basis": "recorded_by_phase2"} for n, h in obs.items()}
    mp.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    return man["supplementary_files"]
