"""Classifier revision r2: same-day split/dividend boundary handling (OPT-IN; r1 remains the frozen default).

``dividend_units.py`` (revision r1) is frozen and byte-identical. This module wraps its unchanged functions and
changes exactly ONE thing: dividends paid on the exact date of a Stock Splits entry are ambiguous (the unit of the
dividend relative to the split cannot be told from the data; ``corporate_actions.cumulative_factor`` applies only
splits strictly AFTER t while the r1 segmenter assigns the split date to the pre-split segment) and are therefore
excluded from classification evidence rather than guessed. Every other observation, threshold and rule is r1's.

No thresholds are changed. Insufficient segments are still skipped exactly as in r1 (they are never positive
evidence); this module only makes the skipping auditable (``evidence_accounting``) and labels the ticker-level reason
(``classification_reason``). Whether an insufficient segment should downgrade a ticker is a methodology decision and is
NOT made here.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import dividend_units as du
from .corporate_actions import SPINOFF, classify_events, same_day_dividend_dates

REVISION = "r2"
BASELINE_REVISION = "r1"
ACCOUNTING_COLUMNS = ["ticker", "kind", "date_or_segment_start", "segment_end", "factor", "n_dividends",
                      "n_excluded_same_day", "status", "detail"]


def excluded_same_day(dividends: pd.Series, splits: pd.Series) -> pd.DataFrame:
    """The observations excluded by r2: date, dividend amount and the Stock Splits entry on that date."""
    d = same_day_dividend_dates(dividends, splits)
    sp = splits.reindex(dividends.index).fillna(0.0)
    return pd.DataFrame({"date": d, "dividend": dividends.loc[d].to_numpy(float),
                         "split_ratio": sp.loc[d].to_numpy(float)}, columns=["date", "dividend", "split_ratio"])


def evidence_dividends(dividends: pd.Series, splits: pd.Series) -> pd.Series:
    """Dividends with the same-day observations removed (set to 0); every other value is untouched."""
    out = dividends.copy()
    out.loc[same_day_dividend_dates(dividends, splits)] = 0.0
    return out


def assess_ticker(ticker: str, close: pd.Series, dividends: pd.Series, splits: pd.Series,
                  market_close: pd.Series | None = None, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """r1 ``assess_ticker`` on the evidence dividends (same-day split/dividend observations excluded)."""
    return du.assess_ticker(ticker, close, evidence_dividends(dividends, splits), splits, market_close, params)


def n_dividends_in_adjusted_history(dividends: pd.Series, splits: pd.Series) -> int:
    return du.n_dividends_in_adjusted_history(evidence_dividends(dividends, splits), splits)


def evidence_accounting(ticker: str, dividends: pd.Series, splits: pd.Series,
                        params: dict[str, Any] | None = None) -> pd.DataFrame:
    """One row per excluded same-day observation and per segment (factor != 1) with its evidence status.

    status: ``excluded_same_day`` | ``used`` | ``insufficient_evidence`` (fewer than min_dividends after exclusion).
    Segments with F == 1 are not tested by r1 and are not listed.
    """
    p = du._params(params)
    rows: list[dict[str, Any]] = []
    for _, e in excluded_same_day(dividends, splits).iterrows():
        rows.append({"ticker": ticker, "kind": "observation", "date_or_segment_start": e["date"], "segment_end": pd.NaT,
                     "factor": np.nan, "n_dividends": 1, "n_excluded_same_day": 1, "status": "excluded_same_day",
                     "detail": f"dividend {e['dividend']:.6g} on split date (ratio {e['split_ratio']:.6g}); unit ambiguous"})
    ev = evidence_dividends(dividends, splits)
    seg = du.segments(ev, splits)
    for _, s in seg.iterrows():
        if abs(s["factor"] - 1.0) < 1e-7:
            continue
        n = len(s["dividend_dates"])
        exd = excluded_same_day(dividends, splits)["date"]
        n_ex = int(pd.notna(s["event_after"]) and bool((exd == s["event_after"]).any()))   # split date closes this segment
        ok = n >= p["min_dividends"]
        rows.append({"ticker": ticker, "kind": "segment", "date_or_segment_start": s["segment_start"],
                     "segment_end": s["segment_end"], "factor": float(s["factor"]), "n_dividends": n,
                     "n_excluded_same_day": n_ex, "status": "used" if ok else "insufficient_evidence",
                     "detail": "" if ok else f"{n} < min_dividends={p['min_dividends']}"})
    return pd.DataFrame(rows, columns=ACCOUNTING_COLUMNS)


def classification_reason(calls: list[str], n_split_events: int, n_dividends_in_adjusted: int,
                          n_insufficient_segments: int) -> tuple[str, str]:
    """(class, reason). The class is r1's ``classify_ticker`` unchanged; the reason separates the causes.

    reasons: no_split_entries | no_dividends_in_adjusted_history | no_testable_segment (insufficient, not contradictory) |
    contradictory_evidence | all_segments_scaled | all_segments_unscaled | mixed_indeterminate |
    verified_with_insufficient_segments (class verified, but some segments had too few dividends and were skipped).
    """
    cls = du.classify_ticker(calls, n_split_events, n_dividends_in_adjusted)
    if cls == du.NO_ADJUSTMENT:
        return cls, "no_split_entries"
    if cls == du.NO_DIVIDENDS:
        return cls, "no_dividends_in_adjusted_history"
    if cls == du.UNVERIFIED:
        return cls, "no_testable_segment" if not calls else "mixed_indeterminate"
    if cls == du.INCONSISTENT:
        return cls, "contradictory_evidence"
    base = "all_segments_scaled" if cls == du.VERIFIED_SCALED else "all_segments_unscaled"
    return cls, ("verified_with_insufficient_segments" if n_insufficient_segments else base)


def unresolved_ratio_events(splits: pd.Series, tol: float = 1e-4) -> pd.DataFrame:
    """Stock Splits entries the frozen rule labels spin-off-like (every non-integer or sub-2 ratio, e.g. 3:2 = 1.5).

    AUDIT ONLY. A genuine fractional split cannot be told from a spin-off recorded as a split without an explicit override or
    independent evidence, so each such entry is listed as unresolved; nothing is reclassified here.
    """
    ev = classify_events(splits, tol)
    ev = ev[ev["kind"] == SPINOFF]
    return pd.DataFrame({"date": ev["date"].to_numpy(), "ratio": ev["ratio"].to_numpy(float),
                         "classified_as": SPINOFF, "resolution": "unresolved: frozen rule has no override or evidence for a fractional split"},
                        columns=["date", "ratio", "classified_as", "resolution"])
