"""Reconciliation of the adjusted-price signal series with the Close-based ledger.

Conventions (see docs/phase1_research_design.md, section 3)
-----------------------------------------------------------
* ``close``      split-adjusted only, in today's share units
* ``dividends``  per-share cash dividend on the ex-date, also in today's share units
* ``adj_close``  split- and dividend-adjusted total-return index
* ``stock_splits`` split ratio on the split date (2.0 = 2-for-1, 0.1 = 1-for-10)

Economic identity that must hold on every day (``convention`` selects the form):

    prev_close   adj[t] / adj[t-1] = close[t] / (close[t-1] - div[t])
                 Back-adjustment factor 1 - div/prev_close (CRSP/Yahoo style). Equivalent to
                 reinvesting the dividend at the theoretical ex-price of the PREVIOUS close.
    ex_close     adj[t] / adj[t-1] = (close[t] + div[t]) / close[t-1]
                 Exact reinvestment at the ex-date close.

The two differ by about ``return x dividend_yield`` on an ex-date (usually well under
1 bp, up to ~10 bp on a large-move day). Which one the real data follows is measured in
the Phase 2 data-quality report (``fit_adjustment_convention``), not assumed.

The functions below verify that identity, and compute position P&L on two bases that
must NEVER be combined:

* ledger basis        shares x (close change) + shares x dividends held through ex-date
* total-return basis  entry notional x (adj_close change)

Adding explicit dividends on top of a total-return P&L double counts them, and
applying a split factor to ``close`` or ``dividends`` (already split-adjusted by
the source) double counts the split. Both mistakes are detectable with the
checks in this module.

Dividend entitlement rule: a position held at the close of day ``d-1`` owns the
dividend with ex-date ``d``. So with entry at the close of ``entry`` and exit at
the close of ``exit``, dividends with ``entry < ex_date <= exit`` are received
(by a long) or owed (by a short). Opening on the ex-date itself earns nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Plausible split ratios used only to FLAG moves that look like undeclared splits.
COMMON_SPLIT_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0,
                       0.5, 0.25, 0.2, 0.125, 0.1, 0.05)


# ---------------------------------------------------------------------------
# Series-level identity
# ---------------------------------------------------------------------------
CONVENTIONS = ("prev_close", "ex_close")


def _check_convention(convention: str) -> None:
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got '{convention}'")


def implied_tr_log_returns(close: pd.Series, dividends: pd.Series, convention: str = "prev_close") -> pd.Series:
    """Daily total log return implied by Close and Dividends under ``convention``."""
    _check_convention(convention)
    d = dividends.reindex(close.index).fillna(0.0)
    prev = close.shift(1)
    if convention == "prev_close":
        denom = (prev - d).where((prev - d) > 0)
        return np.log(close / denom)
    return np.log((close + d) / prev)


def adjusted_log_returns(adj_close: pd.Series) -> pd.Series:
    return np.log(adj_close / adj_close.shift(1))


def reconciliation_residual(close: pd.Series, dividends: pd.Series, adj_close: pd.Series,
                            convention: str = "prev_close") -> pd.Series:
    """ln-return of Adj Close minus the return implied by Close and Dividends (should be ~0)."""
    return adjusted_log_returns(adj_close) - implied_tr_log_returns(close, dividends, convention)


def cumulative_gap_bps(residual: pd.Series) -> float:
    """Total log gap between the signal series and the ledger-implied series, in bps."""
    return float(1e4 * residual.dropna().sum())


def fit_adjustment_convention(close: pd.Series, dividends: pd.Series, adj_close: pd.Series) -> dict:
    """Which adjustment convention fits the data better, judged on ex-dividend days only.

    Returns RMS residual (bps) under each convention, the number of dividend days used and
    the preferred convention (``prev_close`` on ties or when there are no dividends).
    """
    div_days = dividends.reindex(close.index).fillna(0.0) > 0
    out: dict = {"n_dividend_days": int(div_days.sum())}
    for conv in CONVENTIONS:
        res = reconciliation_residual(close, dividends, adj_close, conv)[div_days].dropna()
        out[f"rms_bps_{conv}"] = float(1e4 * np.sqrt((res ** 2).mean())) if len(res) else float("nan")
    a, b = out["rms_bps_prev_close"], out["rms_bps_ex_close"]
    out["preferred"] = "ex_close" if (np.isfinite(a) and np.isfinite(b) and b < a) else "prev_close"
    return out


def classify_residual_breaks(
    close: pd.Series,
    dividends: pd.Series,
    stock_splits: pd.Series,
    adj_close: pd.Series,
    tolerance_bps: float,
    convention: str = "prev_close",
) -> pd.DataFrame:
    """List days where the identity fails by more than ``tolerance_bps``.

    kind:
      split_day       a declared split date (Close and Adj Close disagree about the split)
      dividend_day    an ex-date (the adjustment factor differs from the recorded dividend)
      non_event_day   no recorded event (e.g. an unrecorded dividend or split)
    """
    res = reconciliation_residual(close, dividends, adj_close, convention).dropna()
    bad = res[res.abs() * 1e4 > tolerance_bps]
    if bad.empty:
        return pd.DataFrame(columns=["date", "residual_bps", "kind"])
    div = dividends.reindex(bad.index).fillna(0.0)
    spl = stock_splits.reindex(bad.index).fillna(0.0)
    kinds = np.where((spl > 0) & (spl != 1.0), "split_day",
                     np.where(div > 0, "dividend_day", "non_event_day"))
    return pd.DataFrame({"date": bad.index, "residual_bps": bad.values * 1e4, "kind": kinds})


# ---------------------------------------------------------------------------
# Split checks
# ---------------------------------------------------------------------------
def check_splits(
    close: pd.Series,
    stock_splits: pd.Series,
    tolerance: float = 0.10,
    undeclared_min_abs_return: float = 0.25,
    undeclared_tolerance: float = 0.03,
) -> pd.DataFrame:
    """Test that Close is split-adjusted exactly once.

    For a declared split with ratio k on date s, define q = close[s] / close[s-1].
      * correctly adjusted:      q ~ 1      (continuous series)
      * NOT adjusted:            q ~ 1/k    (price drops by the split ratio)
      * adjusted twice:          q ~ k      (adjustment applied again)
    The hypothesis closest to q (in log distance) is selected and reported if it is
    not 'ok' and lies within ``tolerance`` (log units) of q. When ``|ln k| <= tolerance``
    the hypotheses cannot be separated, and the event is reported as
    ``declared_split_small_ratio`` (informational; never treated as an adjustment error).

    Large moves on non-split days that look like a common split ratio are reported
    as ``possible_undeclared_split`` (flag only; they may be genuine crashes). This
    heuristic uses its own, much tighter tolerance (``undeclared_tolerance``, log units,
    default 3%): real split ratios are exact up to one day's market move, whereas the
    broad ``tolerance`` would mistake a -30% crash for a 3-for-2 split.
    """
    q = close / close.shift(1)
    rows: list[dict] = []
    declared = stock_splits.reindex(close.index).fillna(0.0)
    is_split = (declared > 0) & (declared != 1.0)

    for date in declared.index[is_split]:
        k = float(declared.loc[date])
        qd = q.loc[date]
        if not np.isfinite(qd) or qd <= 0:
            continue
        if abs(np.log(k)) <= tolerance:
            # Ratio too close to 1: the three hypotheses (ok / not adjusted / adjusted twice)
            # differ by less than an ordinary daily move, so the price-jump test cannot tell
            # them apart. Report it as indeterminate instead of guessing. Yahoo's
            # "Stock Splits" column contains such fractional factors for spin-offs and
            # distributions (e.g. 1.042), which are not stock splits.
            rows.append({"date": date, "kind": "declared_split_small_ratio", "split_ratio": k,
                         "close_ratio": float(qd)})
            continue
        lq = np.log(qd)
        dist = {"ok": abs(lq), "not_adjusted": abs(lq + np.log(k)), "double_adjusted": abs(lq - np.log(k))}
        best = min(dist, key=dist.get)
        if best != "ok" and dist[best] <= tolerance:
            rows.append({"date": date, "kind": f"declared_split_{best}", "split_ratio": k,
                         "close_ratio": float(qd)})

    ret = q - 1.0
    for date in q.index[(ret.abs() >= undeclared_min_abs_return) & ~is_split.reindex(q.index).fillna(False)]:
        qd = q.loc[date]
        if not np.isfinite(qd) or qd <= 0:
            continue
        lq = np.log(qd)
        k_best = min(COMMON_SPLIT_RATIOS, key=lambda k: abs(lq + np.log(k)))
        if abs(lq + np.log(k_best)) <= undeclared_tolerance:
            rows.append({"date": date, "kind": "possible_undeclared_split", "split_ratio": k_best,
                         "close_ratio": float(qd)})

    return pd.DataFrame(rows, columns=["date", "kind", "split_ratio", "close_ratio"])


# ---------------------------------------------------------------------------
# Position P&L on each basis
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LedgerPnL:
    shares: float
    entry_close: float
    exit_close: float
    price_pnl: float
    dividend_cash: float          # positive for a long (received), negative for a short (owed)
    dividends_counted: int

    @property
    def total(self) -> float:
        return self.price_pnl + self.dividend_cash

    @property
    def entry_notional(self) -> float:
        return self.shares * self.entry_close


def _check_dates(index: pd.Index, entry: pd.Timestamp, exit_: pd.Timestamp) -> None:
    if entry not in index or exit_ not in index:
        raise KeyError("entry and exit dates must both be trading dates in the series")
    if not entry < exit_:
        raise ValueError("entry must be strictly before exit")


def ledger_position_pnl(
    close: pd.Series,
    dividends: pd.Series,
    shares: float,
    entry: pd.Timestamp,
    exit_: pd.Timestamp,
    spinoff_dates=None,
) -> LedgerPnL:
    """Close-based ledger P&L with explicit cash dividends.

    ``shares`` is signed (negative = short). A short pays the dividend. Dividends are
    counted only when ``entry < ex_date <= exit``.

    ``spinoff_dates``: ex-dates of spin-off-like corporate actions for this ticker. A holder
    keeps the parent AND receives a separate security that is not in the data (a short must
    deliver it), so a position held across such a date has a P&L this ledger cannot compute.
    It raises ``SpinoffCrossingError`` instead of returning a number that looks right. A spin-off
    is never treated as a stock split here.
    """
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    _check_dates(close.index, entry, exit_)
    if spinoff_dates is not None:
        from statarb.data.corporate_actions import assert_no_spinoff_crossing
        assert_no_spinoff_crossing(entry, exit_, spinoff_dates)
    c0, c1 = float(close.loc[entry]), float(close.loc[exit_])
    div = dividends.reindex(close.index).fillna(0.0)
    held = div[(div.index > entry) & (div.index <= exit_) & (div > 0)]
    return LedgerPnL(
        shares=shares, entry_close=c0, exit_close=c1,
        price_pnl=shares * (c1 - c0),
        dividend_cash=float(shares * held.sum()),
        dividends_counted=int(len(held)),
    )


def total_return_position_pnl(
    adj_close: pd.Series, entry_notional: float, entry: pd.Timestamp, exit_: pd.Timestamp
) -> float:
    """Total-return P&L: signed entry notional x (adj_close change). Already includes dividends."""
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    _check_dates(adj_close.index, entry, exit_)
    return float(entry_notional * (adj_close.loc[exit_] / adj_close.loc[entry] - 1.0))


def reinvested_ledger_pnl(
    close: pd.Series,
    dividends: pd.Series,
    shares: float,
    entry: pd.Timestamp,
    exit_: pd.Timestamp,
    convention: str = "prev_close",
) -> float:
    """Ledger P&L if each dividend is reinvested the way the total-return index assumes.

    ``prev_close``: shares grow by 1 / (1 - D / C_prev) on the ex-date.
    ``ex_close``:   shares grow by 1 + D / C_ex.
    The result must equal the total-return P&L (up to price rounding). For a short, the
    dividend liability is financed by shorting more shares.
    """
    _check_convention(convention)
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    _check_dates(close.index, entry, exit_)
    div = dividends.reindex(close.index).fillna(0.0)
    prev = close.shift(1)
    sel = (close.index > entry) & (close.index <= exit_)
    if convention == "prev_close":
        growth = (1.0 / (1.0 - div[sel] / prev[sel])).prod()
    else:
        growth = (1.0 + div[sel] / close[sel]).prod()
    return float(shares * growth * close.loc[exit_] - shares * close.loc[entry])


@dataclass(frozen=True)
class Reconciliation:
    ledger: LedgerPnL
    total_return_pnl: float
    reinvested_pnl: float
    reinvestment_effect: float        # reinvested - cash ledger (the convention difference)
    reinvested_vs_tr_bps: float       # data consistency: must be ~0
    cash_vs_tr_bps: float             # convention gap (reported, bounded analytically)
    within_tolerance: bool

    @property
    def explained_gap_bps(self) -> float:
        """cash ledger + reinvestment effect - total return, in bps (should be ~0)."""
        base = abs(self.ledger.entry_notional)
        return 1e4 * (self.ledger.total + self.reinvestment_effect - self.total_return_pnl) / base


def reconcile_position(
    close: pd.Series,
    dividends: pd.Series,
    adj_close: pd.Series,
    shares: float,
    entry: pd.Timestamp,
    exit_: pd.Timestamp,
    tolerance_bps: float = 5.0,
    convention: str = "prev_close",
    spinoff_dates=None,
) -> Reconciliation:
    """Compare ledger and total-return P&L for one position.

    Two different gaps are reported and they mean different things:

    * ``reinvested_vs_tr_bps`` tests the DATA. Reinvesting dividends in the ledger
      must reproduce the Adj Close return. A failure means Close, Dividends and Adj Close
      are inconsistent (missed dividend, double adjustment, split mismatch). This gap is
      what ``tolerance_bps`` (config ``reconcile_tolerance_bps``) is applied to.
    * ``cash_vs_tr_bps`` is a CONVENTION difference: the real ledger holds dividends as
      cash, the index reinvests them. For one dividend it equals
      ``shares * D * (P_exit / (P_prev - D) - 1)`` (``prev_close``), is reported, and is
      not treated as an error.
    """
    ledger = ledger_position_pnl(close, dividends, shares, entry, exit_, spinoff_dates)
    notional = ledger.entry_notional
    tr = total_return_position_pnl(adj_close, notional, entry, exit_)
    reinv = reinvested_ledger_pnl(close, dividends, shares, entry, exit_, convention)
    base = abs(notional)
    r_vs_tr = 1e4 * (reinv - tr) / base
    c_vs_tr = 1e4 * (ledger.total - tr) / base
    return Reconciliation(
        ledger=ledger, total_return_pnl=tr, reinvested_pnl=reinv,
        reinvestment_effect=reinv - ledger.total,
        reinvested_vs_tr_bps=r_vs_tr, cash_vs_tr_bps=c_vs_tr,
        within_tolerance=abs(r_vs_tr) <= tolerance_bps,
    )
