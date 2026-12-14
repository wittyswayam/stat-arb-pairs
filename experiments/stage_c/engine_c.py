"""Continuous-account pairs engine for ONE universe (roadmap T3-T7; methodology C1-C5, D1-D5, B3).

Daily event order at the close of session i (methodology C2):
  1 cash events (dividends for legs held at close i-1; an open leg across a spin-off ex-date is a hard stop)
  2 fills of orders generated at close i-1: exits first (leg by leg; a leg without a price becomes an ORPHAN), then entries
  3 costs of those fills (booked in step 2) and borrow for the interval i-1 -> i
  4 mark to market; a held leg without a price keeps its last close as a flagged STALE MARK (at most K-1 = 2 marks);
    the K-th consecutive missing session halts the run at the start of that session (step 0), before any K-th mark exists
  5 spreads / z-scores
  6 orders for fill at i+1: exits (target, stop, time stop, forced spin-off, period flatten), then entries
    (suspended account-wide while any orphan or stale mark exists: D15e, reason ``entries_suspended_orphan``)

Panels may contain NaN (synthetic tests); nothing is ever forward-filled. Quantities are signed shares in panel units.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from statarb.backtest.costs import borrow_charge, calendar_days, fill_costs
from statarb.strategy import rules
from statarb.strategy.zscore import rolling_z, spread_series
from statarb.stats.cointegration import ols_hedge


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    ticker_y: str
    ticker_x: str
    alpha: float
    beta: float
    rank: int


@dataclass(frozen=True)
class WindowSpec:
    window_id: str
    period: str
    start_idx: int          # tau_0: first trading session
    end_idx: int            # last trading session of the window
    pairs: tuple[PairSpec, ...] = ()


@dataclass(frozen=True)
class PeriodSpec:
    name: str
    last_idx: int           # last session of the period (flatten close)


@dataclass
class EngineInputs:
    cal: pd.DatetimeIndex
    close: pd.DataFrame              # split-adjusted Close (accounting price); NaN = missing
    signal: pd.DataFrame             # signal Adj Close (spreads); NaN = missing
    dividends: pd.DataFrame          # per-share cash dividends on the ex-date (panel units), 0/NaN when none
    traded_close: pd.DataFrame       # reconstructed traded close (share granularity only)
    traded_reliability: pd.DataFrame | None  # per-cell reliability labels (or None)
    windows: list[WindowSpec]
    periods: list[PeriodSpec]
    spinoff_ex_idx: dict[str, list[int]]     # ticker -> ex-date session indices (frozen Phase 2 schedule)
    start_idx: int
    end_idx: int
    cfg: dict[str, Any]              # validated Phase 4 config
    universe: str = "expanded"
    halt_after_idx: int | None = None   # test hook: none in production
    z_override: dict | None = None      # test hook (synthetic tests only): {(ticker_y, ticker_x): z Series}; None in production


@dataclass
class Leg:
    ticker: str
    q: float                          # signed panel shares
    n_traded: int
    e_idx: int
    e_price: float
    mark: float
    x_idx: int | None = None
    x_price: float | None = None
    stale_count: int = 0
    stale_marks_total: int = 0
    orphan_since: int | None = None
    commission: float = 0.0
    slippage: float = 0.0
    borrow: float = 0.0
    prev_mark: float = 0.0
    div_events: list = field(default_factory=list)   # (ex_idx, cash)

    @property
    def open(self) -> bool:
        return self.x_idx is None


@dataclass
class Position:
    pid: int
    pair_id: str
    window_id: str
    period: str
    alpha: float
    beta: float
    direction: int
    signal_idx: int
    e_idx: int
    legs: list[Leg]
    gross0: float
    rounding_estimated: bool
    pending_reason: str | None = None
    pending_signal_idx: int | None = None
    intended_exit_idx: int | None = None
    exit_reason: str | None = None
    exit_due: bool = False
    closed_idx: int | None = None
    orphan_event: bool = False

    @property
    def open(self) -> bool:
        return any(l.open for l in self.legs)


class HardStop(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class _Series:
    """Per (pair, alpha, beta) z-score cache."""

    def __init__(self, inp: EngineInputs):
        self.inp, self.cache = inp, {}

    def z(self, pair: PairSpec | None, ty: str, tx: str, alpha: float, beta: float) -> pd.Series:
        if self.inp.z_override is not None and (ty, tx) in self.inp.z_override:
            return self.inp.z_override[(ty, tx)]
        key = (ty, tx, round(alpha, 12), round(beta, 12))
        if key not in self.cache:
            s = spread_series(self.inp.signal[ty], self.inp.signal[tx], alpha, beta)
            self.cache[key] = rolling_z(s, int(self.inp.cfg["signal"]["zscore_window"]))
        return self.cache[key]



def rolling_definition(inp, pair, i, lookback):
    """Fit on t-lookback through t-1; standardise contemporaneous residual under fixed fit."""
    start = i - lookback
    width = int(inp.cfg["signal"]["zscore_window"])
    if start < 0 or i + 1 < width:
        return None, np.nan
    a = inp.signal[[pair.ticker_y, pair.ticker_x]].iloc[start:i+1].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a <= 0).any():
        return None, np.nan
    y, x = np.log(a).T
    if np.var(x[:-1]) <= 0:
        return None, np.nan
    fit = ols_hedge(y[:-1], x[:-1])
    alpha, beta = fit["alpha"], fit["beta"]
    if not np.isfinite(alpha) or not np.isfinite(beta) or beta <= 0:
        return None, np.nan
    resid = y[-width:] - alpha - beta*x[-width:]
    # The frozen z-score convention is sample standard deviation and its own variance floor.
    z = rolling_z(pd.Series(resid), width).iat[-1]
    return replace(pair, alpha=alpha, beta=beta), float(z)

def run_account(inp: EngineInputs, *, lag=1, close_deselected=False, rolling=None, random_entries=None) -> dict[str, Any]:
    if lag not in (1, 2):
        raise ValueError("unsupported Stage C close execution lag")
    exit_fill = {}
    window_ends = {w.window_id: w.end_idx for w in inp.windows}

    cfg = inp.cfg
    sg, sz, ex, co, ca = cfg["signal"], cfg["sizing"], cfg["execution"], cfg["costs"], cfg["corporate_actions"]
    K = int(cfg["missing_data"]["max_consecutive_missing_sessions"])
    cal, close, div = inp.cal, inp.close, inp.dividends
    tickers = list(close.columns)
    cpx = {t: close[t].to_numpy(dtype=float) for t in tickers}
    dvx = {t: div[t].to_numpy(dtype=float) if t in div.columns else np.zeros(len(cal)) for t in tickers}
    period_of_idx = np.empty(len(cal), dtype=object)
    last_of_period: dict[str, int] = {p.name: p.last_idx for p in inp.periods}
    prev_last = -1
    for p in sorted(inp.periods, key=lambda q: q.last_idx):
        period_of_idx[prev_last + 1:p.last_idx + 1] = p.name
        prev_last = p.last_idx
    zc = _Series(inp)
    blackout: dict[str, set[int]] = {}
    forced: dict[str, list[tuple[int, int]]] = {}
    for tk, exs in inp.spinoff_ex_idx.items():
        blackout[tk] = set()
        forced[tk] = []
        for x in exs:
            blackout[tk] |= set(rules.entry_fill_blackout(x, int(ca["entry_blackout_days"]), int(ca["flatten_lead_days"])))
            forced[tk].append((rules.forced_exit_indices(x, int(ca["flatten_lead_days"]))[0], x))

    cash = float(sz["initial_capital"])
    positions: list[Position] = []
    pending_entries: list[dict] = []
    last_stop_exit: dict[str, int] = {}
    events: list[dict] = []
    ledger: list[dict] = []
    counters: dict[str, int] = {}
    pid_seq = 0
    status, halt_detail, halted_at = "completed", "", None
    prev_equity = cash
    stale_ever = orphan_ever = False

    def ev(i, typ, pair_id="", **kw):
        events.append({"idx": i, "date": cal[i], "type": typ, "pair_id": pair_id, **kw})
        counters[typ] = counters.get(typ, 0) + 1

    def open_legs():
        return [(p, l) for p in positions for l in p.legs if l.open]

    def valid(px):
        return px is not None and math.isfinite(px) and px > 0

    def fill_leg(p: Position, l: Leg, i: int, px: float):
        nonlocal cash
        l.x_idx, l.x_price, l.mark = i, px, px
        cash += l.q * px
        c, s = fill_costs(l.q * px, float(co["commission_bps_per_side"]), float(co["slippage_bps_per_side"]))
        cash -= c + s
        l.commission += c
        l.slippage += s

    try:
        for i in range(inp.start_idx, inp.end_idx + 1):
            t = cal[i]
            pnl_price = pnl_div = pnl_cost = pnl_borrow = 0.0
            # ---- 0. K-th consecutive missing session: halt BEFORE any stale mark is recorded (audit ruling m1) ----------
            # A held leg that already carries K-1 stale marks and has no close at session i would become the K-th
            # consecutive missing session. The run halts here: no K-th stale-mark event, no stale-flagged ledger row, and
            # nothing of session i is processed (the ledger ends at the previous session). A valid close at session i
            # never reaches this branch and is processed normally below.
            for p0, l0 in open_legs():
                if not valid(cpx[l0.ticker][i]) and l0.stale_count + 1 >= K:
                    has_orphan = any(l.orphan_since is not None for _, l in open_legs())
                    raise HardStop("incomplete_unresolved_orphan" if has_orphan else "halted_incomplete",
                                   f"{K} consecutive missing sessions at {t.date()} (halt before a {K}th stale mark)")
            # ---- 1. cash events ------------------------------------------------------------------------------
            for p, l in open_legs():
                if l.e_idx <= i - 1:
                    if i in inp.spinoff_ex_idx.get(l.ticker, ()):
                        raise HardStop("halted_incomplete", f"open leg {l.ticker} across spin-off ex-date {t.date()}")
                    d = dvx[l.ticker][i]
                    if np.isfinite(d) and d > 0:
                        cash += l.q * d
                        pnl_div += l.q * d
                        l.div_events.append((i, l.q * d))
            # ---- 2. fills --------------------------------------------------------------------------------------
            cost_before = sum(l.commission + l.slippage for p in positions for l in p.legs)
            for p in positions:
                if not p.open or not (p.pending_reason or p.exit_due):
                    continue
                first_attempt = not p.exit_due
                if first_attempt and exit_fill[p.pid] > i:
                    continue
                if first_attempt:
                    p.exit_due, p.intended_exit_idx, p.exit_reason = True, i, p.pending_reason
                    p.pending_reason = None
                for l in p.legs:
                    if not l.open:
                        continue
                    px = cpx[l.ticker][i]
                    if valid(px):
                        old_mark = l.mark
                        fill_leg(p, l, i, float(px))
                        pnl_price += l.q * (px - old_mark)
                        if l.orphan_since is not None:
                            ev(i, "orphan_resolved", p.pair_id, ticker=l.ticker, since=int(l.orphan_since))
                    else:
                        if p.exit_reason in ("forced_spinoff", "period_flatten") and l.orphan_since is None:
                            raise HardStop("halted_incomplete", f"{p.exit_reason} leg {l.ticker} has no price at {t.date()}")
                        if l.orphan_since is None:
                            l.orphan_since = i
                            p.orphan_event = True
                            ev(i, "orphan_created", p.pair_id, ticker=l.ticker)
                if not p.open:
                    p.closed_idx = i
                    if p.exit_reason == "stop":
                        last_stop_exit[p.pair_id] = i
            # stale/orphan state after exits, before entries (D15e)
            def stale_state_now():
                for p, l in open_legs():
                    if l.orphan_since is not None:
                        return True
                    if not valid(cpx[l.ticker][i]) and l.e_idx <= i:
                        return True
                return False
            for o in (o for o in pending_entries if o["fill_idx"] == i):
                pr = o["pair"]
                if stale_state_now():
                    ev(i, "entries_suspended_orphan", pr.pair_id, stage="fill")
                    continue
                py, px_ = cpx[pr.ticker_y][i], cpx[pr.ticker_x][i]
                if not (valid(py) and valid(px_)):
                    ev(i, "entry_fill_unavailable", pr.pair_id)
                    continue
                pid_seq += 1
                legs = []
                for tk, q, n in ((pr.ticker_y, o["qy"], o["ny"]), (pr.ticker_x, o["qx"], o["nx"])):
                    px = float(cpx[tk][i])
                    cash -= q * px
                    c, s = fill_costs(q * px, float(co["commission_bps_per_side"]), float(co["slippage_bps_per_side"]))
                    cash -= c + s
                    legs.append(Leg(tk, q, n, i, px, px, commission=c, slippage=s))
                gross0 = sum(abs(l.q * l.e_price) for l in legs)
                positions.append(Position(pid_seq, pr.pair_id, o["window_id"], o["period"], pr.alpha, pr.beta, o["direction"],
                                          o["signal_idx"], i, legs, gross0, o["estimated"]))
                ev(i, "entry_fill", pr.pair_id, direction=o["direction"])
            pending_entries = [o for o in pending_entries if o["fill_idx"] > i]
            cost_after = sum(l.commission + l.slippage for p in positions for l in p.legs)
            pnl_cost = cost_after - cost_before
            # ---- 3. borrow for interval i-1 -> i -------------------------------------------------------------
            if i > inp.start_idx:
                days = calendar_days(cal[i - 1], t)
                for p in positions:
                    for l in p.legs:
                        if l.q < 0 and l.e_idx <= i - 1 and (l.x_idx is None or l.x_idx == i):
                            ch = borrow_charge(l.q * l.prev_mark, float(ex["short_borrow_bps_annual"]), days)
                            cash -= ch
                            l.borrow += ch
                            pnl_borrow += ch
            # ---- 4. marks ------------------------------------------------------------------------------------
            stale_now = orphan_now = False
            for p, l in open_legs():
                px = cpx[l.ticker][i]
                if valid(px):
                    pnl_price += l.q * (float(px) - l.mark)
                    l.mark = float(px)
                    l.stale_count = 0
                else:
                    l.stale_count += 1
                    l.stale_marks_total += 1
                    stale_now = True
                    ev(i, "stale_mark", p.pair_id, ticker=l.ticker, consecutive=l.stale_count)
                if l.orphan_since is not None:
                    orphan_now = True
            stale_ever |= stale_now
            orphan_ever |= orphan_now
            equity = cash + sum(l.q * l.mark for p, l in open_legs())
            gross = sum(abs(l.q * l.mark) for p, l in open_legs())
            net = sum(l.q * l.mark for p, l in open_legs())
            n_pairs = sum(1 for p in positions if p.open)
            ledger.append({"idx": i, "date": t, "cash": cash, "equity": equity, "gross": gross, "net": net,
                           "gross_frac": gross / equity if equity else np.nan, "net_frac": net / equity if equity else np.nan,
                           "n_pairs": n_pairs, "stale": stale_now, "orphan": orphan_now,
                           "pnl_price": pnl_price, "pnl_div": pnl_div, "pnl_cost": -pnl_cost, "pnl_borrow": -pnl_borrow,
                           "d_equity": equity - prev_equity, "period": period_of_idx[i]})
            prev_equity = equity
            for p in positions:
                for l in p.legs:
                    l.prev_mark = l.mark                # market value basis for the NEXT interval's borrow
            if i in last_of_period.values() and open_legs():
                has_orphan = any(l.orphan_since is not None for p, l in open_legs())
                raise HardStop("incomplete_unresolved_orphan" if has_orphan else "halted_incomplete",
                               f"legs still open at the close of the last session of the period ({t.date()})")
            if inp.halt_after_idx is not None and i >= inp.halt_after_idx:
                raise HardStop("halted_incomplete", "test hook halt")
            # ---- 5/6. orders for fill at i+1 -----------------------------------------------------------------
            if i == inp.end_idx:
                break
            per = period_of_idx[i]
            plast = last_of_period[per]
            suspended = stale_state_now() or any(l.orphan_since is not None for p, l in open_legs())
            win = next((w for w in inp.windows if w.start_idx <= i <= w.end_idx), None)
            # 6a exits
            for p in positions:
                if not p.open or p.exit_due:
                    continue
                if p.pending_reason and lag == 1:
                    continue
                tk_y, tk_x = p.legs[0].ticker, p.legs[1].ticker
                z = zc.z(None, tk_y, tk_x, p.alpha, p.beta).iat[i]
                if not np.isfinite(z):
                    ev(i, "signal_unavailable", p.pair_id, held=True)
                fs = fx = None
                for tk in (tk_y, tk_x):
                    for (sig, x_) in forced.get(tk, ()):
                        if sig <= i < x_ and (fx is None or x_ < fx):
                            fs, fx = sig, x_
                conds = rules.exit_signal_conditions(i, p.e_idx, float(z), exit_z=float(sg["exit_z"]), stop_z=float(sg["stop_loss_z"]),
                                                     max_holding_days=int(sg["max_holding_days"]), period_last_idx=plast,
                                                     forced_signal_idx=fs, forced_ex_idx=fx)
                if close_deselected and i > window_ends[p.window_id] and not any(
                        q.pair_id == p.pair_id for q in (win.pairs if win else ())):
                    conds.add("deselected")
                if lag == 1:
                    r = rules.resolve_reason(conds)
                    if "deselected" in conds and r not in {"forced_spinoff", "period_flatten", "stop"}:
                        r = "deselected"
                    due = i + 1
                else:
                    # Future deadlines here are pre-known calendar constraints, not price information.
                    deadline = min(plast, p.e_idx + int(sg["max_holding_days"]))
                    spin_deadlines = [x - int(ca["flatten_lead_days"])
                                      for tk in (tk_y, tk_x) for _, x in forced.get(tk, ())
                                      if x > i]
                    spin_due = min(spin_deadlines, default=inp.end_idx+1)
                    if spin_due <= deadline and i + lag >= spin_due:
                        r, due = "forced_spinoff", spin_due
                    elif plast <= deadline and i + lag >= plast:
                        r, due = "period_flatten", plast
                    elif p.pending_reason:
                        r, due = None, None
                    else:
                        r = rules.resolve_reason(conds - {"time_stop", "period_flatten", "forced_spinoff"})
                        if r:
                            due = min(i + lag, deadline)
                        elif i + lag >= deadline:
                            r, due = "time_stop", deadline
                        else:
                            due = None
                if r and (not p.pending_reason or due <= exit_fill[p.pid] and r != p.pending_reason):
                    if due <= i:
                        raise HardStop("halted_incomplete", f"missed known exit deadline for {p.pair_id}")
                    p.pending_reason, p.pending_signal_idx = r, i
                    exit_fill[p.pid] = due
                    ev(i, "exit_signal", p.pair_id, reason=r, age=rules.age(i, p.e_idx))
            # 6b entries
            if win is None or not win.pairs:
                continue
            ok_win, why = rules.entry_signal_allowed(i + lag - 1, win.end_idx, plast)
            accepted: list[dict] = list(pending_entries)
            for pr in sorted(win.pairs, key=lambda q: q.rank):
                if rolling is None:
                    z = zc.z(pr, pr.ticker_y, pr.ticker_x, pr.alpha, pr.beta).iat[i]
                else:
                    pr, z = rolling_definition(inp, pr, i, rolling)
                    if pr is None:
                        continue
                d = rules.entry_direction(float(z), float(sg["entry_z"]))
                if random_entries is not None:
                    d = random_entries.get((win.window_id, pr.pair_id, i), 0)
                if not np.isfinite(z):
                    if not (valid(cpx[pr.ticker_y][i]) and valid(cpx[pr.ticker_x][i])):
                        ev(i, "signal_unavailable", pr.pair_id, held=False)
                    continue
                if d == 0:
                    continue
                if any(p.pair_id == pr.pair_id and p.open for p in positions) or any(
                        a["pair"].pair_id == pr.pair_id for a in pending_entries):
                    ev(i, "already_held", pr.pair_id)
                    continue
                if rules.cooldown_blocks(i, last_stop_exit.get(pr.pair_id), int(sg["cooldown_days_after_stop"])):
                    ev(i, "cooldown", pr.pair_id)
                    continue
                if not ok_win:
                    ev(i, why, pr.pair_id)
                    continue
                if suspended:
                    ev(i, "entries_suspended_orphan", pr.pair_id, stage="signal")
                    continue
                if any((i + lag) in blackout.get(tk, ()) for tk in (pr.ticker_y, pr.ticker_x)):
                    ev(i, "spinoff_blackout", pr.pair_id)
                    continue
                o = _size_entry(inp, pr, win, per, i, d, equity, positions, accepted, cpx)
                if isinstance(o, str):
                    ev(i, o, pr.pair_id)
                    continue
                o["fill_idx"] = i + lag
                accepted.append(o)
            pending_entries = accepted
    except HardStop as h:
        status, halt_detail, halted_at = h.status, h.detail, int(i)
        ev(i, "hard_stop", "", status=h.status, detail=h.detail)

    if status == "completed":
        left = [(p, l) for p, l in open_legs()]
        if left:
            has_orphan = any(l.orphan_since is not None for p, l in left)
            status = "incomplete_unresolved_orphan" if has_orphan else "halted_incomplete"
            halt_detail = "positions still open at end of run"
        elif stale_ever or orphan_ever or any(p.orphan_event for p in positions):
            status = "completed_with_resolved_orphan_events"
    return {"status": status, "halt_detail": halt_detail, "halted_at": halted_at, "positions": positions,
            "ledger": pd.DataFrame(ledger), "events": pd.DataFrame(events), "counters": counters,
            "initial_capital": float(sz["initial_capital"]), "stale_ever": stale_ever, "orphan_ever": orphan_ever,
            "last_idx": ledger[-1]["idx"] if ledger else None}


def _size_entry(inp: EngineInputs, pr: PairSpec, win: WindowSpec, per: str, i: int, d: int, equity: float,
                positions: list[Position], accepted: list[dict], cpx: dict) -> dict | str:
    """Size an entry at the signal close (rounded traded shares), then apply the pro-forma limits (C4)."""
    sz = inp.cfg["sizing"]
    if not (equity > 0):
        return "skip_nonpositive_equity"
    cy, cx = cpx[pr.ticker_y][i], cpx[pr.ticker_x][i]
    ty, tx = inp.traded_close[pr.ticker_y].iat[i], inp.traded_close[pr.ticker_x].iat[i]
    if not all(np.isfinite(v) and v > 0 for v in (cy, cx, ty, tx)):
        return "skip_price_unavailable"
    gross_t = float(sz["max_gross_per_pair_fraction"]) * equity
    y_t = gross_t / (1.0 + pr.beta)
    x_t = pr.beta * y_t
    ny, nx = rules.round_down_shares(y_t, ty), rules.round_down_shares(x_t, tx)
    qy, qx = ny * (ty / cy), nx * (tx / cx)            # panel units: n_traded x F with F = traded_close / Close
    vy, vx = qy * cy, qx * cx
    if ny == 0 or nx == 0 or min(abs(vy), abs(vx)) < float(sz["min_trade_notional"]):
        return "skip_min_notional"
    sy, sx = d, -d                                      # long spread: long Y, short X
    cand = {pr.ticker_y: sy * vy, pr.ticker_x: sx * vx}
    # existing exposure at Close_t (marks), plus accepted-this-date, plus candidate
    exp: dict[str, float] = {}
    n_pairs = 0
    for p in positions:
        if p.open:
            n_pairs += 1
            for l in p.legs:
                if l.open:
                    exp[l.ticker] = exp.get(l.ticker, 0.0) + l.q * l.mark
    for a in accepted:
        n_pairs += 1
        exp[a["pair"].ticker_y] = exp.get(a["pair"].ticker_y, 0.0) + a["sy"] * a["vy"]
        exp[a["pair"].ticker_x] = exp.get(a["pair"].ticker_x, 0.0) + a["sx"] * a["vx"]
    held_tk = {l.ticker for p in positions if p.open for l in p.legs if l.open} | \
              {t for a in accepted for t in (a["pair"].ticker_y, a["pair"].ticker_x)}
    if int(sz["max_pairs_per_ticker"]) <= 1 and (pr.ticker_y in held_tk or pr.ticker_x in held_tk):
        return "ticker_in_use_by_open_position"
    if n_pairs + 1 > int(sz["max_simultaneous_pairs"]):
        return "limit_max_pairs"
    tot = dict(exp)
    for k, v in cand.items():
        tot[k] = tot.get(k, 0.0) + v
    # gross uses per-leg absolute values (legs of one ticker are never netted across pairs here: one pair per ticker)
    gross = (sum(abs(l.q * l.mark) for p in positions if p.open for l in p.legs if l.open)
             + sum(abs(a["vy"]) + abs(a["vx"]) for a in accepted) + abs(vy) + abs(vx)) / equity
    net = sum(tot.values()) / equity
    if gross > float(sz["max_gross_exposure_fraction"]) + 1e-12:
        return "limit_gross"
    if abs(net) > float(sz["max_net_exposure_fraction"]) + 1e-12:
        return "limit_net"
    for k in (pr.ticker_y, pr.ticker_x):
        if abs(tot[k]) / equity > float(sz["max_single_name_gross_fraction"]) + 1e-12:
            return "limit_single_name"
    rel = inp.traded_reliability
    est = False
    if rel is not None:
        est = any(str(rel[tk].iat[i]) == "estimated_spinoff" for tk in (pr.ticker_y, pr.ticker_x))
    return {"pair": pr, "window_id": win.window_id, "period": per, "direction": d, "signal_idx": i, "qy": sy * qy, "qx": sx * qx,
            "ny": ny, "nx": nx, "vy": vy, "vx": vx, "sy": sy, "sx": sx, "estimated": est}
