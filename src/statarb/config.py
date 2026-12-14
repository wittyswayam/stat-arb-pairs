"""Configuration loading and validation.

The YAML file is the single source of truth for every tunable in the project.
`load_config` parses it and `validate_config` fails fast on anything that would
silently invalidate a backtest (overlapping periods, inverted thresholds,
duplicate tickers, ...).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"

REQUIRED_SECTIONS = (
    "project", "paths", "logging", "data", "price_methodology", "benchmarks",
    "universe", "periods",
    "selection", "hedge_ratio", "signal", "sizing", "execution", "costs",
    "evaluation", "experiments", "corporate_actions", "universes",
)


class ConfigError(ValueError):
    """Raised when the configuration is missing fields or is inconsistent."""


def load_config(path: str | Path | None = None, validate: bool = True) -> dict[str, Any]:
    """Load the YAML configuration into a plain nested dict."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ConfigError("Config root must be a mapping")
    if validate:
        validate_config(cfg)
    return cfg


def get_universe_tickers(cfg: dict[str, Any]) -> list[str]:
    """Flat, de-duplicated, order-preserving list of all universe tickers."""
    seen: dict[str, None] = {}
    for tickers in cfg["universe"]["groups"].values():
        for t in tickers:
            seen.setdefault(t, None)
    return list(seen)


def get_period(cfg: dict[str, Any], name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (start, end) timestamps for 'train', 'validation' or 'test'."""
    try:
        p = cfg["periods"][name]
    except KeyError as exc:
        raise ConfigError(f"Unknown period '{name}'") from exc
    return pd.Timestamp(p["start"]), pd.Timestamp(p["end"])


def validate_config(cfg: dict[str, Any]) -> None:
    """Raise ConfigError if the configuration is incomplete or inconsistent."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"Missing config sections: {missing}")

    _validate_periods(cfg)
    _validate_universe(cfg)
    _validate_price_methodology(cfg)
    _validate_corporate_actions(cfg)
    _validate_universes(cfg)
    _validate_signal(cfg)
    _validate_selection(cfg)
    _validate_sizing_and_costs(cfg)


def _validate_periods(cfg: dict[str, Any]) -> None:
    train = get_period(cfg, "train")
    val = get_period(cfg, "validation")
    test = get_period(cfg, "test")
    for name, (s, e) in {"train": train, "validation": val, "test": test}.items():
        if s >= e:
            raise ConfigError(f"Period '{name}' start must be before end")
    if not (train[1] < val[0] and val[1] < test[0]):
        raise ConfigError("Periods must be chronological and non-overlapping: train < validation < test")
    d_start, d_end = pd.Timestamp(cfg["data"]["start_date"]), pd.Timestamp(cfg["data"]["end_date"])
    if d_start > train[0]:
        raise ConfigError("data.start_date must not be later than the train period start")
    if d_end < test[1]:
        raise ConfigError("data.end_date must cover the full test period")


def _validate_universe(cfg: dict[str, Any]) -> None:
    groups = cfg["universe"].get("groups", {})
    if not groups:
        raise ConfigError("universe.groups is empty")
    for name, tickers in groups.items():
        if len(tickers) < 2:
            raise ConfigError(f"Universe group '{name}' needs at least 2 tickers to form pairs")
        if len(set(tickers)) != len(tickers):
            raise ConfigError(f"Duplicate ticker inside group '{name}'")
    # A ticker may only live in one group, otherwise within-group pairing double counts.
    owner: dict[str, str] = {}
    for name, tickers in groups.items():
        for t in tickers:
            if t in owner:
                raise ConfigError(f"Ticker '{t}' appears in both '{owner[t]}' and '{name}'")
            owner[t] = name


def _validate_signal(cfg: dict[str, Any]) -> None:
    s = cfg["signal"]
    if not 0 <= s["exit_z"] < s["entry_z"] < s["stop_loss_z"]:
        raise ConfigError("Require 0 <= exit_z < entry_z < stop_loss_z")
    if s["zscore_window"] < 5:
        raise ConfigError("signal.zscore_window must be >= 5")
    if s["max_holding_days"] < 1:
        raise ConfigError("signal.max_holding_days must be >= 1")
    if not (s["allow_long_spread"] or s["allow_short_spread"]):
        raise ConfigError("At least one of allow_long_spread / allow_short_spread must be true")
    if s["zscore_window_mode"] not in {"fixed", "half_life_multiple"}:
        raise ConfigError("signal.zscore_window_mode must be 'fixed' or 'half_life_multiple'")
    lo, hi = s["zscore_window_bounds"]
    if not 5 <= lo < hi:
        raise ConfigError("signal.zscore_window_bounds must satisfy 5 <= lo < hi")
    if cfg["execution"]["execution_lag_days"] < 1:
        raise ConfigError("execution_lag_days must be >= 1 (executing on the signal bar is look-ahead)")
    if cfg["hedge_ratio"]["method"] not in {"static_ols", "rolling_ols"}:
        raise ConfigError("hedge_ratio.method must be 'static_ols' or 'rolling_ols'")


SELECTION_RULES = {"eg_fdr", "eg_fdr_and_johansen", "eg_fdr_and_johansen_and_kpss"}
MULTIPLE_TESTING = {"none", "bonferroni", "benjamini_hochberg", "benjamini_yekutieli"}


def _validate_universes(cfg: dict[str, Any]) -> None:
    u = cfg["universes"]
    if u.get("run_selection_independently") is not True or u.get("fdr_scope") != "per_universe":
        raise ConfigError("universes: selection must run independently with fdr_scope 'per_universe' (no pooled correction)")
    inc = u["primary"].get("include_dividend_unit_assessments")
    ok = {"no_adjustment_applied", "verified_scaled", "verified_unscaled_reconstructable", "no_dividends_in_adjusted_history"}
    if not inc or not set(inc) <= ok:
        raise ConfigError(f"universes.primary.include_dividend_unit_assessments must be a non-empty subset of {sorted(ok)}; "
                          "an unverified or inconsistent class cannot enter the primary universe")
    iv = u["primary"].get("include_independent_verdicts", [])
    if not set(iv) <= {"independent_confirms_scaled", "independent_confirms_unscaled"}:
        raise ConfigError("universes.primary.include_independent_verdicts may only list independent_confirms_scaled/unscaled")
    if u["expanded"].get("include") != "all_in_clean_panel":
        raise ConfigError("universes.expanded.include must be 'all_in_clean_panel'")


def _validate_corporate_actions(cfg: dict[str, Any]) -> None:
    ca = cfg["corporate_actions"]
    if cfg["selection"].get("formation_window_convention") != "lookback":
        raise ConfigError("selection.formation_window_convention must be 'lookback' (approved convention)")
    ua = ca.get("unit_assessment")
    if not isinstance(ua, dict) or not 0 < ua.get("grid_p_strong", 0) < ua.get("grid_p_weak", 0) < ua.get("grid_p_other", 0) <= 1:
        raise ConfigError("corporate_actions.unit_assessment needs 0 < grid_p_strong < grid_p_weak < grid_p_other <= 1")
    if ca.get("spinoff_policy") != "flatten_before_ex":
        raise ConfigError("corporate_actions.spinoff_policy must be 'flatten_before_ex' (the only supported policy)")
    if ca.get("traded_price") != "reconstructed":
        raise ConfigError("corporate_actions.traded_price must be 'reconstructed'")
    if ca.get("dividend_inconsistency_action") not in {"flag", "rebuild_separate"}:
        raise ConfigError("corporate_actions.dividend_inconsistency_action must be 'flag' or 'rebuild_separate' "
                          "(never an in-place substitution of Yahoo data)")
    if ca.get("record_forced_exits") is not True:
        raise ConfigError("corporate_actions.record_forced_exits must be true (forced exits are reported separately)")
    if not isinstance(ca.get("exclude_pairs_with_spinoff_in_formation"), bool):
        raise ConfigError("corporate_actions.exclude_pairs_with_spinoff_in_formation must be a boolean")
    if not 0 < ca["integer_ratio_tolerance"] < 0.01:
        raise ConfigError("corporate_actions.integer_ratio_tolerance must be in (0, 0.01)")
    for key, lo in (("flatten_lead_days", 1), ("entry_blackout_days", 1), ("dividend_scale_min_dividends", 2)):
        if not isinstance(ca[key], int) or ca[key] < lo:
            raise ConfigError(f"corporate_actions.{key} must be an integer >= {lo}")
    if ca["entry_blackout_days"] < ca["flatten_lead_days"]:
        raise ConfigError("corporate_actions.entry_blackout_days must be >= flatten_lead_days")


def _validate_price_methodology(cfg: dict[str, Any]) -> None:
    pm = cfg["price_methodology"]
    allowed = {"close", "adj_close"}
    for key in ("signal_series", "return_series", "accounting_price"):
        if pm[key] not in allowed:
            raise ConfigError(f"price_methodology.{key} must be one of {sorted(allowed)}")
    if pm["accounting_price"] != "close":
        raise ConfigError(
            "price_methodology.accounting_price must be 'close': share counts need real "
            "(split-adjusted, not dividend-adjusted) prices"
        )
    if pm["signal_series"] != cfg["selection"]["price_series"]:
        raise ConfigError("selection.price_series must equal price_methodology.signal_series")
    if pm["dividend_cash_flows"] not in {"explicit", "none"}:
        raise ConfigError("price_methodology.dividend_cash_flows must be 'explicit' or 'none'")
    if pm["reconcile_tolerance_bps"] <= 0:
        raise ConfigError("price_methodology.reconcile_tolerance_bps must be positive")
    if pm["adjustment_convention"] not in {"auto", "prev_close", "ex_close"}:
        raise ConfigError("price_methodology.adjustment_convention must be auto | prev_close | ex_close")
    d = cfg["data"]
    if d["calendar"] != "reference_ticker":
        raise ConfigError("data.calendar must be 'reference_ticker' (no exchange-calendar package is used)")
    all_tickers = {t for v in cfg["universe"]["groups"].values() for t in v}
    if d["calendar_reference"] not in all_tickers:
        raise ConfigError("data.calendar_reference must be a universe ticker")
    q = d["quality"]
    for key in ("split_ratio_tolerance", "undeclared_split_tolerance", "undeclared_split_min_abs_return",
                "adjustment_tolerance_bps", "structural_residual_bps", "ohlc_tolerance",
                "special_dividend_yield_flag"):
        if not q[key] > 0:
            raise ConfigError(f"data.quality.{key} must be positive")
    if q["structural_residual_bps"] <= q["adjustment_tolerance_bps"]:
        raise ConfigError("structural_residual_bps must exceed adjustment_tolerance_bps")
    if q["undeclared_split_tolerance"] >= q["split_ratio_tolerance"]:
        raise ConfigError("undeclared_split_tolerance must be tighter than split_ratio_tolerance")
    if q["stale_price_run_days"] < 2:
        raise ConfigError("data.quality.stale_price_run_days must be >= 2")
    dl = cfg["data"]["download"]
    if dl["auto_adjust"]:
        raise ConfigError("data.download.auto_adjust must be false so both Close and Adj Close are kept")
    if not dl["actions"]:
        raise ConfigError("data.download.actions must be true (Dividends/Stock Splits are required)")
    needed = {"Close", "Adj Close", "Dividends", "Stock Splits"}
    if not needed.issubset(cfg["data"]["raw_columns"]):
        raise ConfigError(f"data.raw_columns must include {sorted(needed)}")
    if pm["signal_series"] == "adj_close" and not pm["use_log_prices"]:
        raise ConfigError(
            "adj_close must be used in logs: log makes every statistic invariant to the "
            "constant rescaling Yahoo applies to history at each new dividend"
        )


def _validate_selection(cfg: dict[str, Any]) -> None:
    sel = cfg["selection"]
    if sel["formation_window_days"] < 2 * sel["trading_window_days"]:
        raise ConfigError("formation_window_days should be at least twice trading_window_days")
    if not 0 < sel["min_abs_correlation"] < 1:
        raise ConfigError("selection.min_abs_correlation must be in (0, 1)")
    for key in ("adf_levels_pvalue_min", "adf_diff_pvalue_max", "kpss_levels_pvalue_max"):
        if not 0 < sel["i1_pretest"][key] < 1:
            raise ConfigError(f"selection.i1_pretest.{key} must be in (0, 1)")
    if sel["primary_test"] != "engle_granger":
        raise ConfigError("selection.primary_test must be 'engle_granger' (only test with p-values for FDR)")
    if sel["engle_granger"]["orderings"] not in {"both", "y_on_x"}:
        raise ConfigError("selection.engle_granger.orderings must be 'both' or 'y_on_x'")
    if sel["engle_granger"]["orderings"] == "both" and sel["engle_granger"]["ordering_adjustment"] != "bonferroni_2":
        raise ConfigError("Using both orderings requires ordering_adjustment 'bonferroni_2'")
    if sel["johansen"]["confidence"] not in (0.90, 0.95, 0.99):
        raise ConfigError("selection.johansen.confidence must be 0.90, 0.95 or 0.99")
    if sel["johansen"]["role"] not in {"confirmatory", "gate"}:
        raise ConfigError("selection.johansen.role must be 'confirmatory' or 'gate'")
    if sel["selection_rule"] not in SELECTION_RULES:
        raise ConfigError(f"selection.selection_rule must be one of {sorted(SELECTION_RULES)}")
    for rule in cfg["experiments"].get("selection_rules", []):
        if rule not in SELECTION_RULES:
            raise ConfigError(f"experiments.selection_rules contains unknown rule '{rule}'")
    if not 0 < sel["fdr_level"] < 1:
        raise ConfigError("selection.fdr_level must be in (0, 1)")
    if sel["multiple_testing"] not in MULTIPLE_TESTING:
        raise ConfigError(f"selection.multiple_testing must be one of {sorted(MULTIPLE_TESTING)}")
    if sel["fdr_denominator"] != "all_candidate_pairs":
        raise ConfigError("selection.fdr_denominator must be 'all_candidate_pairs' (screening is not inference)")
    if not 0 < sel["half_life_min_days"] < sel["half_life_max_days"]:
        raise ConfigError("Require 0 < half_life_min_days < half_life_max_days")
    if sel["max_pairs"] < 1 or sel["max_pairs_per_ticker"] < 1:
        raise ConfigError("selection.max_pairs and max_pairs_per_ticker must be >= 1")
    if sel["max_pairs"] < cfg["sizing"]["max_simultaneous_pairs"]:
        raise ConfigError("selection.max_pairs (candidate pool) must be >= sizing.max_simultaneous_pairs")
    if sel["formation_window_days"] <= cfg["hedge_ratio"]["rolling_window_days"]:
        raise ConfigError("rolling hedge window must be shorter than the formation window")


def _validate_sizing_and_costs(cfg: dict[str, Any]) -> None:
    sz = cfg["sizing"]
    if sz["initial_capital"] <= 0:
        raise ConfigError("sizing.initial_capital must be positive")
    for key in ("max_gross_per_pair_fraction", "max_gross_exposure_fraction",
                "max_net_exposure_fraction", "max_single_name_gross_fraction"):
        if not 0 < sz[key] <= 5:
            raise ConfigError(f"sizing.{key} must be in (0, 5]")
    if sz["max_gross_per_pair_fraction"] > sz["max_gross_exposure_fraction"]:
        raise ConfigError("max_gross_per_pair_fraction cannot exceed max_gross_exposure_fraction")
    if sz["max_net_exposure_fraction"] > sz["max_gross_exposure_fraction"]:
        raise ConfigError("max_net_exposure_fraction cannot exceed max_gross_exposure_fraction")
    if sz["max_simultaneous_pairs"] < 1 or sz["max_pairs_per_ticker"] < 1:
        raise ConfigError("max_simultaneous_pairs and max_pairs_per_ticker must be >= 1")
    if sz["max_pairs_per_ticker"] > sz["max_simultaneous_pairs"]:
        raise ConfigError("max_pairs_per_ticker cannot exceed max_simultaneous_pairs")
    if sz["min_trade_notional"] < 0:
        raise ConfigError("sizing.min_trade_notional must be non-negative")
    choices = {
        "sizing_base": {"current_equity", "initial_capital"},
        "allocation_scheme": {"equal_gross", "inverse_spread_vol"},
        "capacity_policy": {"skip", "scale_down"},
        "entry_priority": {"selection_rank", "abs_zscore"},
        "hedge_ratio_in_position": {"frozen_at_entry", "rebalance_daily"},
        "exit_signal_spread": {"frozen_at_entry"},
        "deselected_position_policy": {"run_to_exit", "close_at_next_execution"},
        "period_boundary_policy": {"flatten"},
        "reentry_same_pair": {"allowed", "disallowed"},
    }
    for key, allowed in choices.items():
        if sz[key] not in allowed:
            raise ConfigError(f"sizing.{key} must be one of {sorted(allowed)}")
    for pol in cfg["experiments"].get("deselected_position_policies", []):
        if pol not in choices["deselected_position_policy"]:
            raise ConfigError(f"experiments.deselected_position_policies contains unknown policy '{pol}'")
    if sz["capital_recycling_lag_days"] < 0:
        raise ConfigError("sizing.capital_recycling_lag_days must be >= 0")
    c = cfg["costs"]
    if c["commission_bps_per_side"] < 0 or c["slippage_bps_per_side"] < 0:
        raise ConfigError("Costs must be non-negative")
    if any(x < 0 for x in c["scenarios_bps_per_side"]):
        raise ConfigError("costs.scenarios_bps_per_side must be non-negative")
