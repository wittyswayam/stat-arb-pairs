"""Phase 4 baseline-only configuration: loading, validation, hashing (roadmap T1; D05 Option B, D23).

The Phase 4 file is separate from ``config/config.yaml`` (never modified). Validation is a strict ALLOW-LIST (audit MJ-2):

* the file may contain exactly the sections and keys of ``REQUIRED`` and nothing else: unknown, renamed, additional or
  unregistered keys (grids, sweeps, scenarios, experiments, bootstrap, ...) are rejected, as are duplicate YAML keys;
* every value is a single scalar; every value that can affect a reported result is PINNED: either equal to the
  pre-registered ``config.yaml`` value (``PREREGISTERED``) or to a constant fixed here by the approved Revision 4 (``PINNED``);
* the cross-check against ``config.yaml`` is MANDATORY (a ``None`` base config is an error, never a silent skip);
* the approved file itself is anchored by ``APPROVED_PHASE4_CONFIG_SHA256`` in this source file, independent of
  ``config/phase4.yaml.sha256``, so editing the YAML and its ``.sha256`` together is detected.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PHASE4_PATH = Path(__file__).resolve().parents[3] / "config" / "phase4.yaml"
# SHA-256 of the approved Revision 4 baseline file ``config/phase4.yaml`` (anchor independent of ``phase4.yaml.sha256``).
APPROVED_PHASE4_CONFIG_SHA256 = "8f78b6a0449207bb1cf4fd49ad7e6fe94f9c5f73ef9a03e58b627959f5353069"
FORBIDDEN_TOP_LEVEL = ("experiments", "hedge_ratio", "selection", "universe", "universes", "benchmarks")
REQUIRED = {
    "phase4": ("scope", "universes", "pool_file", "coef_file", "windows_file", "forced_exit_file",
               "dividend_status_file", "output_dir"),
    "signal": ("zscore_window", "entry_z", "exit_z", "stop_loss_z", "max_holding_days", "cooldown_days_after_stop"),
    "sizing": ("initial_capital", "max_gross_per_pair_fraction", "max_gross_exposure_fraction",
               "max_simultaneous_pairs", "max_net_exposure_fraction", "max_single_name_gross_fraction",
               "max_pairs_per_ticker", "min_trade_notional"),
    "execution": ("execution_lag_days", "fill_price", "short_borrow_bps_annual", "borrow_day_count"),
    "costs": ("commission_bps_per_side", "slippage_bps_per_side"),
    "corporate_actions": ("flatten_lead_days", "entry_blackout_days"),
    "missing_data": ("max_consecutive_missing_sessions",),
    "reconciliation": ("tolerance_bps", "convention"),
    "evaluation": ("trading_days_per_year", "risk_free_rate_annual", "sortino_mar_annual", "min_trades_meaningful",
                   "min_clusters_meaningful", "newey_west_lag", "causal_beta_lookback_sessions"),
}
# (phase4 section, key) -> path in the pre-registered config.yaml
PREREGISTERED = {
    ("signal", "zscore_window"): ("signal", "zscore_window"),
    ("signal", "entry_z"): ("signal", "entry_z"),
    ("signal", "exit_z"): ("signal", "exit_z"),
    ("signal", "stop_loss_z"): ("signal", "stop_loss_z"),
    ("signal", "max_holding_days"): ("signal", "max_holding_days"),
    ("signal", "cooldown_days_after_stop"): ("signal", "cooldown_days_after_stop"),
    ("sizing", "initial_capital"): ("sizing", "initial_capital"),
    ("sizing", "max_gross_per_pair_fraction"): ("sizing", "max_gross_per_pair_fraction"),
    ("sizing", "max_gross_exposure_fraction"): ("sizing", "max_gross_exposure_fraction"),
    ("sizing", "max_simultaneous_pairs"): ("sizing", "max_simultaneous_pairs"),
    ("sizing", "max_net_exposure_fraction"): ("sizing", "max_net_exposure_fraction"),
    ("sizing", "max_single_name_gross_fraction"): ("sizing", "max_single_name_gross_fraction"),
    ("sizing", "max_pairs_per_ticker"): ("sizing", "max_pairs_per_ticker"),
    ("sizing", "min_trade_notional"): ("sizing", "min_trade_notional"),
    ("execution", "execution_lag_days"): ("execution", "execution_lag_days"),
    ("execution", "fill_price"): ("execution", "fill_price"),
    ("execution", "short_borrow_bps_annual"): ("execution", "short_borrow_bps_annual"),
    ("costs", "commission_bps_per_side"): ("costs", "commission_bps_per_side"),
    ("costs", "slippage_bps_per_side"): ("costs", "slippage_bps_per_side"),
    ("corporate_actions", "flatten_lead_days"): ("corporate_actions", "flatten_lead_days"),
    ("corporate_actions", "entry_blackout_days"): ("corporate_actions", "entry_blackout_days"),
    ("reconciliation", "tolerance_bps"): ("price_methodology", "reconcile_tolerance_bps"),
    ("evaluation", "trading_days_per_year"): ("evaluation", "trading_days_per_year"),
    ("evaluation", "risk_free_rate_annual"): ("evaluation", "risk_free_rate_annual"),
    ("evaluation", "sortino_mar_annual"): ("evaluation", "sortino_mar_annual"),
}


# Values fixed by the approved Revision 4 that have no counterpart in ``config.yaml`` (exact equality, any file).
PINNED = {
    ("phase4", "scope"): "baseline_only",
    ("phase4", "pool_file"): "results/phase3b/candidate_pool.csv",
    ("phase4", "coef_file"): "results/phase3b/economic_filters.csv",
    ("phase4", "windows_file"): "results/tables/phase2_windows_lookback.csv",
    ("phase4", "forced_exit_file"): "results/tables/phase2_forced_exit_schedule.csv",
    ("phase4", "dividend_status_file"): "results/tables/phase2_dividend_units_status.csv",
    ("phase4", "output_dir"): "results/phase4",
    ("execution", "borrow_day_count"): "ACT/365",                      # D13
    ("missing_data", "max_consecutive_missing_sessions"): 3,           # D15b
    ("signal", "max_holding_days"): 60,                                # D08a
    ("reconciliation", "convention"): "prev_close",                    # D4 (fitted for all 22 selected tickers)
    ("evaluation", "min_trades_meaningful"): 30,                       # D18
    ("evaluation", "min_clusters_meaningful"): 10,                     # D18
    ("evaluation", "newey_west_lag"): 5,                               # E1 item 4
    ("evaluation", "causal_beta_lookback_sessions"): 252,              # E1 item 5
}
PINNED_UNIVERSES = ["expanded", "primary"]


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (``yaml.safe_load`` silently keeps the last one)."""


def _no_duplicate_keys(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    seen = set()
    for key_node, _ in node.value:
        k = loader.construct_object(key_node, deep=deep)
        if k in seen:
            raise Phase4ConfigError(f"duplicate YAML key `{k}` (line {key_node.start_mark.line + 1})")
        seen.add(k)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys)


class Phase4ConfigError(ValueError):
    """Raised when a Phase 4 configuration is missing fields, carries Phase 6 blocks or departs from the baseline."""


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_approved_hash(path: str | Path) -> str:
    """The file must be byte-identical to the approved baseline anchored in this source file (not in a sidecar file)."""
    h = sha256_file(path)
    if h != APPROVED_PHASE4_CONFIG_SHA256:
        raise Phase4ConfigError(f"{path} (sha256 {h}) is not the approved Revision 4 baseline configuration "
                                f"({APPROVED_PHASE4_CONFIG_SHA256}); editing the file and its .sha256 together is not an approval")
    return h


def load_phase4_config(path: str | Path | None = None, base_config: dict | None = None, *,
                       require_approved_hash: bool = True) -> dict[str, Any]:
    """Load and validate. ``base_config`` (the pre-registered config.yaml) is mandatory; the anchored hash is enforced."""
    if base_config is None:
        raise Phase4ConfigError("the pre-registered config.yaml cross-check is mandatory: base_config must be supplied")
    p = Path(path) if path is not None else DEFAULT_PHASE4_PATH
    if not p.is_file():
        raise Phase4ConfigError(f"Phase 4 config not found: {p}")
    if require_approved_hash:
        verify_approved_hash(p)
    cfg = yaml.load(p.read_text(encoding="utf-8"), Loader=_StrictLoader)
    if not isinstance(cfg, dict):
        raise Phase4ConfigError("Phase 4 config root must be a mapping")
    validate_phase4_config(cfg, base_config)
    return cfg


def validate_phase4_config(cfg: dict[str, Any], base_config: dict[str, Any] | None) -> None:
    """Reject anything that is not the baseline-only Phase 4 configuration (F10, D05, D13, D16; audit MJ-2 allow-list)."""
    if base_config is None:
        raise Phase4ConfigError("the pre-registered config.yaml cross-check is mandatory: base_config must be supplied")
    if "experiments" in cfg:
        raise Phase4ConfigError("active `experiments` block is not allowed in Phase 4 (Phase 6 grids)")
    costs = cfg.get("costs", {}) if isinstance(cfg.get("costs"), dict) else {}
    if "scenarios_bps_per_side" in costs:
        raise Phase4ConfigError("`costs.scenarios_bps_per_side` is a Phase 6 cost-scenario grid and is not allowed")
    for k in FORBIDDEN_TOP_LEVEL:
        if k in cfg:
            raise Phase4ConfigError(f"top-level block `{k}` is not part of the Phase 4 baseline configuration")
    if isinstance(cfg.get("evaluation"), dict) and "bootstrap" in cfg["evaluation"]:
        raise Phase4ConfigError("`evaluation.bootstrap` is not part of the Phase 4 baseline (D19: no bootstrap)")
    # ---- strict allow-list: exactly these sections, exactly these keys (renamed or extra keys are rejected) ----------
    extra_sec = sorted(set(cfg) - set(REQUIRED))
    if extra_sec:
        raise Phase4ConfigError(f"unknown top-level section(s) {extra_sec}: only {sorted(REQUIRED)} are allowed")
    for sec, keys in REQUIRED.items():
        if not isinstance(cfg.get(sec), dict):
            raise Phase4ConfigError(f"missing section `{sec}`")
        for k in keys:
            if k not in cfg[sec]:
                raise Phase4ConfigError(f"missing key `{sec}.{k}`")
        extra = sorted(set(cfg[sec]) - set(keys))
        if extra:
            raise Phase4ConfigError(f"unknown key(s) in `{sec}`: {extra} (strict allow-list; grids, sweeps, scenarios and renamed keys are rejected)")
    # every leaf is a single scalar (the universe list is the one allowed list and is pinned below)
    for sec, keys in REQUIRED.items():
        for k in keys:
            v = cfg[sec][k]
            if (sec, k) == ("phase4", "universes"):
                continue
            if isinstance(v, (list, dict, set, tuple)) or v is None:
                raise Phase4ConfigError(f"`{sec}.{k}` must be a single scalar value, not a grid or container ({type(v).__name__})")
    uni = cfg["phase4"]["universes"]
    if not (isinstance(uni, list) and all(isinstance(u, str) for u in uni) and sorted(uni) == PINNED_UNIVERSES):
        raise Phase4ConfigError("universes must be exactly the list [primary, expanded], run separately (D04)")
    for (sec, key), want in PINNED.items():
        got = cfg[sec][key]
        if _is_number(want) != _is_number(got) or got != want:
            raise Phase4ConfigError(f"`{sec}.{key}` = {got!r} differs from the approved Revision 4 value {want!r}")
    for (sec, key), path in PREREGISTERED.items():
        ref: Any = base_config
        for part in path:
            ref = ref[part]
        got = cfg[sec][key]
        if _is_number(ref) != _is_number(got) or got != ref:
            raise Phase4ConfigError(
                f"`{sec}.{key}` = {got!r} differs from the pre-registered config.yaml value {ref!r}")
    # no list/dict where a single baseline value is required (a grid in disguise)
    for (sec, key) in PREREGISTERED:
        if isinstance(cfg[sec][key], (list, dict)):
            raise Phase4ConfigError(f"`{sec}.{key}` must be a single value, not a grid")
    if cfg["phase4"]["scope"] != "baseline_only":
        raise Phase4ConfigError("phase4.scope must be 'baseline_only'")
    if sorted(cfg["phase4"]["universes"]) != ["expanded", "primary"]:
        raise Phase4ConfigError("universes must be exactly primary and expanded, run separately (D04)")
    if cfg["execution"]["borrow_day_count"] != "ACT/365":
        raise Phase4ConfigError("borrow day count must be ACT/365 (D13)")
    if cfg["execution"]["execution_lag_days"] != 1 or cfg["execution"]["fill_price"] != "close":
        raise Phase4ConfigError("execution must be next-session close (D09a)")
    if int(cfg["missing_data"]["max_consecutive_missing_sessions"]) != 3:
        raise Phase4ConfigError("K must be 3 (D15b)")
    if int(cfg["signal"]["max_holding_days"]) != 60:
        raise Phase4ConfigError("max_holding_days must be 60 under the B3 convention (D08a)")
