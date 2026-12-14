"""T1: baseline-only Phase 4 configuration (D05 Option B, D13, D16, F10)."""
import copy
import hashlib
from pathlib import Path

import pytest
import yaml

from statarb.config import load_config
from statarb.strategy.phase4_config import (DEFAULT_PHASE4_PATH, Phase4ConfigError, load_phase4_config,
                                            validate_phase4_config)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def base():
    return load_config()


@pytest.fixture()
def p4():
    return yaml.safe_load(DEFAULT_PHASE4_PATH.read_text())


def test_shipped_config_valid_and_matches_preregistered(base):
    cfg = load_phase4_config(base_config=base)
    assert cfg["costs"]["commission_bps_per_side"] + cfg["costs"]["slippage_bps_per_side"] == 5.5
    assert cfg["execution"]["short_borrow_bps_annual"] == 50.0


def test_frozen_hash_file_matches():
    rec = (ROOT / "config" / "phase4.yaml.sha256").read_text().split()[0]
    assert rec == hashlib.sha256(DEFAULT_PHASE4_PATH.read_bytes()).hexdigest()


def test_verbatim_config_yaml_copy_is_rejected(base):
    with pytest.raises(Phase4ConfigError):
        validate_phase4_config(copy.deepcopy(base), base)


def test_verbatim_copy_without_experiments_still_rejected_for_scenarios(base):
    cfg = copy.deepcopy(base)
    cfg.pop("experiments")
    with pytest.raises(Phase4ConfigError, match="scenarios"):
        validate_phase4_config(cfg, base)


def test_active_experiments_block_rejected(p4, base):
    p4["experiments"] = {"thresholds": {"entry_z": [1.5, 2.0]}}
    with pytest.raises(Phase4ConfigError, match="experiments"):
        validate_phase4_config(p4, base)


def test_cost_scenario_grid_rejected(p4, base):
    p4["costs"]["scenarios_bps_per_side"] = [0.0, 5.0]
    with pytest.raises(Phase4ConfigError, match="scenarios"):
        validate_phase4_config(p4, base)


def test_bootstrap_block_rejected(p4, base):
    p4["evaluation"]["bootstrap"] = {"n_resamples": 2000}
    with pytest.raises(Phase4ConfigError, match="bootstrap"):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("sec,key", [("costs", "slippage_bps_per_side"), ("signal", "entry_z"),
                                     ("execution", "short_borrow_bps_annual"), ("sizing", "max_net_exposure_fraction")])
def test_grid_in_place_of_value_rejected(p4, base, sec, key):
    p4[sec][key] = [p4[sec][key], 2 * p4[sec][key]]
    with pytest.raises(Phase4ConfigError, match="grid"):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("sec,key,val", [("costs", "slippage_bps_per_side", 7.0), ("signal", "entry_z", 2.5),
                                         ("execution", "short_borrow_bps_annual", 100.0)])
def test_departure_from_preregistered_value_rejected(p4, base, sec, key, val):
    p4[sec][key] = val
    with pytest.raises(Phase4ConfigError, match="pre-registered"):
        validate_phase4_config(p4, base)


def test_missing_key_and_bad_policy_values_rejected(p4, base):
    q = copy.deepcopy(p4); del q["costs"]["commission_bps_per_side"]
    with pytest.raises(Phase4ConfigError, match="missing key"):
        validate_phase4_config(q, base)
    for sec, key, val in [("execution", "borrow_day_count", "ACT/360"), ("missing_data", "max_consecutive_missing_sessions", 2),
                          ("signal", "max_holding_days", 61)]:
        q = copy.deepcopy(p4); q[sec][key] = val
        with pytest.raises(Phase4ConfigError):
            validate_phase4_config(q, base)


def test_original_config_untouched_by_phase4_module(base):
    assert "experiments" in base and "scenarios_bps_per_side" in base["costs"]   # config.yaml keeps its Phase 6 blocks


# ---- audit MJ-2: strict allow-list, pinned values, mandatory base, anchored hash, adversarial edits ---------------------
from statarb.strategy.phase4_config import APPROVED_PHASE4_CONFIG_SHA256, REQUIRED, verify_approved_hash


def test_anchor_constant_equals_shipped_file_and_sidecar():
    assert APPROVED_PHASE4_CONFIG_SHA256 == hashlib.sha256(DEFAULT_PHASE4_PATH.read_bytes()).hexdigest()
    assert APPROVED_PHASE4_CONFIG_SHA256 == (ROOT / "config" / "phase4.yaml.sha256").read_text().split()[0]
    assert verify_approved_hash(DEFAULT_PHASE4_PATH) == APPROVED_PHASE4_CONFIG_SHA256


@pytest.mark.parametrize("sec,extra", [
    ("signal", {"entry_z_grid": [1.5, 2.0, 2.5]}), ("signal", {"entry_z_sweep": 2.5}), ("costs", {"slippage_sweep": [0, 5, 10]}),
    ("costs", {"scenarios": [0.0, 5.0]}), ("sizing", {"max_gross_per_pair_fraction_grid": [0.05, 0.1]}),
    ("execution", {"short_borrow_grid": [25, 50, 100]}), ("evaluation", {"bootstrap_resamples": 2000}),
    ("evaluation", {"extra_metric": 1}), ("phase4", {"experiments_enabled": False}), ("missing_data", {"retry": 1}),
    ("reconciliation", {"tolerance_grid": [1, 5]}), ("corporate_actions", {"blackout_grid": [3, 5]})])
def test_unknown_or_additional_key_in_any_section_is_rejected(p4, base, sec, extra):
    p4[sec].update(extra)
    with pytest.raises(Phase4ConfigError, match="unknown key"):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("block", [{"sweep": {"entry_z": [1, 2]}}, {"scenarios": [1]}, {"grid": []}, {"experiments_disabled": True},
                                   {"hedge": {}}, {"phase6": {"enabled": False}}])
def test_unknown_top_level_section_is_rejected(p4, base, block):
    p4.update(block)
    with pytest.raises(Phase4ConfigError):
        validate_phase4_config(p4, base)


def test_renamed_key_is_rejected_as_missing_and_unknown(p4, base):
    p4["signal"]["entry_threshold"] = p4["signal"].pop("entry_z")
    with pytest.raises(Phase4ConfigError, match="missing key"):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("sec,key,val", [
    ("evaluation", "min_trades_meaningful", 1), ("evaluation", "min_clusters_meaningful", 1), ("evaluation", "newey_west_lag", 0),
    ("evaluation", "newey_west_lag", 10), ("evaluation", "causal_beta_lookback_sessions", 20),
    ("reconciliation", "convention", "ex_close"), ("missing_data", "max_consecutive_missing_sessions", 4),
    ("phase4", "pool_file", "results/phase3b/other_pool.csv"), ("phase4", "coef_file", "results/phase3b/other.csv"),
    ("phase4", "windows_file", "results/tables/other.csv"), ("phase4", "forced_exit_file", "x.csv"),
    ("phase4", "dividend_status_file", "x.csv"), ("phase4", "output_dir", "results/phase4_alt"), ("phase4", "scope", "sweep"),
    ("evaluation", "trading_days_per_year", 260), ("evaluation", "risk_free_rate_annual", 0.02), ("signal", "max_holding_days", 61),
    ("execution", "borrow_day_count", "ACT/360")])
def test_every_result_affecting_parameter_is_pinned(p4, base, sec, key, val):
    p4[sec][key] = val
    with pytest.raises(Phase4ConfigError):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("sec,key", [("execution", "execution_lag_days"), ("sizing", "max_pairs_per_ticker"),
                                     ("missing_data", "max_consecutive_missing_sessions")])
def test_boolean_is_not_accepted_in_place_of_an_integer(p4, base, sec, key):
    p4[sec][key] = True                                    # True == 1 in Python; a numeric parameter must really be numeric
    with pytest.raises(Phase4ConfigError):
        validate_phase4_config(p4, base)


@pytest.mark.parametrize("sec,key", [("signal", "entry_z"), ("evaluation", "newey_west_lag"), ("phase4", "pool_file")])
def test_null_or_list_in_place_of_a_scalar_is_rejected(p4, base, sec, key):
    for bad in (None, [p4[sec][key]], {"a": 1}):
        q = copy.deepcopy(p4)
        q[sec][key] = bad
        with pytest.raises(Phase4ConfigError):
            validate_phase4_config(q, base)


def test_universe_list_must_be_exactly_primary_and_expanded(p4, base):
    for bad in (["primary"], ["primary", "expanded", "extra"], "primary", None, ["primary", 1]):
        q = copy.deepcopy(p4)
        q["phase4"]["universes"] = bad
        with pytest.raises(Phase4ConfigError):
            validate_phase4_config(q, base)


def test_missing_base_config_is_an_error_everywhere(p4):
    with pytest.raises(Phase4ConfigError, match="mandatory"):
        validate_phase4_config(p4, None)
    with pytest.raises(Phase4ConfigError, match="mandatory"):
        load_phase4_config(DEFAULT_PHASE4_PATH, None)
    with pytest.raises(Phase4ConfigError, match="mandatory"):
        load_phase4_config()
    with pytest.raises(TypeError):
        validate_phase4_config(p4)                         # no default: the base config cannot be forgotten


def test_a_modified_value_is_not_accepted_even_when_base_is_supplied_and_hash_check_is_skipped(tmp_path, base):
    q = yaml.safe_load(DEFAULT_PHASE4_PATH.read_text())
    q["costs"]["slippage_bps_per_side"] = 6.0
    f = tmp_path / "phase4.yaml"
    f.write_text(yaml.safe_dump(q))
    with pytest.raises(Phase4ConfigError, match="pre-registered"):
        load_phase4_config(f, base, require_approved_hash=False)


def test_coordinated_edit_of_yaml_and_sidecar_hash_is_rejected_by_the_source_anchor(tmp_path, base):
    f = tmp_path / "phase4.yaml"
    f.write_text(DEFAULT_PHASE4_PATH.read_text() + "\n# harmless comment\n")                 # content change that validates
    sidecar = tmp_path / "phase4.yaml.sha256"
    sidecar.write_text(hashlib.sha256(f.read_bytes()).hexdigest() + "  phase4.yaml\n")      # the sidecar is "updated" too
    assert load_phase4_config(f, base, require_approved_hash=False)                          # the content itself is valid ...
    with pytest.raises(Phase4ConfigError, match="not the approved Revision 4"):              # ... but it is not the approved file
        load_phase4_config(f, base)
    with pytest.raises(Phase4ConfigError, match="not the approved Revision 4"):
        verify_approved_hash(f)


def test_duplicate_yaml_keys_are_rejected(tmp_path, base):
    f = tmp_path / "phase4.yaml"
    f.write_text(DEFAULT_PHASE4_PATH.read_text().replace("slippage_bps_per_side: 5.0", "slippage_bps_per_side: 5.0\n  slippage_bps_per_side: 0.0"))
    with pytest.raises(Phase4ConfigError, match="duplicate YAML key"):
        load_phase4_config(f, base, require_approved_hash=False)


def test_allow_list_matches_the_shipped_file_exactly(p4):
    assert {s: set(v) for s, v in p4.items()} == {s: set(k) for s, k in REQUIRED.items()}
