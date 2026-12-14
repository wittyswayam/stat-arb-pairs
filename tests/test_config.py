"""Tests for configuration loading and validation."""
from __future__ import annotations

import copy
import logging

import pandas as pd
import pytest

from statarb.config import (
    ConfigError,
    get_period,
    get_universe_tickers,
    load_config,
    validate_config,
)
from statarb.logging_utils import get_logger, setup_logging


@pytest.fixture()
def cfg():
    return load_config()


def test_default_config_loads_and_validates(cfg):
    assert cfg["project"]["seed"] == 42


def test_brief_thresholds_are_the_defaults(cfg):
    assert cfg["signal"]["entry_z"] == 2.0
    assert cfg["signal"]["exit_z"] == 0.5


def test_periods_are_chronological(cfg):
    tr, va, te = (get_period(cfg, n) for n in ("train", "validation", "test"))
    assert tr[1] < va[0] and va[1] < te[0]


def test_universe_has_no_duplicates_and_enough_names(cfg):
    tickers = get_universe_tickers(cfg)
    assert len(tickers) == len(set(tickers))
    assert len(tickers) >= 50


def test_missing_file_raises():
    with pytest.raises(ConfigError):
        load_config("does_not_exist.yaml")


def test_missing_section_raises(cfg):
    bad = copy.deepcopy(cfg)
    del bad["costs"]
    with pytest.raises(ConfigError, match="Missing config sections"):
        validate_config(bad)


def test_overlapping_periods_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["periods"]["validation"]["start"] = "2017-06-01"
    with pytest.raises(ConfigError, match="non-overlapping"):
        validate_config(bad)


def test_data_range_must_cover_periods(cfg):
    bad = copy.deepcopy(cfg)
    bad["data"]["end_date"] = "2023-01-01"
    with pytest.raises(ConfigError, match="test period"):
        validate_config(bad)


def test_inverted_thresholds_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["signal"]["exit_z"] = 2.5
    with pytest.raises(ConfigError, match="exit_z < entry_z"):
        validate_config(bad)


def test_zero_execution_lag_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["execution"]["execution_lag_days"] = 0
    with pytest.raises(ConfigError, match="look-ahead"):
        validate_config(bad)


def test_ticker_in_two_groups_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["universe"]["groups"]["banks"].append("XOM")  # XOM already in energy
    with pytest.raises(ConfigError, match="appears in both"):
        validate_config(bad)


def test_pair_allocation_cannot_exceed_gross_cap(cfg):
    bad = copy.deepcopy(cfg)
    bad["sizing"]["max_gross_per_pair_fraction"] = 1.5
    with pytest.raises(ConfigError, match="cannot exceed max_gross_exposure_fraction"):
        validate_config(bad)


def test_net_cap_cannot_exceed_gross_cap(cfg):
    bad = copy.deepcopy(cfg)
    bad["sizing"]["max_net_exposure_fraction"] = 1.5
    with pytest.raises(ConfigError, match="max_net_exposure_fraction"):
        validate_config(bad)


def test_unknown_overlap_policy_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["sizing"]["deselected_position_policy"] = "ignore"
    with pytest.raises(ConfigError, match="deselected_position_policy"):
        validate_config(bad)


def test_candidate_pool_must_fill_position_slots(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["max_pairs"] = 5  # fewer candidates than the 10 slots
    with pytest.raises(ConfigError, match="candidate pool"):
        validate_config(bad)


def test_portfolio_limits_match_brief_requirements(cfg):
    sz = cfg["sizing"]
    for key in ("max_gross_per_pair_fraction", "max_gross_exposure_fraction",
                "max_simultaneous_pairs", "max_pairs_per_ticker", "capacity_policy",
                "deselected_position_policy", "period_boundary_policy"):
        assert key in sz


def test_primary_test_must_be_engle_granger(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["primary_test"] = "johansen"
    with pytest.raises(ConfigError, match="only test with p-values"):
        validate_config(bad)


def test_unknown_selection_rule_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["selection_rule"] = "all_tests_must_agree"
    with pytest.raises(ConfigError, match="selection_rule"):
        validate_config(bad)


def test_default_rule_does_not_require_all_tests_to_agree(cfg):
    sel = cfg["selection"]
    assert sel["selection_rule"] == "eg_fdr"
    assert sel["johansen"]["role"] == "confirmatory"
    assert sel["i1_pretest"]["kpss_gates_i1"] is False


def test_fdr_denominator_must_count_all_candidates(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["fdr_denominator"] = "screened_pairs"
    with pytest.raises(ConfigError, match="all_candidate_pairs"):
        validate_config(bad)


def test_both_orderings_require_bonferroni_adjustment(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["engle_granger"]["ordering_adjustment"] = "none"
    with pytest.raises(ConfigError, match="bonferroni_2"):
        validate_config(bad)


def test_download_must_keep_raw_and_adjusted_close(cfg):
    bad = copy.deepcopy(cfg)
    bad["data"]["download"]["auto_adjust"] = True
    with pytest.raises(ConfigError, match="auto_adjust"):
        validate_config(bad)


def test_dividends_and_splits_must_be_downloaded(cfg):
    bad = copy.deepcopy(cfg)
    bad["data"]["download"]["actions"] = False
    with pytest.raises(ConfigError, match="actions"):
        validate_config(bad)


def test_accounting_price_must_be_unadjusted_for_dividends(cfg):
    bad = copy.deepcopy(cfg)
    bad["price_methodology"]["accounting_price"] = "adj_close"
    with pytest.raises(ConfigError, match="accounting_price"):
        validate_config(bad)


def test_adjusted_prices_must_be_used_in_logs(cfg):
    bad = copy.deepcopy(cfg)
    bad["price_methodology"]["use_log_prices"] = False
    with pytest.raises(ConfigError, match="log"):
        validate_config(bad)


def test_selection_price_series_matches_signal_series(cfg):
    bad = copy.deepcopy(cfg)
    bad["selection"]["price_series"] = "close"
    with pytest.raises(ConfigError, match="price_series"):
        validate_config(bad)


def test_walk_forward_windows_unchanged_from_v1(cfg):
    assert cfg["selection"]["formation_window_days"] == 504
    assert cfg["selection"]["trading_window_days"] == 126
    assert cfg["periods"]["train"] == {"start": "2010-01-01", "end": "2017-12-31"}
    assert cfg["periods"]["validation"] == {"start": "2018-01-01", "end": "2020-12-31"}
    assert cfg["periods"]["test"] == {"start": "2021-01-01", "end": "2025-12-31"}


def test_get_period_unknown_name(cfg):
    with pytest.raises(ConfigError):
        get_period(cfg, "holdout")


def test_get_period_returns_timestamps(cfg):
    s, e = get_period(cfg, "test")
    assert isinstance(s, pd.Timestamp) and s < e


def test_logging_setup_is_idempotent(cfg, tmp_path):
    logger = setup_logging(cfg, project_root=tmp_path)
    n_handlers = len(logger.handlers)
    logger = setup_logging(cfg, project_root=tmp_path)
    assert len(logger.handlers) == n_handlers
    get_logger("tests").info("hello")
    assert (tmp_path / cfg["paths"]["log_dir"] / cfg["logging"]["file"]).exists()
    assert logging.getLogger("statarb").level == logging.INFO
