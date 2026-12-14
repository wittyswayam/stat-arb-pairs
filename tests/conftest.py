"""Shared pytest configuration.

* Tests marked ``requires_statsmodels`` are skipped (not failed) when
  statsmodels is not importable, and the skip reason says so.
* Tests marked ``network`` only run with ``pytest --run-network``.
"""
from __future__ import annotations

import importlib.util

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-network", action="store_true", default=False,
                     help="run tests that need internet access")


def pytest_collection_modifyitems(config, items):
    have_sm = importlib.util.find_spec("statsmodels") is not None
    for item in items:
        if "requires_statsmodels" in item.keywords and not have_sm:
            item.add_marker(pytest.mark.skip(reason="statsmodels is not installed"))
        if "network" in item.keywords and not config.getoption("--run-network"):
            item.add_marker(pytest.mark.skip(reason="needs --run-network"))
