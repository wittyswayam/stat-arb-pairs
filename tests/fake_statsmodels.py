"""STAND-IN statsmodels functions for MOCK tests of our parsing / orchestration code only.

They return deterministic numbers derived from the input and carry NO statistical meaning. Any test using them is
a plumbing test; none of its numbers is evidence about cointegration. Real statistical behaviour is tested only in the
`requires_statsmodels` tests, which run when statsmodels is installed.
"""
from __future__ import annotations

import types

import numpy as np


def _u(*arrays) -> float:
    s = sum(float(np.sum(np.asarray(a, float))) for a in arrays)
    return float(abs(np.sin(s * 12.9898) * 43758.5453) % 1.0) or 0.5


def adfuller(x, regression="c", autolag="aic"):
    p = _u(x)
    return (-3.0 * p, p, 2, len(x) - 3, {"1%": -3.4, "5%": -2.9, "10%": -2.6}, 1.0)


def kpss(x, regression="c", nlags="auto"):
    p = _u(x, 1)
    return (0.5 * p, p, 8, {"10%": 0.347, "5%": 0.463, "2.5%": 0.574, "1%": 0.739})


def coint(y0, y1, trend="c", method="aeg", maxlag=None, autolag="aic", return_results=None):
    p = _u(y0, y1 * 2)
    return (-4.0 * p, p, np.array([-3.9, -3.3, -3.0]))


def coint_johansen(endog, det_order=0, k_ar_diff=1):
    u = _u(endog)
    return types.SimpleNamespace(
        lr1=np.array([20.0 + 10 * u, 2.0]), cvt=np.array([[13.4, 15.5, 19.9], [2.7, 3.8, 6.6]]),
        lr2=np.array([18.0 + 10 * u, 2.0]), cvm=np.array([[12.3, 14.3, 18.5], [2.7, 3.8, 6.6]]),
        evec=np.array([[1.0, -0.2], [-1.5 - u, 0.3]]), eig=np.array([0.05, 0.002]))


def install(monkeypatch) -> None:
    from statarb.stats import cointegration, integration, johansen
    monkeypatch.setattr(integration, "_adfuller", lambda: adfuller)
    monkeypatch.setattr(integration, "_kpss", lambda: kpss)
    monkeypatch.setattr(cointegration, "_coint", lambda: coint)
    monkeypatch.setattr(johansen, "_coint_johansen", lambda: coint_johansen)
