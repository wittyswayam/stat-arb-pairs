"""T2: spread, rolling z-score, warm-up convention (D07) and truncation (no look-ahead)."""
import numpy as np
import pandas as pd
import pytest

from statarb.strategy.zscore import rolling_z, spread_series, window_values

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _toy(n=700, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2009-01-02", periods=n)
    x = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    y = pd.Series(50 * np.exp(0.8 * np.log(x / 100) + rng.normal(0, 0.02, n)), idx)
    return y, x


def test_spread_definition_and_nan_policy():
    y, x = _toy()
    s = spread_series(y, x, 0.1, 0.9)
    assert s.iloc[5] == pytest.approx(np.log(y.iloc[5]) - 0.1 - 0.9 * np.log(x.iloc[5]))
    y2 = y.copy(); y2.iloc[10] = np.nan
    assert np.isnan(spread_series(y2, x, 0.1, 0.9).iloc[10])


def test_z_matches_hand_computation_ddof1_window_includes_t():
    y, x = _toy(); s = spread_series(y, x, 0.0, 0.8)
    z = rolling_z(s, 60)
    t = 200
    w = s.iloc[t - 59:t + 1].to_numpy()
    assert z.iloc[t] == pytest.approx((w[-1] - w.mean()) / w.std(ddof=1))
    assert np.isnan(z.iloc[58]) and np.isfinite(z.iloc[59])


def test_first_valid_z_at_tau0_uses_59_formation_plus_1_trading():
    y, x = _toy(); s = spread_series(y, x, 0.0, 0.8)
    tau0 = 504                                   # first trading session; formation = 0..503
    z = rolling_z(s, 60)
    wv = window_values(s, s.index[tau0])
    assert len(wv) == 60
    assert (wv.index < s.index[tau0]).sum() == 59 and wv.index[-1] == s.index[tau0]
    assert np.isfinite(z.iloc[tau0])
    # tau0 + 59: all 60 values are trading-window values (includes tau0 itself)
    w59 = window_values(s, s.index[tau0 + 59])
    assert (w59.index < s.index[tau0]).sum() == 0 and w59.index[0] == s.index[tau0]
    # tau0 + 58 still holds one formation value
    assert (window_values(s, s.index[tau0 + 58]).index < s.index[tau0]).sum() == 1


@pytest.mark.parametrize("k", [1, 20, 58])
def test_formation_value_counts_between_tau0_and_tau0_plus_59(k):
    y, x = _toy(); s = spread_series(y, x, 0.0, 0.8); tau0 = 504
    w = window_values(s, s.index[tau0 + k])
    assert (w.index < s.index[tau0]).sum() == 59 - k and (w.index >= s.index[tau0]).sum() == k + 1


def test_truncation_property_no_lookahead():
    y, x = _toy(); s = spread_series(y, x, 0.0, 0.8)
    full = rolling_z(s, 60)
    for cut in (80, 300, 560):
        trunc = rolling_z(s.iloc[:cut + 1], 60)
        pd.testing.assert_series_equal(trunc, full.iloc[:cut + 1])
    # first 60 sessions of a window: perturbing the future leaves earlier z unchanged
    s2 = s.copy(); s2.iloc[570:] += 5.0
    pd.testing.assert_series_equal(rolling_z(s2, 60).iloc[:570], full.iloc[:570])


def test_missing_value_makes_z_undefined_for_exactly_60_sessions_and_never_filled():
    y, x = _toy(); s = spread_series(y, x, 0.0, 0.8)
    s.iloc[300] = np.nan
    z = rolling_z(s, 60)
    assert z.iloc[300:360].isna().all() and np.isfinite(z.iloc[360]) and np.isfinite(z.iloc[299])


def test_constant_spread_has_undefined_z():
    s = pd.Series(1.0, index=pd.bdate_range("2020-01-01", periods=100))
    assert rolling_z(s, 60).isna().all()


def test_real_train02_window_dates_match_methodology_b2():
    close = pd.read_csv(ROOT / "data/processed/prices_signal_adj_close.csv", index_col=0, parse_dates=True)
    tau0 = close.index.get_loc(pd.Timestamp("2011-01-03"))
    s = spread_series(close["COST"], close["WMT"], 0.0, 2.0)
    w = window_values(s, "2011-01-03")
    assert w.index[0] == pd.Timestamp("2010-10-08") and w.index[-1] == pd.Timestamp("2011-01-03")
    assert (w.index <= pd.Timestamp("2010-12-31")).sum() == 59
    w59 = window_values(s, close.index[tau0 + 59])
    assert close.index[tau0 + 59] == pd.Timestamp("2011-03-29") and w59.index[0] == pd.Timestamp("2011-01-03")
