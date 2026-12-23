"""Daily baselines and the regime-value report (docs/REGIME_VALUE.md)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from regime_trader.daily import (
    above_sma,
    buy_and_hold,
    overlay,
    regime_score,
    regime_value,
    summarize,
    tsmom,
    vol_target,
)


def _close(n: int = 800, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(0.0003 + 0.01 * rng.standard_normal(n))), index=days)


@pytest.mark.parametrize("baseline", [buy_and_hold, vol_target, above_sma, tsmom])
def test_no_baseline_exposure_depends_on_a_future_close(baseline: Callable[[pd.Series], pd.Series]) -> None:
    close = _close()
    cut = 500
    changed = close.copy()
    changed.iloc[cut + 1 :] *= np.exp(np.random.default_rng(1).normal(0, 0.05, len(close) - cut - 1))
    pd.testing.assert_series_equal(baseline(close).iloc[: cut + 1], baseline(changed).iloc[: cut + 1])


def test_an_exposure_earns_nothing_until_it_has_been_traded() -> None:
    close = _close(20)
    exposure = pd.Series(0.0, index=close.index)
    exposure.iloc[5:] = 1.0  # decided at close 5, traded at close 6, earns day 7 on
    returns = overlay(close, exposure, delay=1, cost_bps=10.0)
    assert (returns.iloc[:7] == 0).all()
    assert returns.iloc[7] == pytest.approx(close.iloc[7] / close.iloc[6] - 1.0 - 0.001)  # less the cost


def test_buy_and_hold_summary_matches_the_index() -> None:
    close = _close()
    exposure = buy_and_hold(close)
    stats = summarize(overlay(close, exposure, delay=0, cost_bps=0.0).iloc[1:], exposure)
    years = (len(close) - 1) / 252
    assert stats["return"] == pytest.approx((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1)
    assert stats["exposure"] == 1.0
    assert stats["turnover"] == 0.0


def test_regime_value_separates_a_calm_state_from_a_volatile_one() -> None:
    rng = np.random.default_rng(2)
    regime = np.repeat(np.tile(["CALM", "STRESS"], 10), 50)  # 20 runs of 50 days
    vol = np.where(regime == "CALM", 0.005, 0.03)
    days = pd.bdate_range("2000-01-03", periods=len(regime))
    close = pd.Series(100.0 * np.exp(np.cumsum(vol * rng.standard_normal(len(regime)))), index=days)
    labels = pd.Series(regime, index=days)
    table = regime_value(labels, close)
    assert list(table.index) == ["CALM", "STRESS"]  # sorted by forward volatility
    fwd_vol, drawdown = table["fwd_vol_5d"].to_numpy(), table["p_dd5_21d"].to_numpy()  # rows: CALM, STRESS
    assert fwd_vol[1] > 3 * fwd_vol[0]
    assert drawdown[1] > drawdown[0]
    assert table["share"].sum() == pytest.approx(1.0)
    assert (table["mean_run_days"] == 50).all()
    assert np.allclose(table["runs_per_year"], 10 / (1000 / 252))


def test_regime_score_is_high_for_informative_states_and_near_zero_for_noise() -> None:
    rng = np.random.default_rng(3)
    regime = np.repeat(np.tile(["CALM", "STRESS"], 10), 50)
    vol = np.where(regime == "CALM", 0.005, 0.03)
    days = pd.bdate_range("2000-01-03", periods=len(regime))
    close = pd.Series(100.0 * np.exp(np.cumsum(vol * rng.standard_normal(len(regime)))), index=days)
    informed = regime_score(pd.Series(regime, index=days), close)
    noise = regime_score(pd.Series(rng.choice(["A", "B"], len(regime)), index=days), close)
    assert informed["states"] == 2
    assert informed["switches_per_year"] == pytest.approx(19 / (1000 / 252))
    assert informed["r2_fwd_vol_21d"] > 0.3  # forward windows straddle the switches
    assert abs(noise["r2_fwd_vol_21d"]) < 0.02
