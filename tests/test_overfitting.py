# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Overfitting checks and drawdown episodes (regime v2 Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import norm

from regime_trader.daily import drawdown_episodes
from regime_trader.metrics import bootstrap_sharpe_beats, deflated_sharpe, probability_of_overfitting


def _returns(n: int, mean: float, seed: int, sd: float = 0.01) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, n))


def test_one_trial_deflates_to_the_probabilistic_sharpe_ratio() -> None:
    returns = _returns(2000, 0.0005, seed=0)
    values = returns.to_numpy()
    sr = values.mean() / values.std(ddof=1)
    skew = float(stats.skew(values, bias=False))
    kurt = float(stats.kurtosis(values, fisher=False, bias=False))
    expected = norm.cdf(sr * np.sqrt(len(returns) - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2))
    assert deflated_sharpe(returns, n_trials=1, trial_sharpe_variance=0.0) == pytest.approx(expected)


def test_more_trials_deflate_more() -> None:
    returns = _returns(2000, 0.0008, seed=1)
    few, many = (deflated_sharpe(returns, n, trial_sharpe_variance=0.02**2) for n in (2, 100))
    assert many < few


def test_pbo_is_high_for_noise_and_low_for_a_real_edge() -> None:
    noise = pd.DataFrame({k: _returns(3200, 0.0, seed=k) for k in range(8)})
    noise -= noise.mean()  # no trial has any edge over the full sample: in-sample winners are pure luck
    edge = noise.copy()
    edge[0] = _returns(3200, 0.002, seed=99)
    assert probability_of_overfitting(noise, n_blocks=8) > 0.5
    assert probability_of_overfitting(edge, n_blocks=8) < 0.05


def test_the_bootstrap_prefers_the_series_with_the_edge() -> None:
    benchmark = _returns(3000, 0.0002, seed=2)
    better = benchmark + 0.0005
    assert bootstrap_sharpe_beats(better, benchmark, draws=200) > 0.95
    assert bootstrap_sharpe_beats(benchmark, better, draws=200) < 0.05


def test_episodes_find_each_drawdown_and_what_the_overlay_did() -> None:
    days = pd.bdate_range("2010-01-04", periods=300)
    path = np.concatenate([np.linspace(100, 120, 100), np.linspace(120, 90, 50), np.linspace(90, 130, 150)])
    close = pd.Series(path, index=days)
    exposure = pd.Series(1.0, index=days)
    exposure.iloc[110:160] = 0.0  # out from day 110 to 159
    table = drawdown_episodes(close, exposure, delay=1, cost_bps=0.0)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["peak"] == days[100].date()  # the path's two segments both touch 120
    assert row["trough"] == days[149].date()
    assert row["spy_drawdown"] == pytest.approx(0.25)
    assert row["exit_days"] == 12  # decided on day 110, held from day 112
    assert row["reentry_days"] == 13  # decided back in on day 160, held from day 162
    assert row["overlay_drawdown"] < row["spy_drawdown"]
