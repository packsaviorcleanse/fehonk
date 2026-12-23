# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Bayesian online change-point regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from regime_trader.changepoint import ChangepointConfig, regime_labels, run_changepoint, student_t_logpdf


def _returns(vols: list[tuple[int, float]], seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.normal(0.0, vol, n) for n, vol in vols])
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)))


def test_student_t_logpdf_matches_scipy() -> None:
    df, loc, scale = np.array([3.0, 7.5]), np.array([0.1, -0.2]), np.array([0.5, 2.0])
    np.testing.assert_allclose(student_t_logpdf(0.3, df, loc, scale), student_t.logpdf(0.3, df, loc, scale))


def test_a_volatility_break_is_detected_within_days_both_ways() -> None:
    returns = _returns([(400, 0.005), (150, 0.03), (300, 0.005)])
    out = run_changepoint(returns, ChangepointConfig(expected_length=250))
    annual = out["pred_vol"] * np.sqrt(252)
    assert annual.iloc[390] < 0.12  # calm before the break
    assert out["p_change_5d"].iloc[400:410].max() > 0.5  # the break is flagged
    assert annual.iloc[410] > 0.30  # and the new vol is believed within 10 days
    assert annual.iloc[570] < 0.15  # back to calm within 20 days of the second break
    assert out["run_length"].iloc[399] > 300


def test_one_long_regime_learns_its_mean_and_volatility() -> None:
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.001, 0.01, 2000), index=pd.bdate_range("2000-01-03", periods=2000))
    out = run_changepoint(returns, ChangepointConfig(expected_length=1e9, max_run=5000))
    assert out["run_length"].iloc[-1] == 2000
    assert out["pred_vol"].iloc[-1] == pytest.approx(returns.std(), rel=0.05)
    assert out["pred_mean"].iloc[-1] == pytest.approx(returns.mean(), rel=0.05)
    assert out["p_up"].iloc[-1] > 0.99


def test_no_output_at_t_depends_on_a_later_day() -> None:
    returns = _returns([(200, 0.01), (100, 0.03)], seed=2)
    rng = np.random.default_rng(3)
    for cut in rng.integers(20, 290, size=5):
        changed = returns.copy()
        changed.iloc[cut + 1 :] = rng.normal(0.0, 0.1, len(returns) - cut - 1)
        pd.testing.assert_frame_equal(
            run_changepoint(returns).iloc[: cut + 1], run_changepoint(changed).iloc[: cut + 1]
        )


def test_truncating_run_lengths_changes_little() -> None:
    returns = _returns([(300, 0.01), (100, 0.03), (300, 0.01)], seed=4)
    full = run_changepoint(returns, ChangepointConfig(max_run=1000))
    cut = run_changepoint(returns, ChangepointConfig(max_run=150))
    np.testing.assert_allclose(cut["pred_vol"], full["pred_vol"], rtol=0.1)


def test_missing_days_are_skipped() -> None:
    returns = _returns([(50, 0.01)])
    returns.iloc[0] = np.nan
    out = run_changepoint(returns)
    assert out.iloc[0].isna().all()
    assert out.iloc[1:].notna().all(axis=None)


def test_labels_use_fixed_annualized_vol_thresholds() -> None:
    daily = pd.Series([0.10, 0.15, 0.25, np.nan]) / np.sqrt(252)
    assert regime_labels(daily).tolist()[:3] == ["CALM", "NORMAL", "TURBULENT"]
    assert pd.isna(regime_labels(daily).iloc[3])
