# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Step 2: bar validation and causal features (spec §3, §4)."""

import numpy as np
import pandas as pd
import pytest
from synthetic import make_bars

from regime_trader.bars import BarError, bar_of_day, validate_bars
from regime_trader.features import FEATURES, Z_FEATURES, compute_features, daily_features, standardize

# --- bars -------------------------------------------------------------------------


def test_valid_bars_pass() -> None:
    validate_bars(make_bars(5))


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (lambda b: b.assign(high=b["close"] * 0.99), "high"),
        (lambda b: b.assign(low=b["close"] * 1.01), "low"),
        (lambda b: b.assign(volume=-1.0), "volume"),
        (lambda b: b.iloc[[0, 2, 1, 3]], "increasing"),
        (lambda b: b.assign(close=np.nan), "missing"),
        (lambda b: b.tz_localize(None), "timezone"),
        (lambda b: b.set_axis(b.index + pd.Timedelta(hours=7)), "regular trading hours"),
    ],
)
def test_bad_bars_are_rejected(corrupt: object, message: str) -> None:
    with pytest.raises(BarError, match=message):
        validate_bars(corrupt(make_bars(3)))  # type: ignore[operator]


def test_bar_of_day_counts_position_within_each_session() -> None:
    bars = make_bars(3)
    assert list(bar_of_day(pd.DatetimeIndex(bars.index))) == [0, 1, 2, 3, 4, 5, 6] * 3


def test_bar_of_day_works_on_the_yahoo_half_hour_grid() -> None:
    index = pd.DatetimeIndex(
        [pd.Timestamp(f"2024-01-02 {t}", tz="America/New_York") for t in ("09:30", "10:30", "11:30", "15:30")]
    )
    assert list(bar_of_day(index)) == [0, 1, 2, 3]


# --- features ---------------------------------------------------------------------


def test_feature_columns() -> None:
    frame = compute_features(make_bars(40))
    assert list(frame.columns) == [*FEATURES, *Z_FEATURES]
    assert FEATURES == ("ret", "rv", "range", "volume_ratio", "trend")


def test_features_become_finite_after_the_warm_up() -> None:
    # The volume ratio needs 20 prior sessions, and its z-score then needs
    # MIN_HISTORY (140) values of its own: about 41 sessions in all.
    frame = compute_features(make_bars(60))
    assert frame.iloc[: 7 * 20].isna().any(axis=None)
    assert np.isfinite(frame.iloc[7 * 42 :].to_numpy()).all()


def test_no_feature_at_t_depends_on_any_later_bar() -> None:
    bars = make_bars(60, seed=1)
    base = compute_features(bars)
    rng = np.random.default_rng(2)
    for t in rng.integers(150, len(bars) - 5, size=8):
        values = bars.to_numpy(copy=True)
        values[t + 1 :, :4] *= np.exp(rng.normal(0.0, 0.05, len(bars) - t - 1))[:, None]
        values[t + 1 :, 4] *= 3.0
        future = pd.DataFrame(values, index=bars.index, columns=bars.columns)
        perturbed = compute_features(future)
        pd.testing.assert_frame_equal(perturbed.iloc[: t + 1], base.iloc[: t + 1])


def test_z_scores_use_only_statistics_through_the_previous_bar() -> None:
    frame = compute_features(make_bars(60, seed=3))
    raw = frame["ret"].to_numpy()
    for t in (300, 350, 400):
        past = raw[:t]
        past = past[np.isfinite(past)]
        expected = (raw[t] - past.mean()) / past.std(ddof=1)
        assert frame["z_ret"].iloc[t] == pytest.approx(expected)


def test_volume_ratio_compares_with_the_same_bar_of_day() -> None:
    bars = make_bars(30, seed=4)
    shape = np.tile([3.0, 1.5, 1.0, 0.8, 0.9, 1.2, 2.5], 30)
    bars["volume"] = 1e6 * shape  # pure intraday shape: every bar is typical for its hour
    ratio = compute_features(bars)["volume_ratio"].iloc[7 * 21 :]
    np.testing.assert_allclose(ratio, 1.0)


# --- daily features (regime v2 Phase 1) --------------------------------------------


def _daily(n: int = 400, seed: int = 0) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2000-01-03", periods=n)
    close = pd.Series(100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))), index=days)
    vix = pd.Series(np.exp(np.log(18.0) + 0.1 * np.cumsum(rng.standard_normal(n)) / 10), index=days)
    credit = pd.Series(2.0 + 0.01 * np.cumsum(rng.standard_normal(n)), index=days)
    return close, vix, credit


def test_daily_features_are_finite_after_the_warm_up() -> None:
    features = daily_features(*_daily())
    assert list(features.columns) == [
        "mean_5d",
        "log_dd_5d",
        "mean_21d",
        "log_dd_21d",
        "log_vix",
        "vrp",
        "credit_21d",
    ]
    assert np.isfinite(features.iloc[63:].to_numpy()).all()
    assert features.iloc[:62].isna().any(axis=1).all()


def test_no_daily_feature_at_t_depends_on_any_later_day() -> None:
    close, vix, credit = _daily()
    rng = np.random.default_rng(1)
    for cut in rng.integers(70, 390, size=6):
        shock = np.exp(rng.normal(0.0, 0.05, len(close) - cut - 1))
        changed = (close.copy(), vix.copy(), credit.copy())
        for series in changed:
            series.iloc[cut + 1 :] *= shock
        pd.testing.assert_frame_equal(
            daily_features(close, vix, credit).iloc[: cut + 1], daily_features(*changed).iloc[: cut + 1]
        )


def test_downside_deviation_rises_with_losses_only() -> None:
    close, _, _ = _daily()
    rallied = close.copy()
    rallied.iloc[200:] *= 1.10  # one big up day: no downside
    crashed = close.copy()
    crashed.iloc[200:] *= 0.90  # one big down day
    base, up, down = (daily_features(c)["log_dd_5d"].iloc[200] for c in (close, rallied, crashed))
    assert up < base < down  # an up day decays the downside average; a loss raises it


def test_standardize_freezes_the_training_window_statistics() -> None:
    raw = daily_features(*_daily()).dropna()
    train = raw.iloc[:200]
    z = standardize(raw, train)
    np.testing.assert_allclose(z.iloc[:200].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(z.iloc[:200].std(), 1.0)
    later = raw.copy()
    later.iloc[200:] *= 3.0  # what happens after the window cannot move its scores
    pd.testing.assert_frame_equal(standardize(later, train).iloc[:200], z.iloc[:200])


def test_standardize_clips_extreme_days() -> None:
    raw = daily_features(*_daily()).dropna()
    spiked = raw.copy()
    spiked.iloc[250, 0] = raw.iloc[:200, 0].mean() + 40 * raw.iloc[:200, 0].std()
    assert standardize(spiked, raw.iloc[:200]).iloc[250, 0] == 5.0
