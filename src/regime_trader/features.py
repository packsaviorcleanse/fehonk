"""The deterministic, strictly causal feature pipeline (spec §4).

Five raw features per bar t, each a function of bars <= t only:

    ret           ln(close_t / close_{t-1}); the session's first bar includes the overnight gap
    rv            standard deviation of the last 21 log returns (about three sessions)
    range         ln(high_t / low_t)
    volume_ratio  volume_t / median volume of the same bar-of-day over the previous 20 sessions
    trend         (ln close_t - its 70-bar EMA) / rv: about two weeks of trend, in volatility units

Each raw feature x is standardized with an expanding mean and standard
deviation that end at bar t-1, so z_t never uses bar t's own statistics:

    z_t = (x_t - mean(x_..t-1)) / std(x_..t-1)

Everything is a rolling, expanding or shifted operation, so changing a bar
after t cannot change any row <= t (tests/test_bars_features.py).

**Daily features** (`daily_features`, regime v2 Phase 1) are for daily
regime research. Their return and risk features follow Shu, Yu & Mulvey
(2024): an exponentially weighted mean return and the log of the
exponentially weighted downside deviation, at a fast and a slow half-life.
Optional market inputs add log VIX, the variance risk premium (log VIX over
21-day realized volatility) and the 21-day change in a credit spread.
They are standardized with `standardize`, using statistics frozen from
each fit's training window rather than an expanding window, so a fit's
feature scale does not drift while it is live.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from regime_trader.bars import bar_of_day

FEATURES = ("ret", "rv", "range", "volume_ratio", "trend")
Z_FEATURES = tuple(f"z_{name}" for name in FEATURES)

VOL_WINDOW = 21
VOLUME_SESSIONS = 20
TREND_SPAN = 70
MIN_HISTORY = 140  # bars before a z-score is defined (20 sessions)
DAILY_HALFLIVES = (5, 21)  # days: fast and slow
DAILY_WARM_UP = 63  # days before any daily feature is defined


def compute_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Raw and standardized features, one row per bar (NaN during warm-up)."""
    log_close = np.log(bars["close"])
    ret = log_close.diff()
    rv = ret.rolling(VOL_WINDOW).std()
    bar_range = np.log(bars["high"] / bars["low"])

    slot = pd.Series(bar_of_day(pd.DatetimeIndex(bars.index)), index=bars.index)
    typical_volume = (
        bars["volume"]
        .groupby(slot)
        .transform(lambda volume: volume.shift(1).rolling(VOLUME_SESSIONS).median())
    )
    volume_ratio = bars["volume"] / typical_volume

    trend = (log_close - log_close.ewm(span=TREND_SPAN, adjust=False).mean()) / rv

    raw = pd.DataFrame(
        {"ret": ret, "rv": rv, "range": bar_range, "volume_ratio": volume_ratio, "trend": trend},
        index=bars.index,
    ).replace([np.inf, -np.inf], np.nan)
    past_mean = raw.expanding(min_periods=MIN_HISTORY).mean().shift(1)
    past_std = raw.expanding(min_periods=MIN_HISTORY).std().shift(1)
    z = ((raw - past_mean) / past_std).add_prefix("z_")
    return pd.concat([raw, z], axis=1)


def feature_rows(features: pd.DataFrame) -> list[dict[str, float]]:
    """Feature rows as the engine reads them: one {name: value} per bar."""
    return [{str(k): float(v) for k, v in row.items()} for row in features.to_dict("records")]


def healthy(features: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Rows where every raw and standardized feature is finite: the only
    rows a model is fitted on or a decision is made from."""
    mask: npt.NDArray[np.bool_] = np.isfinite(features[[*FEATURES, *Z_FEATURES]].to_numpy()).all(axis=1)
    return mask


def daily_features(
    close: pd.Series, vix: pd.Series | None = None, credit: pd.Series | None = None
) -> pd.DataFrame:
    """Raw daily features, one row per day (NaN during the warm-up). `vix`
    and `credit` (a spread, in percent) must share `close`'s index."""
    ret = np.log(close).diff()
    columns: dict[str, pd.Series] = {}
    for halflife in DAILY_HALFLIVES:
        ewm = {"halflife": halflife, "min_periods": DAILY_WARM_UP}
        columns[f"mean_{halflife}d"] = ret.ewm(**ewm).mean()
        columns[f"log_dd_{halflife}d"] = 0.5 * np.log(ret.clip(upper=0.0).pow(2).ewm(**ewm).mean())
    if vix is not None:
        realized = ret.rolling(21).std() * np.sqrt(252)
        columns["log_vix"] = np.log(vix)
        columns["vrp"] = np.log(vix / 100.0) - np.log(realized)
    if credit is not None:
        columns["credit_21d"] = credit.diff(21)
    return pd.DataFrame(columns).replace([np.inf, -np.inf], np.nan)


Z_CLIP = 5.0


def standardize(raw: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """z-scores of `raw` with the mean and standard deviation of `reference`,
    a fit's training rows, frozen while that fit is live, clipped to
    +/- `Z_CLIP`. Without the clip, a handful of extreme days (1990s SPY
    volume reaches 36 standard deviations) capture a whole HMM state, whose
    covariance then goes singular and every restart degenerates."""
    # ponytail: a fixed clip; a Student-t or robust (median/MAD) scale if 5 sd starts binding often
    z: pd.DataFrame = ((raw - reference.mean()) / reference.std()).clip(-Z_CLIP, Z_CLIP)
    return z
