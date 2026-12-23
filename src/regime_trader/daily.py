# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Daily research tools: baseline overlays and the regime-value report.

Any regime model has to answer two questions before it trades.

1. **Do its states mean anything?** `regime_value` reports, per state, what
   happened *after* each day the state was called: the forward 5- and
   21-day realized volatility, the forward 21-day return, and the chance of
   a drawdown worse than 5% within 21 days. It also gives each state's time
   share and its mean run length. States whose forward outcomes look alike
   carry no information, however clean their in-sample statistics look.
2. **Does it beat the simple overlays?** A regime overlay must beat
   buy-and-hold and also the industry baselines below. Volatility targeting
   in particular captures much of what a regime model offers (lower
   exposure when volatility is high).

   buy_and_hold    always 1
   vol_target      min(1, long-run vol / recent vol): Moreira & Muir (2017), no leverage
   above_sma       1 above the 200-day moving average, else 0: Faber (2007)
   tsmom           1 if the 12-1 month return is positive, else 0: Moskowitz, Ooi & Pedersen (2012)

Every exposure at day t uses closes up to t only. `overlay` then applies a
trading delay and costs, so no signal earns the return of the day it was
computed on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime_trader.metrics import TRADING_DAYS, max_drawdown, sharpe

FORWARD_DAYS = (5, 21)
DRAWDOWN_DAYS = 21
DRAWDOWN_LEVEL = 0.05


def buy_and_hold(close: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def vol_target(close: pd.Series, halflife: int = 10, cap: float = 1.0) -> pd.Series:
    """Target the long-run volatility seen so far, scaled by recent volatility."""
    ret = np.log(close).diff()
    recent = ret.ewm(halflife=halflife, min_periods=TRADING_DAYS // 4).std()
    long_run = ret.expanding(min_periods=TRADING_DAYS).std()
    exposure: pd.Series = (long_run / recent).clip(upper=cap)
    return exposure


def above_sma(close: pd.Series, window: int = 200) -> pd.Series:
    sma = close.rolling(window).mean()
    exposure: pd.Series = (close > sma).astype(float).where(sma.notna())
    return exposure


def tsmom(close: pd.Series, lookback: int = TRADING_DAYS, skip: int = 21) -> pd.Series:
    momentum = close.shift(skip) / close.shift(lookback) - 1.0
    exposure: pd.Series = (momentum > 0).astype(float).where(momentum.notna())
    return exposure


def overlay(close: pd.Series, exposure: pd.Series, delay: int = 1, cost_bps: float = 2.0) -> pd.Series:
    """Daily returns of following `exposure`, decided at each close.

    The exposure decided at close t is traded at close t + `delay` and earns
    returns from then on, as in Shu, Yu & Mulvey (2024). `cost_bps` is
    charged per unit of exposure traded (commission, spread and slippage).
    Days before the first exposure is defined are flat.
    """
    held = exposure.shift(1 + delay).fillna(0.0)
    traded = held.diff().abs().fillna(held.abs())
    returns: pd.Series = held * close.pct_change().fillna(0.0) - traded * cost_bps / 10_000
    return returns


def summarize(returns: pd.Series, exposure: pd.Series) -> dict[str, float]:
    """Annualized return, volatility and Sharpe, max drawdown, mean exposure
    and one-way turnover a year, over the span of `returns`."""
    equity = (1.0 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    held = exposure.reindex(returns.index).fillna(0.0)
    return {
        "return": float(equity.iloc[-1] ** (1.0 / years) - 1.0),
        "vol": float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(returns),
        "max_drawdown": max_drawdown(equity),
        "exposure": float(held.mean()),
        "turnover": float(held.diff().abs().sum() / years),
    }


def _forward(close: pd.Series) -> pd.DataFrame:
    """What followed each day: annualized forward volatility, the forward
    21-day return, and whether a drawdown worse than 5% came within 21 days.
    Uses the future on purpose: it grades calls and must never feed one."""
    ret = np.log(close).diff()
    forward = pd.DataFrame(index=close.index)
    for days in FORWARD_DAYS:
        forward[f"fwd_vol_{days}d"] = ret.rolling(days).std().shift(-days) * np.sqrt(TRADING_DAYS)
    forward["fwd_ret_21d"] = close.shift(-21) / close - 1.0
    future_low = close.rolling(DRAWDOWN_DAYS).min().shift(-DRAWDOWN_DAYS)
    drawdown = (future_low / close - 1.0 < -DRAWDOWN_LEVEL).astype(float)
    forward["p_dd5_21d"] = drawdown.where(future_low.notna())
    return forward


def regime_value(labels: pd.Series, close: pd.Series) -> pd.DataFrame:
    """Per state: time share, mean run length in days, runs a year, and the
    mean of each `_forward` outcome over the days it was called. `labels`
    holds one state name per day (NaN where none is called)."""
    called = labels.reindex(close.index).dropna()
    runs = (called != called.shift()).cumsum()
    run_label = called.groupby(runs).first()
    run_length = called.groupby(runs).size()
    years = len(called) / TRADING_DAYS
    table = _forward(close).loc[called.index].groupby(called).mean()
    table.insert(0, "runs_per_year", run_label.value_counts() / years)
    table.insert(0, "mean_run_days", run_length.groupby(run_label).mean())
    table.insert(0, "share", called.value_counts(normalize=True))
    table.index.name = "state"
    return table.sort_values("fwd_vol_21d")


def regime_score(labels: pd.Series, close: pd.Series) -> dict[str, float]:
    """One line per regime model: states used, switches a year, and the share
    of the variance of forward 21-day volatility and of the 5% drawdown event
    that the state calls explain (R squared of the per-state means; 0 means
    the states say nothing). More states fit their own means more easily, so
    compare the R squared together with the state count."""
    called = labels.reindex(close.index).dropna()
    forward = _forward(close).loc[called.index]
    score = {
        "states": float(called.nunique()),
        "switches_per_year": float((called != called.shift()).iloc[1:].sum() / (len(called) / TRADING_DAYS)),
    }
    for column in ("fwd_vol_21d", "p_dd5_21d"):
        outcome = forward[column].dropna()
        state_mean = outcome.groupby(called.loc[outcome.index]).transform("mean")
        score[f"r2_{column}"] = float(
            1.0 - ((outcome - state_mean) ** 2).sum() / ((outcome - outcome.mean()) ** 2).sum()
        )
    return score


def drawdown_episodes(
    close: pd.Series, exposure: pd.Series, delay: int = 1, cost_bps: float = 2.0, threshold: float = 0.10
) -> pd.DataFrame:
    """Every SPY drawdown worse than `threshold` from its running peak, found
    automatically so no episode is hand-picked, and what the overlay did:

    spy_drawdown, overlay_drawdown   peak to trough, and the overlay's worst
                                     drawdown from the same peak until SPY recovered
    exit_days                        trading days from the peak until the held
                                     exposure first fell to 50% or less (NaN: never)
    reentry_days                     days from the trough until it was back above 50%
    rebound_spy, rebound_overlay     the return over the 63 days after the trough
    """
    held = exposure.shift(1 + delay).fillna(0.0).to_numpy()
    equity = (1.0 + overlay(close, exposure, delay, cost_bps)).cumprod().to_numpy()
    price = close.to_numpy()
    days = pd.DatetimeIndex(close.index)
    underwater = np.flatnonzero(price < np.maximum.accumulate(price))
    # contiguous runs of underwater days; each run starts the day after its peak
    runs = np.split(underwater, np.flatnonzero(np.diff(underwater) > 1) + 1) if len(underwater) else []
    rows = []
    for run in runs:
        start, end = int(run[0]) - 1, int(run[-1]) + 2  # the peak, and one past the recovery day (or the end)
        window = price[start:end]
        if 1.0 - window.min() / window[0] <= threshold:
            continue
        trough = start + int(window.argmin())
        after = min(trough + 63, len(price) - 1)
        cut = held[start : trough + 1] <= 0.5
        back = held[trough:] > 0.5
        overlay_window = equity[start:end]
        rows.append(
            {
                "peak": days[start].date(),
                "trough": days[trough].date(),
                "spy_drawdown": 1.0 - window.min() / window[0],
                "overlay_drawdown": float(
                    (1.0 - overlay_window / np.maximum.accumulate(overlay_window)).max()
                ),
                "exit_days": float(cut.argmax()) if cut.any() else np.nan,
                "reentry_days": float(back.argmax()) if back.any() else np.nan,
                "rebound_spy": price[after] / price[trough] - 1.0,
                "rebound_overlay": equity[after] / equity[trough] - 1.0,
            }
        )
    return pd.DataFrame(rows)
