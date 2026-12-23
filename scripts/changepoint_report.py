# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""The change-point regime model on daily SPY: regenerates docs/CHANGEPOINT.md.

    pip install -e ".[demo]"
    python scripts/changepoint_report.py

The model (`changepoint.py`) runs forward over every day since 1993 and is
never fitted, so there is no walk-forward refit: each day's output uses
earlier days only. Four strategies were fixed before the first run: two
expected regime lengths (60 and 250 days), each with two exposure rules:

    cp vol target      min(1, long-run vol / predicted vol)
    cp vol x drift     the same, times P(the current regime's mean return > 0)

Long-run vol is the expanding standard deviation of daily returns, exactly
as in the vol-target baseline, so the two differ only in the vol forecast.
The development period is 2005 to 24 months before the last day; the last
24 months are reported once, separately.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from regime_trader.changepoint import ChangepointConfig, regime_labels, run_changepoint
from regime_trader.daily import (
    TRADING_DAYS,
    above_sma,
    buy_and_hold,
    drawdown_episodes,
    overlay,
    regime_score,
    regime_value,
    summarize,
    vol_target,
)
from regime_trader.metrics import bootstrap_sharpe_beats, deflated_sharpe, max_drawdown, sharpe, t_statistic
from regime_trader.yahoo import download_daily

OUT = Path(__file__).resolve().parents[1] / "docs" / "CHANGEPOINT.md"
TEST_START = pd.Timestamp("2005-01-01")
HOLDOUT_MONTHS = 24
COST_BPS = 2.0
LENGTHS = (60.0, 250.0)


def _table(frame: pd.DataFrame, percent: tuple[str, ...] = ()) -> str:
    shown = frame.copy().astype(object)
    for column in frame.columns:
        shown[column] = [
            (f"{v:.1%}" if column in percent else f"{v:.2f}")
            if isinstance(v, (float, np.floating))
            else str(v)
            for v in frame[column]
        ]
    header = "| " + " | ".join([str(frame.index.name or ""), *map(str, frame.columns)]) + " |"
    rule = "|" + "---|" * (len(frame.columns) + 1)
    return "\n".join(
        [header, rule, *(f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in shown.iterrows())]
    )


def _episodes(episodes: pd.DataFrame) -> str:
    if episodes.empty:
        return "No SPY drawdown worse than 10%."
    shown = episodes.set_index("peak")
    for column in ("spy_drawdown", "overlay_drawdown", "rebound_spy", "rebound_overlay"):
        shown[column] = [f"{v:.1%}" for v in shown[column]]
    for column in ("exit_days", "reentry_days"):
        shown[column] = ["never" if np.isnan(v) else f"{v:.0f}" for v in shown[column]]
    return _table(shown)


def _spec_gates(returns: pd.Series, best_baseline: float) -> str:
    """The original SPEC.md section 11 gates; per-trade hit rate does not
    apply to a continuous exposure, so it is left out."""
    equity = (1 + returns).cumprod()
    checks = {
        "Sharpe > 1.5": sharpe(returns) > 1.5,
        "max drawdown < 15%": max_drawdown(equity) < 0.15,
        "t-statistic > 2": t_statistic(returns) > 2.0,
        "beats the baselines": sharpe(returns) > best_baseline,
    }
    return ", ".join(f"{name} {'yes' if ok else 'no'}" for name, ok in checks.items())


def main(out: Path) -> None:
    raw = download_daily(["SPY"])
    close = raw[("close", "SPY")].dropna()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    returns = np.log(close).diff()
    holdout_start = close.index[-1] - pd.DateOffset(months=HOLDOUT_MONTHS)
    development = (close.index >= TEST_START) & (close.index < holdout_start)
    holdout = close.index >= holdout_start

    long_run = returns.expanding(min_periods=TRADING_DAYS).std()
    runs = {length: run_changepoint(returns, ChangepointConfig(expected_length=length)) for length in LENGTHS}
    strategies: dict[str, pd.Series] = {}
    for length, run in runs.items():
        cp_target = (long_run / run["pred_vol"]).clip(upper=1.0)
        strategies[f"cp vol target, {length:g}-day regimes"] = cp_target
        strategies[f"cp vol x drift, {length:g}-day regimes"] = cp_target * run["p_up"]
    baselines = {"buy-and-hold": buy_and_hold(close), "vol target": vol_target(close)}
    exposures = baselines | strategies
    daily = {name: overlay(close, e, cost_bps=COST_BPS) for name, e in exposures.items()}

    def summary(mask: np.ndarray) -> pd.DataFrame:
        table = pd.DataFrame({name: summarize(daily[name][mask], e) for name, e in exposures.items()}).T
        table.index.name = "overlay"
        return table

    dev_summary = summary(development)
    best = str(dev_summary.loc[list(strategies), "sharpe"].idxmax())  # chosen on the development period
    best_baseline = float(dev_summary.loc[list(baselines), "sharpe"].max())
    gates = pd.DataFrame(
        {
            "original SPEC gates": {
                name: _spec_gates(daily[name][development], best_baseline) for name in strategies
            }
        }
    )
    gates.index.name = "strategy"

    trials = pd.DataFrame({name: daily[name][development] for name in strategies})
    trial_sharpes = trials.mean() / trials.std(ddof=1)
    added = pd.DataFrame(
        {
            "value": {
                f"deflated Sharpe probability, {len(strategies)} trials": deflated_sharpe(
                    trials[best], len(strategies), float(trial_sharpes.var())
                ),
                "bootstrap P(Sharpe > vol target)": bootstrap_sharpe_beats(
                    trials[best], daily["vol target"][development]
                ),
                "bootstrap P(Sharpe > buy-and-hold)": bootstrap_sharpe_beats(
                    trials[best], daily["buy-and-hold"][development]
                ),
            }
        }
    )
    added.index.name = "check"

    labels = regime_labels(runs[250.0]["pred_vol"])
    graded = labels[(labels.index >= TEST_START) & (labels.index < holdout_start - pd.Timedelta(days=31))]
    sma = above_sma(close).map({1.0: "ABOVE", 0.0: "BELOW"})
    sma = sma[(sma.index >= TEST_START) & (sma.index < holdout_start - pd.Timedelta(days=31))]
    scores = pd.DataFrame(
        {
            "change-point, 250-day regimes": regime_score(graded, close),
            "SPY vs 200-day SMA": regime_score(sma, close),
        }
    ).T
    scores.index.name = "regime model"
    value = regime_value(graded, close)
    pct = ("share", "fwd_vol_5d", "fwd_vol_21d", "fwd_ret_21d", "p_dd5_21d")

    before = close.index < holdout_start
    dev_episodes = drawdown_episodes(close[before], exposures[best][before], cost_bps=COST_BPS)
    dev_episodes = dev_episodes[pd.to_datetime(dev_episodes["peak"]) >= TEST_START]
    vt_episodes = drawdown_episodes(close[before], exposures["vol target"][before], cost_bps=COST_BPS)
    vt_episodes = vt_episodes[pd.to_datetime(vt_episodes["peak"]) >= TEST_START]
    late = drawdown_episodes(close, exposures[best], cost_bps=COST_BPS)
    late = late[pd.to_datetime(late["trough"]) >= holdout_start]

    money = ("return", "vol", "max_drawdown", "exposure")
    first, last = close.index[development][0].date(), close.index[development][-1].date()
    text = "\n\n".join(
        [
            "# Change-point regime model (generated)",
            "<!-- Written by scripts/changepoint_report.py; do not edit by hand. -->",
            "Bayesian online change-point detection (Adams & MacKay 2007) on SPY daily log returns: a "
            "regime is a segment with its own unknown mean and volatility, regimes end at a constant "
            "hazard, and the model updates the posterior over the current regime's age every day. "
            "Nothing is fitted and every output uses earlier days only. Exposures are decided at each "
            "close, traded one close later, and charged 2 bps per unit traded.",
            f"## Development period: {first} to {last}",
            _table(dev_summary, money),
            f"Best development Sharpe of the four strategies: **{best}**.",
            "### The original SPEC.md gates",
            _table(gates),
            "Per-trade hit rate is left out: it does not apply to a continuous exposure. The original "
            "'best static strategy' baseline was an hourly playbook, so the baselines here are "
            "buy-and-hold and vol targeting.",
            "### Added checks (not in the original spec)",
            _table(added, ("value",)),
            "### Do the regimes mean anything?",
            "Labels from the 250-day model's predicted annualized vol at fixed thresholds: CALM below "
            "12%, NORMAL 12-20%, TURBULENT above 20%. R squared is the share of the variance of the "
            "next 21 days' vol and of a 5% drawdown within 21 days that the labels explain.",
            _table(scores, ("r2_fwd_vol_21d", "r2_p_dd5_21d")),
            _table(value, pct),
            "### Drawdown episodes (SPY down more than 10%), best strategy",
            _episodes(dev_episodes),
            "### The same episodes, vol target",
            _episodes(vt_episodes),
            "Exit and re-entry count trading days until the held exposure crossed 50%, from the SPY "
            "peak and from the trough. Rebounds are the 63 days after the trough.",
            f"## Last {HOLDOUT_MONTHS} months: {holdout_start.date()} to {close.index[-1].date()}",
            "Reported once. This model and its four strategies were fixed before these months were "
            "looked at, but the same months appeared in the earlier HMM reports.",
            _table(summary(holdout), money),
            "### Drawdown episodes in these months, best strategy",
            _episodes(late),
        ]
    )
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
