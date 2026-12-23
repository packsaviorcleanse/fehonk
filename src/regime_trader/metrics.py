# free signals: https://194-242-56-10.sslip.io/m/gh
"""Performance statistics and the acceptance gates (spec §11).

Returns are daily: the last equity value of each New York session, so the
Sharpe ratio and t-statistic are on the conventional daily scale (Sharpe
annualized by the square root of 252). Hourly marks would overstate the
number of independent observations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from regime_trader.bars import TIMEZONE

TRADING_DAYS = 252


def daily_returns(equity: pd.Series) -> pd.Series:
    index = pd.DatetimeIndex(equity.index)
    session_close = equity.groupby(index.tz_convert(TIMEZONE).normalize()).last()
    returns: pd.Series = session_close.pct_change().dropna()
    return returns


def sharpe(returns: pd.Series) -> float:
    sd = float(returns.std(ddof=1))
    return float(returns.mean()) / sd * float(np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def t_statistic(returns: pd.Series) -> float:
    sd = float(returns.std(ddof=1))
    return float(returns.mean()) / (sd / float(np.sqrt(len(returns)))) if sd > 0 else 0.0


def max_drawdown(equity: pd.Series) -> float:
    return float((1.0 - equity / equity.cummax()).max())


def hit_rate(trade_pnls: Sequence[float]) -> float:
    return float(np.mean([pnl > 0 for pnl in trade_pnls])) if trade_pnls else 0.0


@dataclass(frozen=True)
class Gates:
    min_sharpe: float = 1.5
    max_drawdown: float = 0.15
    min_hit_rate: float = 0.55
    min_t_statistic: float = 2.0


@dataclass(frozen=True)
class GateResult:
    passed: bool
    checks: dict[str, bool]


def evaluate_gates(
    stats: Mapping[str, float], baseline_sharpes: Mapping[str, float], gates: Gates
) -> GateResult:
    """Every check must pass, out of sample and after costs."""
    checks = {
        "sharpe": stats["sharpe"] > gates.min_sharpe,
        "max_drawdown": stats["max_drawdown"] < gates.max_drawdown,
        "hit_rate": stats["hit_rate"] > gates.min_hit_rate,
        "t_statistic": stats["t_statistic"] > gates.min_t_statistic,
    }
    for name, baseline in baseline_sharpes.items():
        checks[f"beats {name}"] = stats["sharpe"] > baseline
    return GateResult(all(checks.values()), checks)


# --- overfitting checks (regime v2 Phase 4) --------------------------------------------

EULER_GAMMA = 0.5772156649015329


def deflated_sharpe(returns: pd.Series, n_trials: int, trial_sharpe_variance: float) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): the probability
    that the true Sharpe exceeds the best one expected from `n_trials`
    unskilled trials, given the returns' skew and kurtosis.

    Sharpe ratios here are per period (daily, not annualized), and
    `trial_sharpe_variance` is the variance of the trials' per-period
    Sharpe ratios."""
    values = returns.to_numpy()
    sr = float(values.mean() / values.std(ddof=1))
    expected_max = 0.0
    if n_trials > 1:
        expected_max = float(np.sqrt(trial_sharpe_variance)) * (
            (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))
        )
    g3, g4 = float(skew(values, bias=False)), float(kurtosis(values, fisher=False, bias=False))
    scale = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (len(values) - 1))
    return float(norm.cdf((sr - expected_max) / scale))


def probability_of_overfitting(trials: pd.DataFrame, n_blocks: int = 16) -> float:
    """Probability of backtest overfitting by combinatorially symmetric
    cross-validation (Bailey, Borwein, Lopez de Prado & Zhu 2017).

    `trials` holds one column of per-period returns per configuration
    tried. The rows are cut into `n_blocks` contiguous blocks. For every way
    of choosing half the blocks as in-sample, the trial with the best
    in-sample Sharpe is ranked out of sample; PBO is the share of splits
    where it lands in the bottom half."""
    values = trials.to_numpy()
    blocks = np.array_split(np.arange(len(values)), n_blocks)
    count = np.array([len(b) for b in blocks], dtype=float)
    total = np.array([values[b].sum(axis=0) for b in blocks])  # (blocks, trials)
    squares = np.array([(values[b] ** 2).sum(axis=0) for b in blocks])

    def sharpes(chosen: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
        n = count[chosen].sum()
        mean = total[chosen].sum(axis=0) / n
        sd = np.sqrt(np.maximum(squares[chosen].sum(axis=0) / n - mean**2, 1e-30))
        result: npt.NDArray[np.float64] = mean / sd
        return result

    n_trials, below = values.shape[1], 0
    splits = list(combinations(range(n_blocks), n_blocks // 2))
    for split in splits:
        in_sample = np.zeros(n_blocks, dtype=bool)
        in_sample[list(split)] = True
        best = int(sharpes(in_sample).argmax())
        out = sharpes(~in_sample)
        relative_rank = (out < out[best]).sum() / (n_trials - 1)  # 0 = worst, 1 = best out of sample
        below += relative_rank < 0.5
    return below / len(splits)


def bootstrap_sharpe_beats(
    returns: pd.Series, benchmark: pd.Series, block: int = 21, draws: int = 2000, seed: int = 0
) -> float:
    """Share of stationary-block bootstrap resamples (Politis & Romano 1994)
    of the paired daily returns in which `returns` has the higher Sharpe."""
    paired = np.column_stack([returns.to_numpy(), benchmark.to_numpy()])
    rng = np.random.default_rng(seed)
    n, wins = len(paired), 0
    for _ in range(draws):
        starts = rng.integers(0, n, size=2 * (n // block + 1))  # enough blocks to cover n
        lengths = rng.geometric(1 / block, size=len(starts))
        index = np.concatenate([np.arange(s, s + k) % n for s, k in zip(starts, lengths, strict=True)])[:n]
        sample = paired[index]
        sr = sample.mean(axis=0) / sample.std(axis=0, ddof=1)
        wins += sr[0] > sr[1]
    return wins / draws
