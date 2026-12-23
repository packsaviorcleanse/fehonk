# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Bayesian online change-point regimes (Adams & MacKay 2007).

A different model from the HMM: there is no fixed number of states and
nothing is fitted. A regime is a segment of daily log returns with its own
unknown mean and variance. Regimes end at random, with a constant hazard
1 / `expected_length`. Each day the model updates the posterior over the
run length r_t (days since the current regime began):

    P(r_t = r + 1 | x_..t)  ~  P(r_{t-1} = r) * pred_r(x_t) * (1 - hazard)    the regime goes on
    P(r_t = 0     | x_..t)  ~  sum_r P(r_{t-1} = r) * pred_r(x_t) * hazard     a new regime starts

where pred_r is the Student-t predictive of a Normal-Inverse-Gamma posterior
over the last r returns. Everything is a forward recursion, so day t uses
days <= t only, and no parameters are fitted (tests/test_changepoint.py).

Each day's outputs describe the regime going into the next day, including
the chance that a new one starts then:

    run_length    the most probable run length
    p_change_5d   P(the regime began within the last 5 days)
    pred_mean     mean of the next day's predictive distribution
    pred_vol      its standard deviation
    p_up          P(the current regime's mean return is positive)

The prior is deliberately weak: mean 0, and a prior variance of 1e-4 a day
(about 16% a year) worth `prior_days` of evidence. Run lengths are cut at
`max_run` days, with the excess probability folded into the longest one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ChangepointConfig:
    expected_length: float = 250.0  # days; hazard = 1 / expected_length
    prior_variance: float = 1e-4  # daily, about 16% a year
    prior_days: float = 4.0  # how many days of evidence the prior is worth
    max_run: int = 1500


def student_t_logpdf(x: float, df: FloatArray, loc: FloatArray, scale: FloatArray) -> FloatArray:
    z = (x - loc) / scale
    logpdf: FloatArray = (
        gammaln((df + 1) / 2)
        - gammaln(df / 2)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
        - (df + 1) / 2 * np.log1p(z**2 / df)
    )
    return logpdf


def run_changepoint(returns: pd.Series, config: ChangepointConfig | None = None) -> pd.DataFrame:
    """The run-length filter over `returns` (NaN rows are skipped and left NaN)."""
    config = config or ChangepointConfig()
    hazard = 1.0 / config.expected_length
    # Normal-Inverse-Gamma prior: mean 0 with kappa pseudo-days; variance with alpha, beta
    alpha0 = 1.0 + config.prior_days / 2.0
    prior = np.array([0.0, config.prior_days, alpha0, config.prior_variance * (alpha0 - 1.0)])

    params = prior[None, :].copy()  # one row per run length: mu, kappa, alpha, beta
    log_run = np.zeros(1)  # log P(r_{t-1} = r); before any data, a regime has just begun
    columns = ("run_length", "p_change_5d", "pred_mean", "pred_vol", "p_up")
    out = np.full((len(returns), len(columns)), np.nan)
    for t, x in enumerate(returns.to_numpy(dtype=float)):
        if not np.isfinite(x):
            continue
        mu, kappa, alpha, beta = params.T
        log_pred = student_t_logpdf(x, 2 * alpha, mu, np.sqrt(beta * (kappa + 1) / (alpha * kappa)))
        joint = log_run + log_pred
        log_run = np.concatenate([[logsumexp(joint) + np.log(hazard)], joint + np.log1p(-hazard)])
        log_run -= logsumexp(log_run)
        grown = np.column_stack(
            [
                (kappa * mu + x) / (kappa + 1),
                kappa + 1,
                alpha + 0.5,
                beta + kappa * (x - mu) ** 2 / (2 * (kappa + 1)),
            ]
        )
        params = np.vstack([prior, grown])
        if len(log_run) > config.max_run:  # fold the tail into the longest run kept
            log_run[config.max_run - 1] = logsumexp(log_run[config.max_run - 1 :])
            log_run, params = log_run[: config.max_run], params[: config.max_run]
        out[t] = _describe(np.exp(log_run), params)
    return pd.DataFrame(out, index=returns.index, columns=list(columns))


def _describe(run: FloatArray, params: FloatArray) -> FloatArray:
    """Summaries of the regime going into the next day. Run length 0 already
    carries the chance that a regime ended today, with the prior's parameters,
    so the next return's predictive is the run-weighted Student-t mixture."""
    mu, kappa, alpha, beta = params.T
    variance = beta * (kappa + 1) / (alpha * kappa) * (2 * alpha) / (2 * alpha - 2)  # Student-t variance
    mean = float(run @ mu)
    vol = float(np.sqrt(run @ (variance + mu**2) - mean**2))
    p_up = float(run @ student_t.cdf(mu / np.sqrt(beta / (alpha * kappa)), 2 * alpha))
    return np.array([float(run.argmax()), float(run[:5].sum()), mean, vol, p_up])


def regime_labels(pred_vol: pd.Series, calm: float = 0.12, turbulent: float = 0.20) -> pd.Series:
    """CALM, NORMAL or TURBULENT from the annualized predictive volatility,
    at fixed thresholds (nothing fitted)."""
    annual = pred_vol * np.sqrt(252)
    labels = pd.Series(np.where(annual < calm, "CALM", np.where(annual > turbulent, "TURBULENT", "NORMAL")))
    return labels.set_axis(pred_vol.index).where(pred_vol.notna())
