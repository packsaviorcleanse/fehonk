# Change-point regime model (generated)

<!-- Written by scripts/changepoint_report.py; do not edit by hand. -->

Bayesian online change-point detection (Adams & MacKay 2007) on SPY daily log returns: a regime is a segment with its own unknown mean and volatility, regimes end at a constant hazard, and the model updates the posterior over the current regime's age every day. Nothing is fitted and every output uses earlier days only. Exposures are decided at each close, traded one close later, and charged 2 bps per unit traded.

## Development period: 2005-01-03 to 2024-10-18

| overlay | return | vol | sharpe | max_drawdown | exposure | turnover |
|---|---|---|---|---|---|---|
| buy-and-hold | 10.4% | 19.1% | 0.61 | 55.2% | 100.0% | 0.00 |
| vol target | 10.7% | 14.2% | 0.79 | 36.8% | 93.3% | 1.67 |
| cp vol target, 60-day regimes | 10.6% | 14.3% | 0.78 | 37.3% | 93.5% | 2.31 |
| cp vol x drift, 60-day regimes | 5.2% | 8.0% | 0.68 | 21.0% | 61.9% | 12.03 |
| cp vol target, 250-day regimes | 10.6% | 14.2% | 0.78 | 36.9% | 92.8% | 1.61 |
| cp vol x drift, 250-day regimes | 6.3% | 8.6% | 0.75 | 19.5% | 66.0% | 7.88 |

Best development Sharpe of the four strategies: **cp vol target, 250-day regimes**.

### The original SPEC.md gates

| strategy | original SPEC gates |
|---|---|
| cp vol target, 60-day regimes | Sharpe > 1.5 no, max drawdown < 15% no, t-statistic > 2 yes, beats the baselines no |
| cp vol x drift, 60-day regimes | Sharpe > 1.5 no, max drawdown < 15% no, t-statistic > 2 yes, beats the baselines no |
| cp vol target, 250-day regimes | Sharpe > 1.5 no, max drawdown < 15% no, t-statistic > 2 yes, beats the baselines no |
| cp vol x drift, 250-day regimes | Sharpe > 1.5 no, max drawdown < 15% no, t-statistic > 2 yes, beats the baselines no |

Per-trade hit rate is left out: it does not apply to a continuous exposure. The original 'best static strategy' baseline was an hourly playbook, so the baselines here are buy-and-hold and vol targeting.

### Added checks (not in the original spec)

| check | value |
|---|---|
| deflated Sharpe probability, 4 trials | 99.9% |
| bootstrap P(Sharpe > vol target) | 41.6% |
| bootstrap P(Sharpe > buy-and-hold) | 97.6% |

### Do the regimes mean anything?

Labels from the 250-day model's predicted annualized vol at fixed thresholds: CALM below 12%, NORMAL 12-20%, TURBULENT above 20%. R squared is the share of the variance of the next 21 days' vol and of a 5% drawdown within 21 days that the labels explain.

| regime model | states | switches_per_year | r2_fwd_vol_21d | r2_p_dd5_21d |
|---|---|---|---|---|
| change-point, 250-day regimes | 3.00 | 12.35 | 25.3% | 5.3% |
| SPY vs 200-day SMA | 2.00 | 6.50 | 27.4% | 6.1% |

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| CALM | 38.4% | 21.87 | 4.42 | 9.6% | 11.2% | 0.6% | 10.4% |
| NORMAL | 39.4% | 16.41 | 6.05 | 13.3% | 14.4% | 1.1% | 14.7% |
| TURBULENT | 22.3% | 29.05 | 1.93 | 26.6% | 25.8% | 1.3% | 32.9% |

### Drawdown episodes (SPY down more than 10%), best strategy

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2007-10-09 | 2009-03-09 | 55.2% | 36.9% | 240 | 0 | 39.2% | 20.1% |
| 2015-07-20 | 2016-02-11 | 13.0% | 14.8% | 30 | 0 | 13.5% | 13.5% |
| 2018-01-26 | 2018-02-08 | 10.1% | 10.3% | never | 0 | 6.0% | 3.1% |
| 2018-09-20 | 2018-12-24 | 19.3% | 17.5% | never | 0 | 19.9% | 16.8% |
| 2020-02-19 | 2020-03-23 | 33.7% | 17.7% | 10 | 33 | 39.9% | 13.0% |
| 2022-01-03 | 2022-10-12 | 24.5% | 23.0% | never | 0 | 11.8% | 9.4% |

### The same episodes, vol target

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2007-10-09 | 2009-03-09 | 55.2% | 36.8% | 240 | 1 | 39.2% | 19.1% |
| 2015-07-20 | 2016-02-11 | 13.0% | 13.5% | never | 0 | 13.5% | 12.8% |
| 2018-01-26 | 2018-02-08 | 10.1% | 10.2% | never | 0 | 6.0% | 4.0% |
| 2018-09-20 | 2018-12-24 | 19.3% | 17.9% | never | 0 | 19.9% | 16.0% |
| 2020-02-19 | 2020-03-23 | 33.7% | 18.5% | 13 | 40 | 39.9% | 11.4% |
| 2022-01-03 | 2022-10-12 | 24.5% | 22.6% | never | 0 | 11.8% | 8.9% |

Exit and re-entry count trading days until the held exposure crossed 50%, from the SPY peak and from the trough. Rebounds are the 63 days after the trough.

## Last 24 months: 2024-10-19 to 2026-10-19

Reported once. This model and its four strategies were fixed before these months were looked at, but the same months appeared in the earlier HMM reports.

| overlay | return | vol | sharpe | max_drawdown | exposure | turnover |
|---|---|---|---|---|---|---|
| buy-and-hold | 16.0% | 16.5% | 0.98 | 18.8% | 100.0% | 0.00 |
| vol target | 11.4% | 14.4% | 0.82 | 18.1% | 96.1% | 0.96 |
| cp vol target, 60-day regimes | 12.2% | 14.4% | 0.87 | 18.0% | 97.4% | 1.86 |
| cp vol x drift, 60-day regimes | 7.6% | 8.5% | 0.91 | 8.8% | 66.5% | 14.00 |
| cp vol target, 250-day regimes | 12.2% | 14.5% | 0.87 | 18.0% | 97.4% | 1.37 |
| cp vol x drift, 250-day regimes | 8.2% | 10.0% | 0.84 | 9.9% | 77.4% | 9.40 |

### Drawdown episodes in these months, best strategy

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2025-02-19 | 2025-04-08 | 18.8% | 18.0% | 34 | 2 | 26.4% | 17.5% |


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
