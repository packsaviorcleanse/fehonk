# Regime value report (generated)

<!-- Written by scripts/regime_value.py; do not edit by hand. -->

Daily SPY (dividend-adjusted), walked forward out of sample. Development period 2005-01-03 to 2024-10-18; the last 24 months, from 2024-10-19, are the locked holdout and appear only in their own section. Exposures are decided at each close, traded one close later, and charged 2 bps per unit traded.

## Baselines every regime overlay must beat

| overlay | return | vol | sharpe | max_drawdown | exposure | turnover |
|---|---|---|---|---|---|---|
| buy-and-hold | 10.4% | 19.1% | 0.61 | 55.2% | 100.0% | 0.00 |
| vol target | 10.7% | 14.2% | 0.79 | 36.8% | 93.3% | 1.67 |
| 200-day SMA | 7.6% | 11.6% | 0.69 | 23.7% | 79.6% | 6.47 |
| 12-1 TSMOM | 9.0% | 14.6% | 0.66 | 33.7% | 82.7% | 4.55 |

Turnover is one-way exposure traded per year (1.0 = one full position in or out).

## Phase 3 (research): regime overlays

Fixed maps from each risk-ranked model's state to SPY exposure, chosen before looking at results: *out in riskiest* holds 100% except in the riskiest state; *graded* holds 1 - rank / (K - 1); *x vol target* multiplies either by the vol-target exposure. Same delay and costs as the baselines; compare with the table above.

| overlay | return | vol | sharpe | max_drawdown | exposure | turnover |
|---|---|---|---|---|---|---|
| HMM, Phase 1 features, risk-ranked: out in riskiest | 11.1% | 12.6% | 0.90 | 30.2% | 82.9% | 2.33 |
| HMM, Phase 1 features, risk-ranked: graded | 6.6% | 8.1% | 0.83 | 14.7% | 60.2% | 3.39 |
| HMM, Phase 1 features, risk-ranked: out in riskiest x vol target | 11.2% | 11.9% | 0.95 | 21.6% | 81.5% | 2.60 |
| HMM, Phase 1 features, risk-ranked: graded x vol target | 6.6% | 8.0% | 0.84 | 14.8% | 59.7% | 3.48 |
| Jump model, K = 2, penalty chosen per refit: out in riskiest | 6.4% | 9.7% | 0.69 | 16.9% | 64.8% | 3.24 |
| Jump model, K = 2, penalty chosen per refit: graded | 6.4% | 9.7% | 0.69 | 16.9% | 64.8% | 3.24 |
| Jump model, K = 2, penalty chosen per refit: out in riskiest x vol target | 6.4% | 9.5% | 0.70 | 16.7% | 64.6% | 3.28 |
| Jump model, K = 2, penalty chosen per refit: graded x vol target | 6.4% | 9.5% | 0.70 | 16.7% | 64.6% | 3.28 |
| Jump model, K = 3, penalty chosen per refit: out in riskiest | 10.0% | 13.5% | 0.77 | 34.7% | 87.7% | 1.72 |
| Jump model, K = 3, penalty chosen per refit: graded | 8.3% | 10.2% | 0.83 | 20.9% | 71.8% | 2.02 |
| Jump model, K = 3, penalty chosen per refit: out in riskiest x vol target | 10.0% | 12.5% | 0.82 | 29.3% | 85.3% | 2.24 |
| Jump model, K = 3, penalty chosen per refit: graded x vol target | 8.2% | 9.9% | 0.85 | 16.0% | 70.5% | 2.31 |
| HMM, Phase 1 features, risk-ranked: fast: re-enter on trend | 10.7% | 12.4% | 0.88 | 27.1% | 85.1% | 4.15 |
| HMM, Phase 1 features, risk-ranked: fast: re-enter on calm vol | 10.4% | 12.8% | 0.84 | 33.0% | 86.9% | 3.33 |
| HMM, Phase 1 features, risk-ranked: fast: also exit on VIX inversion | 9.5% | 11.1% | 0.88 | 20.5% | 78.1% | 9.87 |
| HMM, Phase 1 features, risk-ranked: fast: trend + VIX inversion | 8.7% | 11.6% | 0.78 | 25.6% | 81.6% | 11.50 |

## Phase 4: validation (development period only)

**Phase 4 candidate:** HMM, Phase 1 features, risk-ranked: out in riskiest x vol target. The Phase 1 HMM (return/risk plus VIX, VRP and Baa-spread features, z-scored on each training window, K chosen once by out-of-sample likelihood, refitted every January, states ranked by risk) holds SPY except in its riskiest state, scaled by the vol-target exposure (10-day half-life, no leverage).

**New candidate:** HMM, Phase 1 features, risk-ranked: fast: re-enter on trend, the best development Sharpe of the four faster exit and re-entry rules (`fast_exposures`), which were fixed before any of them was run: *re-enter on trend* (out only while the riskiest state and SPY below its 50-day average), *re-enter on calm vol* (out only while the riskiest state and recent vol above 1.25x long-run), *also exit on VIX inversion* (out in the riskiest state or when VIX/VIX3M >= 1), and *trend + VIX inversion*. They are counted as 4 more trials.

| check | Phase 4 candidate | new candidate |
|---|---|---|
| deflated Sharpe probability, 16 trials | 100.0% | 99.9% |
| deflated Sharpe probability, 34 trials (everything tried) | 100.0% | 99.9% |
| bootstrap P(Sharpe > vol target) | 94.2% | 85.4% |
| bootstrap P(Sharpe > buy-and-hold) | 98.3% | 96.0% |

PBO, CSCV over all 16 overlays (16 blocks): **50.1%**.

The deflated Sharpe probability is the chance that the true Sharpe beats the best Sharpe expected from that many unskilled trials (Bailey & Lopez de Prado 2014); 0.95 is the usual bar. PBO is the share of in-sample/out-of-sample splits in which the in-sample best overlay ranks in the bottom half out of sample (Bailey et al. 2017); the plan's bar is below 0.2. The bootstrap resamples 21-day blocks of paired daily returns and is not adjusted for the trials.

### Drawdown episodes, Phase 4 candidate

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2007-10-09 | 2009-03-09 | 55.2% | 20.0% | 25 | 26 | 39.2% | 6.2% |
| 2015-07-20 | 2016-02-11 | 13.0% | 17.3% | 27 | 0 | 13.5% | 12.8% |
| 2018-01-26 | 2018-02-08 | 10.1% | 10.3% | never | 0 | 6.0% | 2.6% |
| 2018-09-20 | 2018-12-24 | 19.3% | 9.2% | 26 | 14 | 19.9% | 7.9% |
| 2020-02-19 | 2020-03-23 | 33.7% | 11.9% | 8 | 94 | 39.9% | 0.0% |
| 2022-01-03 | 2022-10-12 | 24.5% | 14.8% | 38 | 32 | 11.8% | 3.2% |

### Drawdown episodes, new candidate

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2007-10-09 | 2009-03-09 | 55.2% | 27.0% | 25 | 26 | 39.2% | 8.5% |
| 2015-07-20 | 2016-02-11 | 13.0% | 17.6% | 27 | 0 | 13.5% | 12.8% |
| 2018-01-26 | 2018-02-08 | 10.1% | 10.3% | never | 0 | 6.0% | 2.6% |
| 2018-09-20 | 2018-12-24 | 19.3% | 9.2% | 26 | 14 | 19.9% | 7.9% |
| 2020-02-19 | 2020-03-23 | 33.7% | 13.5% | 8 | 40 | 39.9% | 3.3% |
| 2022-01-03 | 2022-10-12 | 24.5% | 20.3% | 38 | 14 | 11.8% | 0.3% |

Exit and re-entry count trading days until the held exposure crossed 50%, from the SPY peak and from the trough. Rebounds are the 63 days after the trough.

## Locked holdout: 2024-10-19 to 2026-10-19

Scored with both candidates frozen. **Caveat:** these months were visible in the Phase 0-3 reports and in the first Phase 4 report, so this holdout is not clean for either candidate. The first clean test is data after 2026-10-19 (paper trading).

| overlay | return | vol | sharpe | max_drawdown | exposure | turnover |
|---|---|---|---|---|---|---|
| HMM, Phase 1 features, risk-ranked: out in riskiest x vol target | 7.0% | 13.5% | 0.57 | 18.5% | 93.6% | 1.24 |
| HMM, Phase 1 features, risk-ranked: fast: re-enter on trend | 8.3% | 13.6% | 0.65 | 18.0% | 94.6% | 1.27 |
| buy-and-hold | 16.0% | 16.5% | 0.98 | 18.8% | 100.0% | 0.00 |
| vol target | 11.4% | 14.4% | 0.82 | 18.1% | 96.1% | 0.96 |
| 200-day SMA | 9.7% | 11.6% | 0.86 | 11.9% | 89.2% | 3.02 |
| 12-1 TSMOM | 14.1% | 16.4% | 0.89 | 18.8% | 99.4% | 2.02 |

### Holdout drawdown episodes, Phase 4 candidate

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2025-02-19 | 2025-04-08 | 18.8% | 18.5% | 34 | 27 | 26.4% | 6.0% |

### Holdout drawdown episodes, new candidate

| peak | trough | spy_drawdown | overlay_drawdown | exit_days | reentry_days | rebound_spy | rebound_overlay |
|---|---|---|---|---|---|---|---|
| 2025-02-19 | 2025-04-08 | 18.8% | 18.0% | 34 | 19 | 26.4% | 8.6% |

## Regime models compared

Out of sample, per model: states used, switches a year, and the share of the variance of forward 21-day volatility and of the 5%-drawdown event explained by the state calls (0 = the states say nothing). The VIX term-structure row starts in July 2006.

| regime model | states | switches_per_year | r2_fwd_vol_21d | r2_p_dd5_21d |
|---|---|---|---|---|
| HMM, Phase 0 features | 5.00 | 21.64 | 37.5% | 6.9% |
| HMM, Phase 1 features, risk-ranked | 4.00 | 8.59 | 31.7% | 7.3% |
| Jump model, K = 2, penalty 3 | 2.00 | 6.20 | 21.3% | 4.2% |
| Jump model, K = 2, penalty 10 | 2.00 | 4.06 | 20.2% | 4.5% |
| Jump model, K = 2, penalty 30 | 2.00 | 2.59 | 20.4% | 4.3% |
| Jump model, K = 2, penalty chosen per refit | 2.00 | 3.25 | 20.5% | 4.6% |
| Jump model, K = 3, penalty chosen per refit | 3.00 | 3.76 | 31.2% | 6.9% |
| SPY vs 200-day SMA | 2.00 | 6.50 | 27.4% | 6.1% |
| VIX term structure (VIX / VIX3M >= 1 is INVERTED) | 2.00 | 14.82 | 21.3% | 1.4% |

Penalties chosen per refit: Phase 1 HMM: K = 4, chosen once by out-of-sample likelihood. Jump model, K = 2, penalty chosen per refit: 100, 100, 100, 100, 100, 100, 10, 1, 1, 1, 100, 100, 100, 10, 1, 3, 3, 100, 100, 100, 100, 100 (2005 onward). Jump model, K = 3, penalty chosen per refit: 100, 100, 100, 30, 10, 30, 30, 100, 10, 3, 100, 100, 100, 100, 30, 30, 30, 30, 30, 100, 100, 3 (2005 onward).

Trials: 5 penalties x 2 state counts per refit for the chosen-penalty models, 3 fixed penalties, and the 4 HMM feature sets of Phase 1. The chosen-penalty rows are the honest ones; the fixed-penalty rows show sensitivity.

## Regime value per state

Per state, out of sample: time share, mean run length and runs a year, then what followed the days the state was called: annualized forward volatility, the forward 21-day return, and the chance of a drawdown worse than 5% within 21 days. A useful regime model separates these more sharply than the two model-free references.

### HMM, Phase 0 features

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| CALM_UP_1 | 40.1% | 20.49 | 4.93 | 9.7% | 11.1% | 0.7% | 9.0% |
| CALM_UP_3 | 31.6% | 14.10 | 5.64 | 12.3% | 13.7% | 1.3% | 14.9% |
| CALM_UP_2 | 17.2% | 16.69 | 2.59 | 20.8% | 21.0% | 1.0% | 29.8% |
| CRASH | 6.6% | 2.29 | 7.27 | 22.6% | 22.0% | 0.8% | 24.2% |
| STRESS | 4.6% | 9.16 | 1.27 | 44.3% | 40.9% | 1.0% | 46.3% |

### HMM, Phase 1 features, risk-ranked

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 34.2% | 38.55 | 2.24 | 9.0% | 10.5% | 0.8% | 8.1% |
| RISK_1 | 29.4% | 23.13 | 3.20 | 12.1% | 13.4% | 0.9% | 14.3% |
| RISK_2 | 19.3% | 23.93 | 2.03 | 17.1% | 17.3% | 1.5% | 19.0% |
| RISK_3 | 17.1% | 36.96 | 1.17 | 28.9% | 28.4% | 0.7% | 37.8% |

### Jump model, K = 2, penalty 3

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 66.1% | 52.89 | 3.15 | 10.4% | 12.0% | 0.8% | 11.6% |
| RISK_1 | 33.9% | 27.56 | 3.10 | 23.5% | 22.9% | 1.3% | 28.0% |

### Jump model, K = 2, penalty 10

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 66.1% | 79.95 | 2.08 | 10.6% | 12.1% | 0.7% | 11.4% |
| RISK_1 | 33.9% | 42.05 | 2.03 | 23.2% | 22.7% | 1.3% | 28.2% |

### Jump model, K = 2, penalty 30

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 67.8% | 129.31 | 1.32 | 10.8% | 12.3% | 0.8% | 11.7% |
| RISK_1 | 32.2% | 61.46 | 1.32 | 23.5% | 23.0% | 1.3% | 28.5% |

### Jump model, K = 2, penalty chosen per refit

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 64.6% | 97.12 | 1.68 | 10.6% | 12.0% | 0.8% | 11.2% |
| RISK_1 | 35.4% | 54.84 | 1.63 | 22.7% | 22.5% | 1.2% | 28.0% |

### Jump model, K = 3, penalty chosen per refit

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| RISK_0 | 55.8% | 120.30 | 1.17 | 10.5% | 11.8% | 0.9% | 9.5% |
| RISK_1 | 31.9% | 45.20 | 1.78 | 15.7% | 16.6% | 1.1% | 22.0% |
| RISK_2 | 12.3% | 35.94 | 0.86 | 32.3% | 31.3% | 0.8% | 39.0% |

### SPY vs 200-day SMA

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| ABOVE | 79.5% | 60.63 | 3.30 | 11.4% | 12.8% | 1.0% | 12.4% |
| BELOW | 20.5% | 15.92 | 3.25 | 28.1% | 27.2% | 0.9% | 35.4% |

### VIX term structure (VIX / VIX3M >= 1 is INVERTED)

| state | share | mean_run_days | runs_per_year | fwd_vol_5d | fwd_vol_21d | fwd_ret_21d | p_dd5_21d |
|---|---|---|---|---|---|---|---|
| NORMAL | 88.9% | 30.10 | 7.44 | 12.9% | 14.3% | 0.9% | 16.8% |
| INVERTED | 11.1% | 3.78 | 7.44 | 33.8% | 31.1% | 1.6% | 31.2% |

## Other inputs

BAA10Y (Moody's Baa minus 10-year, the long credit-spread series): mean 2.47, max 6.16 over the test period. T10Y3M (10-year minus 3-month): 859 inverted days. FRED serves only three years of the ICE high-yield OAS, so it is not used.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
