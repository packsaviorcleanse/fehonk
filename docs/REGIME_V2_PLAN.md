# Regime model v2: improvement plan

Plan for `vincal848/regime-trader`, based on the code as of 2026-10-19 and
the demo walk-forward in `docs/DEMO_RESULTS.md` (Sharpe −0.96 vs buy-and-hold 1.08).

## 1. What the repo's own results say is wrong

| # | Problem | Evidence in the repo |
|---|---|---|
| 1 | **Wrong timescale.** Regimes are fitted on hourly bars. Hourly SPY returns are mostly noise, so EM finds fast-switching states and the switching rules (70% / 3-bar hold / 7-bar cooldown) then have to fight the model. | Every refit picks K=3: two near-identical CALM_UP shades plus CRASH. CHOP and STRESS never appear. |
| 2 | **Too little history.** Yahoo hourly data covers about 2 years, so the model has never seen 2008, 2020 or 2022. | `yahoo.py` downloads `730d`. The spec wants data from 2018, which needs IBKR. |
| 3 | **Features carry little regime information.** Hourly `ret` as an emission feature is noise, `trend` dominates the state split, the expanding-window z-scores drift as history grows, and there is no forward-looking (implied vol, credit) input. | README "future interests" already suspects trend dominates. |
| 4 | **Labels come from noisy hourly mean returns.** At hourly frequency the sign of μ is barely estimable, so the CALM_UP vs CHOP split is arbitrary. | `label_states` keys on `mean > 0`. |
| 5 | **The strategy gives the regime's value away.** Regimes are used to gate momentum-burst entries (36% hit rate, ~2 bps a round trip). When calibration fails, sizing falls back to ¼ of the cap, so the system holds at most 25% SPY in calm bull markets. Buy-and-hold beats it by construction. | 16 of 22 refits ran at quarter cap. All losses came from the CALM_UP playbooks. |
| 6 | **Calibration grades the model against itself.** Brier is scored against the *next refit's smoothed states*, not against anything observable. A model can be "calibrated" and still useless. | `calibration.state_calibration`. |
| 7 | **The gates suit a stock picker, not a regime overlay.** Per-trade hit rate > 55% means little for an exposure overlay. Sharpe > 1.5 on SPY timing is beyond almost every published result. The baseline that matters in industry, volatility targeting, is missing. | `metrics.Gates`. |

None of this is a coding bug. The plumbing (causal filter, future-perturbation
test, locked holdout, trial counter, `adopt_fit`) is better than most published
work and should all be kept.

## 2. What industry and academic practice does instead

- **Daily or weekly data and long history.** Hamilton (1989); Ang & Bekaert (2002);
  Guidolin & Timmermann (2007); Kritzman, Page & Turkington (2012). Regime models for
  equity allocation run on daily or lower frequencies, over decades.
- **Statistical jump models (JM) rather than Gaussian HMMs.** Bemporad et al. (2018) "Fitting
  jump models"; Nystrup, Lindström & Madsen (2020) "Learning hidden Markov models with
  persistent states by penalizing jumps"; Nystrup, Kolm & Lindström (2021) "Feature
  selection in jump models". A jump penalty λ enforces persistence directly, which avoids
  the fast switching above, is robust to non-Gaussian returns, and cuts turnover.
- **Shu, Yu & Mulvey (2024)**, "Downside risk reduction using regime-switching signals: a
  statistical jump model approach", *J. Asset Management* 25(5). This is the closest
  published template. It builds a 2-state bull/bear JM on daily index returns, with
  return/risk features (EWM downside deviation and EWM return/Sortino at several half-lives),
  λ chosen by time-series CV, and a 1-day trading delay plus costs, over 1990–2023 on US,
  German and Japanese indices. The reference implementation is the `jumpmodels`
  Python package by the same author.
- **Market-implied inputs.** State Street's Market Regime Indicator and similar sell-side
  "risk-on/off" models are built from implied vol (VIX), the VIX term structure
  (VIX/VIX3M), and credit spreads. Kritzman et al.'s turbulence index is another option.
  These lead realized-return features.
- **Volatility targeting is the baseline to beat.** Moreira & Muir (2017) "Volatility-managed
  portfolios"; Harvey et al. (2018) "The impact of volatility targeting". A large share of
  any SPY regime model's "edge" is just lower exposure when vol is high. If the regime model
  cannot beat a vol-target rule, it adds nothing.
- **Simple trend baselines:** 10-month / 200-day SMA (Faber 2007) and time-series momentum
  (Moskowitz, Ooi & Pedersen 2012).
- **Overfitting controls:** Deflated Sharpe Ratio (Bailey & López de Prado 2014) and
  probability of backtest overfitting via CSCV (Bailey, Borwein, López de Prado & Zhu 2017).
  The repo already counts trials, so these drop straight in.

## 3. The plan

Each phase ends in a measurable go/no-go, so a dead end costs one phase, not five.

### Phase 0: measure before changing the model (small, do first)

1. **Daily data, long history.** Add `download_daily` to `yahoo.py`: SPY daily from 1993,
   `^VIX` (1990), `^VIX3M` (2006), plus two FRED series via CSV URL with no API key,
   HY OAS (`BAMLH0A0HYM2`, 1996) and 10y–3m (`T10Y3M`). This removes the "needs IBKR" blocker
   for the acceptance run.
2. **Baselines in `metrics`/`backtest`:** buy-and-hold, vol-target (target = SPY's long-run
   vol, 21d EWM realized vol, daily rebalance, 1-day delay), 200-day SMA, and 12-1 TSMOM.
   All use the same cost model.
3. **A regime-value report** for any state model, independent of playbooks. Per state, it
   shows forward 5d/21d realized vol, forward 21d return, P(drawdown > 5% within 21d),
   time share, mean duration, and switches per year.
   A regime model is useful only if these differ materially and *out of sample*.
4. Run the **current HMM on daily data** through that report. This gives a free answer
   to "was it the model or the timescale?"

**Go/no-go:** none. This phase is instrumentation. Everything later is judged by it.

### Phase 1: daily timescale and better features

1. Fit and decide regimes on **daily** bars, with the decision at the close and the trade at
   the next open (or MOC with a 1-day delay, as in Shu et al.). Hourly bars stay for
   execution, staleness and risk checks only.
2. Replace the five hourly features with a small daily set (≤ 8):
   - Return/risk, following Shu et al.: log EWM downside deviation and EWM mean return (or
     Sortino) at half-lives 5, 10 and 21 days.
   - Market-implied: log VIX, VIX/VIX3M (term-structure inversion is a strong stress
     signal), VIX minus 21d realized vol (the variance risk premium), and the 21d change
     in HY OAS.
3. **Standardize on the training window's statistics** (frozen at each refit) instead of
   the expanding t−1 window, so feature scales stay fixed while a fit is live. The
   future-perturbation test must still pass.

**Go/no-go:** the daily HMM on the new features must show separated forward-vol and
forward-drawdown rates by state in the Phase 0 report, out of sample.

### Phase 2: a statistical jump model next to the HMM

1. Add a JM fitter alongside `hmm.py`, with the same `RegimeModel` output so `refit`,
   `adopt_fit` and the engine stay unchanged. Prototype with the `jumpmodels`
   package first. If it wins, port it to numpy (~60 lines: alternate centroid
   updates with a DP state decode that has a λ penalty per jump) to keep
   dependencies and `mypy --strict` clean.
2. **Causality:** the offline fit decodes the training window (like Viterbi), which is
   fine for fitting. Live inference must be the online version: at each day,
   pick the state minimizing `loss(x_t, θ_k) + λ·1[k ≠ s_{t−1}]` using only data up to t.
   Extend the architecture test so the offline decode is confined to fitting, and keep
   the future-perturbation test as the guard.
3. **Start with K = 2 (bull/bear)** and label by downside deviation/vol, not by mean return.
   Try K = 3 only if it beats K = 2 in Phase 4.
4. Choose λ by **time-series CV inside each training window only** (Shu et al.), counting each λ
   as a trial.
5. With persistence built into the model, the hysteresis/cooldown rules in `switching.py`
   should become unnecessary. Ablate them; delete them if they don't help.
6. Optional comparison, kept only if it wins: the continuous JM (probabilistic state
   output) for sizing.

**Go/no-go:** the JM beats the daily HMM in the regime-value report, with fewer switches a year.

### Phase 3: make the strategy an exposure overlay

1. Replace hourly playbook entries with a **regime → target exposure map**. For example,
   bull 100% and bear 0–30%, with each level chosen in training only. Optionally multiply by
   a vol-target scalar within each regime.
2. Rebalance daily with a **no-trade band** (e.g. ignore exposure changes < 10%) and a 1-day
   delay. This attacks the cost drag that killed the demo.
3. Keep the playbook files as the place exposures live (`max_size` per state). The entry and exit
   grammar can remain for later experiments, but it is no longer the default path.
4. `risk.py` stays untouched: same caps, kill switch and approvals.

### Phase 4: calibration, validation, gates

1. **Outcome-based calibration** replaces the self-graded check: score
   P(bear) against an observable event, such as next-21d realized vol above its 75th
   percentile, or a drawdown over 5% within 21d. Use Brier against climatology and
   reliability tables, both already in `calibration.py`. Only this unlocks
   probability-weighted sizing.
2. **Walk-forward:** expanding window, first fit 1993–2004 (or 2006 if VIX3M is used),
   annual refit with a monthly check, trading out of sample 2005 to the present.
   **Lock the last 24 months** as the holdout.
3. **Episode table**: for 2000–02, 2008, Aug 2011, 2015–16, Q4 2018, Mar 2020, 2022 and
   Apr 2025, show detection lag (days from peak), drawdown avoided, and re-entry lag
   (missed rebound).
   This is where regime models usually fail: they exit late and re-enter late.
4. **Revised gates** (needs your sign-off, because the spec says gates are never loosened.
   This replaces gates of the wrong type rather than loosening them):
   - Sharpe ≥ buy-and-hold **and** ≥ vol-target, after costs;
   - max drawdown ≤ 0.6 × buy-and-hold's;
   - Deflated Sharpe probability > 0.95, given the trial counter;
   - PBO (CSCV) < 0.2 across the configurations tried;
   - turnover ≤ ~12 round trips a year;
   - drop per-trade hit rate.

### Phase 5: only after Phase 4 passes

- Hourly crash overlay: the daily regime sets exposure, and the existing hourly
  STRESS/CRASH logic may only *cut* it intraday.
- Hedges or shorts in the bear regime, behind their own gates.
- Multi-asset regimes (SPY/TLT/GLD), following Nystrup et al. (2017).
- Hidden semi-Markov durations or the sparse JM, if regime durations look wrong.

### Not doing

- More HMM states (K up to 5) or more hourly features. That is the current failure mode.
- Deep-learning regime classifiers. With ~30 years of daily data, there are too few
  regime episodes to train them.
- Claude in the state layer. The nightly loop stays a proposer, judged by the gates.

## 4. Order of work and rough size

| Phase | Main files | Size |
|---|---|---|
| 0 | `yahoo.py`, `metrics.py`, `backtest.py`, a new report in `scripts/` | small |
| 1 | `features.py`, `bars.py` (daily schema), `engine.py` (daily decision) | medium |
| 2 | new `jump.py`, `refit.py`, `tests/test_architecture.py` | medium |
| 3 | `engine.py`, `sizing.py`, `playbooks/*.md`, `switching.py` (deletions) | small–medium |
| 4 | `calibration.py`, `metrics.py`, `backtest.py`, `docs/SPEC.md` | medium |

Keep the house rules for every step: failing test first, `CHANGELOG.md` entry,
CI green, and the future-perturbation test passing.

## 5. Honest prior

Published SPY regime overlays, including Shu et al., mostly win on **drawdown and Sharpe
versus buy-and-hold** over long samples (check Shu et al.'s tables for exact figures).
They often lag on raw return in strong bull runs, and they rarely reach Sharpe 1.5. The realistic target is
"beats buy-and-hold and vol targeting on risk-adjusted terms with much smaller drawdowns",
not the original prompt's gates.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
