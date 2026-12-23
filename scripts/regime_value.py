"""Phases 0-2 of docs/REGIME_V2_PLAN.md: daily baselines and the regime-value report.

    pip install -e ".[demo]"
    python scripts/regime_value.py            # writes docs/REGIME_VALUE.md

Downloads daily SPY, ^VIX and ^VIX3M (Yahoo) and BAA10Y and T10Y3M (FRED),
then reports, out of sample from TEST_START:

1. the baseline overlays every regime model must beat, after a one-day
   trading delay and costs;
2. a score line and a regime-value table (`daily.regime_score`,
   `daily.regime_value`) for each regime model, every one walked forward
   with annual refits on all earlier days:
   - the Phase 0 HMM: the hourly pipeline's five features, expanding z;
   - the Phase 1 HMM: return and risk (Shu, Yu & Mulvey 2024) plus log VIX,
     the variance risk premium and the 21-day Baa-spread change, z-scored
     on each training window, states labelled by risk rank;
   - statistical jump models (`jump.py`) on the Phase 1 features, at fixed
     jump penalties and with the penalty chosen inside each training window;
   next to two reference regimes that need no model: SPY against its
   200-day average, and an inverted VIX term structure.

VIX/VIX3M is not an HMM input: VIX3M starts in 2006, which would leave too
little history before the 2005 test start.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from regime_trader.daily import (
    above_sma,
    buy_and_hold,
    drawdown_episodes,
    overlay,
    regime_score,
    regime_value,
    summarize,
    tsmom,
    vol_target,
)
from regime_trader.features import Z_FEATURES, compute_features, daily_features, standardize
from regime_trader.hmm import characterize, fit_hmm, forward_filter, select_states
from regime_trader.jump import fit_jump, online_states, risk_order
from regime_trader.metrics import bootstrap_sharpe_beats, deflated_sharpe, probability_of_overfitting
from regime_trader.refit import match_labels
from regime_trader.yahoo import download_daily, download_fred

OUT = Path(__file__).resolve().parents[1] / "docs" / "REGIME_VALUE.md"
TEST_START = pd.Timestamp("2005-01-01")
VALIDATION_DAYS = 3 * 252  # held out of the first fit to choose K
RESTARTS = 10
SEED = 20260107
PENALTIES = (1.0, 3.0, 10.0, 30.0, 100.0)  # the grid a jump model's penalty is chosen from
COST_BPS = 2.0
HOLDOUT_MONTHS = 24  # the last 24 months: scored once, in their own section, and nowhere else
CANDIDATE = "HMM, Phase 1 features, risk-ranked: out in riskiest x vol target"
TRIALS_BEFORE_FAST_RULES = 30  # every configuration tried in Phases 1-3


def hmm_walk_forward(
    features: pd.DataFrame, close: pd.Series, frozen: bool, ranked: bool = False
) -> tuple[pd.Series, int]:
    """Daily HMM labels from TEST_START: K chosen once on data before it, then
    refitted every January on all earlier days. Each test year is filtered
    forward from the training data, so every label uses past days only.

    `frozen`: z-score `features` with each fit's training-window statistics
    (`standardize`). Otherwise `features` must already be z-scores.
    `ranked`: label states RISK_0 (calmest) ... by the volatility of their
    training days' returns, instead of the spec's CALM_UP/CHOP/STRESS/CRASH."""
    features = features.dropna()
    ret = np.log(close).diff().reindex(features.index).to_numpy()
    years = sorted({d.year for d in features.index if d >= TEST_START})

    labels = pd.Series(np.nan, index=features.index, dtype=object)
    previous, n_states = None, 0
    for year in years:
        train = np.asarray(features.index < pd.Timestamp(year, 1, 1))
        test = np.asarray(pd.DatetimeIndex(features.index).year == year)
        used = features[train | test]
        z = (standardize(used, features[train]) if frozen else used).to_numpy()
        fit_rows = int(train.sum())
        if previous is None:
            n_states = select_states(
                z[: fit_rows - VALIDATION_DAYS],
                z[fit_rows - VALIDATION_DAYS : fit_rows],
                (2, 3, 4, 5),
                RESTARTS,
                SEED,
            ).n_states
        model = characterize(fit_hmm(z[:fit_rows], n_states, RESTARTS, SEED), z[:fit_rows], ret[train])
        if previous is not None:
            model = match_labels(previous, model)
        filtered = forward_filter(model.hmm, z).filtered.argmax(axis=1)
        names = np.array(model.labels)
        if ranked:
            names = np.array([f"RISK_{r}" for r in risk_order(filtered[:fit_rows], ret[train], n_states)])
        labels[test] = names[filtered[fit_rows:]]
        previous = model
    return labels, n_states


def _out_in_riskiest(ranks: np.ndarray, n_states: int) -> np.ndarray:
    """The simple overlay used to choose a jump penalty: fully invested
    except in the riskiest state."""
    exposure: np.ndarray = (ranks < n_states - 1).astype(float)
    return exposure


def jm_walk_forward(
    features: pd.DataFrame, close: pd.Series, n_states: int, penalty: float | None
) -> tuple[pd.Series, list[float]]:
    """Jump-model labels RISK_0 (calmest) ... from TEST_START, refitted every
    January on all earlier days and run forward with `online_states`.

    With `penalty=None`, each refit chooses it from PENALTIES the way Shu,
    Yu & Mulvey (2024) do: fit on the training window minus its last
    VALIDATION_DAYS, run online over those days, and keep the penalty whose
    out-in-riskiest overlay has the best Sharpe there, after the trading
    delay and costs. The choice uses training days only."""
    features = features.dropna()
    ret = np.log(close).diff().reindex(features.index).to_numpy()
    years = sorted({d.year for d in features.index if d >= TEST_START})
    labels = pd.Series(np.nan, index=features.index, dtype=object)
    chosen = []
    for year in years:
        train = np.asarray(features.index < pd.Timestamp(year, 1, 1))
        test = np.asarray(pd.DatetimeIndex(features.index).year == year)
        z = standardize(features[train | test], features[train]).to_numpy()
        fit_rows = int(train.sum())
        lam = (
            penalty
            if penalty is not None
            else _choose_penalty(z[:fit_rows], ret[train], close, features.index[train], n_states)
        )
        model = fit_jump(z[:fit_rows], n_states, lam, RESTARTS, SEED)
        states = online_states(model, z)
        rank = risk_order(states[:fit_rows], ret[train], n_states)
        labels[test] = [f"RISK_{r}" for r in rank[states[fit_rows:]]]
        chosen.append(lam)
    return labels, chosen


def _choose_penalty(z: np.ndarray, ret: np.ndarray, close: pd.Series, days: pd.Index, n_states: int) -> float:
    split = len(z) - VALIDATION_DAYS
    valid_close = close.reindex(days[split:])
    sharpes = {}
    for lam in PENALTIES:
        model = fit_jump(z[:split], n_states, lam, RESTARTS, SEED)
        states = online_states(model, z)  # online through the validation days
        rank = risk_order(states[:split], ret[:split], n_states)
        exposure = pd.Series(_out_in_riskiest(rank[states[split:]], n_states), index=valid_close.index)
        sharpes[lam] = summarize(overlay(valid_close, exposure, cost_bps=COST_BPS).iloc[1:], exposure)[
            "sharpe"
        ]
    return max(sharpes, key=lambda lam: sharpes[lam])


RANKED = (
    "HMM, Phase 1 features, risk-ranked",
    "Jump model, K = 2, penalty chosen per refit",
    "Jump model, K = 3, penalty chosen per refit",
)


def regime_exposures(labels: pd.Series, close: pd.Series) -> dict[str, pd.Series]:
    """The fixed exposure maps for RISK_k labels (k = 0 is the calmest)."""
    rank = labels.dropna().str.removeprefix("RISK_").astype(int).reindex(close.index)
    top = float(rank.max())
    maps = {"out in riskiest": (rank < top).astype(float), "graded": 1.0 - rank / top}
    target = vol_target(close)
    maps |= {f"{how} x vol target": e * target for how, e in list(maps.items())}
    return {how: e.where(rank.notna()) for how, e in maps.items()}


def fast_exposures(labels: pd.Series, close: pd.Series, term: pd.Series) -> dict[str, pd.Series]:
    """Four faster exit and re-entry rules for a risk-ranked model, fixed
    before any of them was run (Phase 4 found the regime exits late and
    re-enters late after V-shaped bottoms). Each holds the vol-target
    exposure except while its `out` condition holds:

    re-enter on trend          riskiest state and SPY below its 50-day average
    re-enter on calm vol       riskiest state and recent vol above 1.25x long-run
    also exit on VIX inversion riskiest state, or VIX / VIX3M >= 1
    trend + VIX inversion      (riskiest and below the 50-day average), or VIX / VIX3M >= 1
    """
    rank = labels.dropna().str.removeprefix("RISK_").astype(int).reindex(close.index)
    riskiest = rank == rank.max()
    below_trend = close < close.rolling(50).mean()
    target = vol_target(close)
    inverted = term.reindex(close.index) >= 1.0  # False before VIX3M exists (July 2006)
    rules = {
        "re-enter on trend": riskiest & below_trend,
        "re-enter on calm vol": riskiest & (target < 0.8),
        "also exit on VIX inversion": riskiest | inverted,
        "trend + VIX inversion": (riskiest & below_trend) | inverted,
    }
    return {f"fast: {how}": ((~out).astype(float) * target).where(rank.notna()) for how, out in rules.items()}


def _episodes_table(episodes: pd.DataFrame) -> str:
    if episodes.empty:
        return "No SPY drawdown worse than 10%."
    shown = episodes.copy()
    for column in ("spy_drawdown", "overlay_drawdown", "rebound_spy", "rebound_overlay"):
        shown[column] = [f"{v:.1%}" for v in shown[column]]
    for column in ("exit_days", "reentry_days"):
        shown[column] = ["never" if np.isnan(v) else f"{v:.0f}" for v in shown[column]]
    header = "| " + " | ".join(shown.columns) + " |"
    rule = "|" + "---|" * len(shown.columns)
    return "\n".join([header, rule, *("| " + " | ".join(map(str, r)) + " |" for r in shown.to_numpy())])


def _days(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_axis(pd.DatetimeIndex(frame.index).tz_localize(None).normalize())


def _table(frame: pd.DataFrame, percent: tuple[str, ...]) -> str:
    shown = frame.copy()
    for column in shown.columns:
        values = shown[column].astype(float)
        shown[column] = [f"{v:.1%}" if column in percent else f"{v:.2f}" for v in values]
    header = "| " + " | ".join([str(shown.index.name or ""), *shown.columns]) + " |"
    rule = "|" + "---|" * (len(shown.columns) + 1)
    rows = [
        f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(shown.index, shown.values, strict=True)
    ]
    return "\n".join([header, rule, *rows])


def main(out: Path) -> None:
    raw = download_daily(["SPY", "^VIX", "^VIX3M"])
    spy = raw.xs("SPY", axis=1, level=1)[["open", "high", "low", "close", "volume"]].dropna()
    closes = raw["close"].set_axis(pd.DatetimeIndex(raw.index).tz_localize(None).normalize())
    day = pd.DatetimeIndex(spy.index).tz_localize(None).normalize()
    close, vix, vix3m = (closes[s].reindex(day) for s in ("SPY", "^VIX", "^VIX3M"))
    fred = {s: download_fred(s).reindex(day, method="ffill") for s in ("BAA10Y", "T10Y3M")}

    exposures = {
        "buy-and-hold": buy_and_hold(close),
        "vol target": vol_target(close),
        "200-day SMA": above_sma(close),
        "12-1 TSMOM": tsmom(close),
    }
    holdout_start = close.index[-1] - pd.DateOffset(months=HOLDOUT_MONTHS)
    test = (close.index >= TEST_START) & (close.index < holdout_start)  # development: never the holdout
    holdout = close.index >= holdout_start
    graded_before = holdout_start - pd.Timedelta(days=31)  # forward outcomes may not reach the holdout

    def development(labels: pd.Series) -> pd.Series:
        return labels[(labels.index >= TEST_START) & (labels.index < graded_before)]

    base_returns = {name: overlay(close, e, cost_bps=COST_BPS) for name, e in exposures.items()}
    baselines = pd.DataFrame(
        {name: summarize(base_returns[name][test], e) for name, e in exposures.items()}
    ).T
    baselines.index.name = "overlay"

    phase0 = _days(compute_features(spy))[list(Z_FEATURES)]
    phase1 = daily_features(close, vix, fred["BAA10Y"])
    models: dict[str, pd.Series] = {}
    notes: list[str] = []
    models["HMM, Phase 0 features"], _ = hmm_walk_forward(phase0, close, frozen=False)
    models["HMM, Phase 1 features, risk-ranked"], k = hmm_walk_forward(
        phase1, close, frozen=True, ranked=True
    )
    notes.append(f"Phase 1 HMM: K = {k}, chosen once by out-of-sample likelihood.")
    for lam in (3.0, 10.0, 30.0):
        models[f"Jump model, K = 2, penalty {lam:g}"], _ = jm_walk_forward(phase1, close, 2, lam)
    for n_states in (2, 3):
        name = f"Jump model, K = {n_states}, penalty chosen per refit"
        models[name], chosen = jm_walk_forward(phase1, close, n_states, None)
        notes.append(f"{name}: " + ", ".join(f"{lam:g}" for lam in chosen) + " (2005 onward).")
        print(f"fitted: {name}", file=sys.stderr)
    term = (vix / vix3m).where(vix3m.notna())
    models["SPY vs 200-day SMA"] = above_sma(close).map({1.0: "ABOVE", 0.0: "BELOW"})
    models["VIX term structure (VIX / VIX3M >= 1 is INVERTED)"] = (
        term.dropna().ge(1.0).map({True: "INVERTED", False: "NORMAL"})
    )
    pct = ("share", "fwd_vol_5d", "fwd_vol_21d", "fwd_ret_21d", "p_dd5_21d")
    scores = pd.DataFrame(
        {name: regime_score(development(labels), close) for name, labels in models.items()}
    ).T
    scores.index.name = "regime model"
    trial_exposures = {
        f"{name}: {how}": e
        for name, labels in models.items()
        if name in RANKED
        for how, e in regime_exposures(labels, close).items()
    }
    fast = {f"{RANKED[0]}: {how}": e for how, e in fast_exposures(models[RANKED[0]], close, term).items()}
    trial_exposures |= fast
    trial_returns = {name: overlay(close, e, cost_bps=COST_BPS) for name, e in trial_exposures.items()}
    overlays = pd.DataFrame(
        {name: summarize(trial_returns[name][test], e) for name, e in trial_exposures.items()}
    ).T
    overlays.index.name = "overlay"

    trials = pd.DataFrame({name: r[test] for name, r in trial_returns.items()})
    trial_sharpes = trials.mean() / trials.std(ddof=1)
    n_trials = TRIALS_BEFORE_FAST_RULES + len(fast)
    new_candidate = str(trial_sharpes[list(fast)].idxmax())  # chosen on the development period only
    pbo = probability_of_overfitting(trials)

    def validate(name: str) -> pd.Series:
        return pd.Series(
            {
                f"deflated Sharpe probability, {len(trials.columns)} trials": deflated_sharpe(
                    trials[name], len(trials.columns), float(trial_sharpes.var())
                ),
                f"deflated Sharpe probability, {n_trials} trials (everything tried)": deflated_sharpe(
                    trials[name], n_trials, float(trial_sharpes.var())
                ),
                "bootstrap P(Sharpe > vol target)": bootstrap_sharpe_beats(
                    trials[name], base_returns["vol target"][test]
                ),
                "bootstrap P(Sharpe > buy-and-hold)": bootstrap_sharpe_beats(
                    trials[name], base_returns["buy-and-hold"][test]
                ),
            }
        )

    candidates = {"Phase 4 candidate": CANDIDATE, "new candidate": new_candidate}
    validation = pd.DataFrame({label: validate(name) for label, name in candidates.items()})
    validation.index.name = "check"
    before = close.index < holdout_start
    episode_sections = []
    for label, name in candidates.items():
        episodes = drawdown_episodes(close[before], trial_exposures[name][before], cost_bps=COST_BPS)
        if len(episodes):
            episodes = episodes[pd.to_datetime(episodes["peak"]) >= TEST_START]
        episode_sections.append(f"### Drawdown episodes, {label}\n\n{_episodes_table(episodes)}")
    late_sections = []
    for label, name in candidates.items():
        late = drawdown_episodes(close, trial_exposures[name], cost_bps=COST_BPS)
        if len(late):
            late = late[pd.to_datetime(late["trough"]) >= holdout_start]
        late_sections.append(f"### Holdout drawdown episodes, {label}\n\n{_episodes_table(late)}")
    scored = {name: (trial_returns[name], trial_exposures[name]) for name in candidates.values()}
    scored |= {name: (base_returns[name], exposures[name]) for name in exposures}
    holdout_table = pd.DataFrame({name: summarize(r[holdout], e) for name, (r, e) in scored.items()}).T
    holdout_table.index.name = "overlay"
    sections = [
        f"### {name}\n\n{_table(regime_value(development(labels), close), pct)}"
        for name, labels in models.items()
    ]

    first, last = close.index[test][0].date(), close.index[test][-1].date()
    credit = fred["BAA10Y"][test]
    text = "\n\n".join(
        [
            "# Regime value report (generated)",
            "<!-- Written by scripts/regime_value.py; do not edit by hand. -->",
            f"Daily SPY (dividend-adjusted), walked forward out of sample. Development period {first} "
            f"to {last}; the last {HOLDOUT_MONTHS} months, from {holdout_start.date()}, are the locked "
            "holdout and appear only in their own section. Exposures are decided at each close, traded "
            "one close later, and charged 2 bps per unit traded.",
            "## Baselines every regime overlay must beat",
            _table(baselines, ("return", "vol", "max_drawdown", "exposure")),
            "Turnover is one-way exposure traded per year (1.0 = one full position in or out).",
            "## Phase 3 (research): regime overlays",
            "Fixed maps from each risk-ranked model's state to SPY exposure, chosen before looking at "
            "results: *out in riskiest* holds 100% except in the riskiest state; *graded* holds "
            "1 - rank / (K - 1); *x vol target* multiplies either by the vol-target exposure. Same "
            "delay and costs as the baselines; compare with the table above.",
            _table(overlays, ("return", "vol", "max_drawdown", "exposure")),
            "## Phase 4: validation (development period only)",
            f"**Phase 4 candidate:** {CANDIDATE}. The Phase 1 HMM (return/risk plus VIX, VRP and "
            "Baa-spread features, z-scored on each training window, K chosen once by out-of-sample "
            "likelihood, refitted every January, states ranked by risk) holds SPY except in its "
            "riskiest state, scaled by the vol-target exposure (10-day half-life, no leverage).",
            f"**New candidate:** {new_candidate}, the best development Sharpe of the four faster exit "
            "and re-entry rules (`fast_exposures`), which were fixed before any of them was run: "
            "*re-enter on trend* (out only while the riskiest state and SPY below its 50-day average), "
            "*re-enter on calm vol* (out only while the riskiest state and recent vol above 1.25x "
            "long-run), *also exit on VIX inversion* (out in the riskiest state or when VIX/VIX3M >= 1), "
            "and *trend + VIX inversion*. They are counted as 4 more trials.",
            _table(validation, ("Phase 4 candidate", "new candidate")),
            f"PBO, CSCV over all {len(trials.columns)} overlays (16 blocks): **{pbo:.1%}**.",
            "The deflated Sharpe probability is the chance that the true Sharpe beats the best Sharpe "
            "expected from that many unskilled trials (Bailey & Lopez de Prado 2014); 0.95 is the usual "
            "bar. PBO is the share of in-sample/out-of-sample splits in which the in-sample best overlay "
            "ranks in the bottom half out of sample (Bailey et al. 2017); the plan's bar is below 0.2. "
            "The bootstrap resamples 21-day blocks of paired daily returns and is not adjusted for the "
            "trials.",
            *episode_sections,
            "Exit and re-entry count trading days until the held exposure crossed 50%, from the SPY "
            "peak and from the trough. Rebounds are the 63 days after the trough.",
            f"## Locked holdout: {holdout_start.date()} to {close.index[-1].date()}",
            "Scored with both candidates frozen. **Caveat:** these months were visible in the Phase 0-3 "
            "reports and in the first Phase 4 report, so this holdout is not clean for either "
            "candidate. The first clean test is data after 2026-10-19 (paper trading).",
            _table(holdout_table, ("return", "vol", "max_drawdown", "exposure")),
            *late_sections,
            "## Regime models compared",
            "Out of sample, per model: states used, switches a year, and the share of the variance of "
            "forward 21-day volatility and of the 5%-drawdown event explained by the state calls "
            "(0 = the states say nothing). The VIX term-structure row starts in July 2006.",
            _table(scores, ("r2_fwd_vol_21d", "r2_p_dd5_21d")),
            "Penalties chosen per refit: " + " ".join(notes),
            f"Trials: {len(PENALTIES)} penalties x 2 state counts per refit for the chosen-penalty models, "
            "3 fixed penalties, and the 4 HMM feature sets of Phase 1. The chosen-penalty rows are the "
            "honest ones; the fixed-penalty rows show sensitivity.",
            "## Regime value per state",
            "Per state, out of sample: time share, mean run length and runs a year, then what "
            "followed the days the state was called: annualized forward volatility, the forward "
            "21-day return, and the chance of a drawdown worse than 5% within 21 days. "
            "A useful regime model separates these more sharply than the two model-free references.",
            *sections,
            "## Other inputs",
            f"BAA10Y (Moody's Baa minus 10-year, the long credit-spread series): mean {credit.mean():.2f}, "
            f"max {credit.max():.2f} over the test period. T10Y3M (10-year minus 3-month): "
            f"{int((fred['T10Y3M'][test] < 0).sum())} inverted days. FRED serves only three years of the "
            "ICE high-yield OAS, so it is not used.",
        ]
    )
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
