# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Statistical jump model: persistent regimes by penalizing jumps (regime v2 Phase 2).

A K-state jump model (Bemporad et al. 2018; Nystrup, Lindstrom & Madsen
2020; Shu, Yu & Mulvey 2024) fits centroids theta_k and a state path s_t
that minimize

    sum_t ||x_t - theta_{s_t}||^2  +  jump_penalty * #{t : s_t != s_{t-1}}

by coordinate descent: centroids are the means of their states' rows, and
the path is the exact minimizer given the centroids (dynamic programming).
The penalty sets persistence directly, instead of hoping that EM finds it;
with a zero penalty this is k-means.

**Fitting** decodes the whole training window, so its path uses later
rows (like Viterbi). That is fine for fitting and nothing else.

**Decisions** use `online_states`: the state at t is the last state of the
best path over rows 0..t, argmin_k V_t(k), where

    V_t(k) = ||x_t - theta_k||^2 + min_j (V_{t-1}(j) + jump_penalty * [j != k])

so row t uses rows <= t only (tests/test_jump.py perturbs the future).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class JumpModel:
    centroids: FloatArray  # (K, D)
    jump_penalty: float
    objective: float  # training loss plus penalties, for comparing restarts

    @property
    def n_states(self) -> int:
        return int(self.centroids.shape[0])


def _loss(x: FloatArray, centroids: FloatArray) -> FloatArray:
    """Squared distance from every row to every centroid: (T, K)."""
    distance: FloatArray = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return distance


def _forward_values(loss: FloatArray, jump_penalty: float) -> tuple[FloatArray, IntArray]:
    """V_t(k) for every row, and the best predecessor of each (t, k)."""
    T, K = loss.shape
    values = np.empty((T, K))
    previous = np.zeros((T, K), dtype=np.int64)
    values[0] = loss[0]
    penalty = jump_penalty * (1.0 - np.eye(K))  # [j, k]: the cost of moving j -> k
    for t in range(1, T):
        candidates = values[t - 1][:, None] + penalty
        previous[t] = candidates.argmin(axis=0)
        values[t] = loss[t] + candidates[previous[t], np.arange(K)]
    return values, previous


def _decode(loss: FloatArray, jump_penalty: float) -> tuple[IntArray, float]:
    """The path minimizing loss plus penalties over all rows (looks ahead)."""
    values, previous = _forward_values(loss, jump_penalty)
    path = np.empty(len(loss), dtype=np.int64)
    path[-1] = int(values[-1].argmin())
    for t in range(len(loss) - 1, 0, -1):
        path[t - 1] = previous[t, path[t]]
    return path, float(values[-1].min())


def online_states(model: JumpModel, x: FloatArray) -> IntArray:
    """The state at each row t from rows 0..t only: argmin_k V_t(k)."""
    values, _ = _forward_values(_loss(x, model.centroids), model.jump_penalty)
    states: IntArray = values.argmin(axis=1).astype(np.int64)
    return states


def fit_jump(
    x: FloatArray, n_states: int, jump_penalty: float, restarts: int = 10, seed: int = 0, max_iter: int = 50
) -> JumpModel:
    """Best of `restarts` coordinate-descent fits (k-means++ starts), by objective."""
    rng = np.random.default_rng(seed)
    best: JumpModel | None = None
    for _ in range(restarts):
        centroids = _kmeans_plus_plus(x, n_states, rng)
        path = np.full(len(x), -1, dtype=np.int64)
        objective = np.inf
        for _ in range(max_iter):
            new_path, objective = _decode(_loss(x, centroids), jump_penalty)
            if np.array_equal(new_path, path):
                break
            path = new_path
            for k in range(n_states):
                if (path == k).any():  # an empty state keeps its centroid
                    centroids[k] = x[path == k].mean(axis=0)
        if best is None or objective < best.objective:
            best = JumpModel(centroids.copy(), jump_penalty, objective)
    if best is None:
        raise ValueError("fit_jump needs at least one restart")
    return best


def _kmeans_plus_plus(x: FloatArray, n_states: int, rng: np.random.Generator) -> FloatArray:
    centroids = [x[rng.integers(len(x))]]
    for _ in range(1, n_states):
        distance = _loss(x, np.array(centroids)).min(axis=1)
        centroids.append(x[rng.choice(len(x), p=distance / distance.sum())])
    return np.array(centroids, dtype=np.float64)


def risk_order(states: IntArray, returns: FloatArray, n_states: int) -> IntArray:
    """Rank of each state by the volatility of its rows' returns: 0 is the
    calmest. Ranking by risk, not by a noisy mean return, keeps labels
    meaningful and stable across refits without any matching."""
    vol = np.array(
        [returns[states == k].std() if (states == k).sum() > 1 else np.inf for k in range(n_states)]
    )
    rank: IntArray = np.argsort(np.argsort(vol)).astype(np.int64)
    return rank
