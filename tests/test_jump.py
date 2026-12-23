"""Statistical jump model (regime v2 Phase 2)."""

from __future__ import annotations

import itertools

import numpy as np

from regime_trader.jump import JumpModel, _decode, _loss, fit_jump, online_states, risk_order


def _planted(n: int = 1500, seed: int = 0, noise: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Two persistent states (switch probability 2% a row) with means 2 apart."""
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=np.int64)
    for t in range(1, n):
        states[t] = states[t - 1] if rng.uniform() > 0.02 else 1 - states[t - 1]
    means = np.array([[-1.0, -1.0], [1.0, 1.0]])
    return means[states] + noise * rng.standard_normal((n, 2)), states


def test_decode_matches_brute_force_path_enumeration() -> None:
    rng = np.random.default_rng(1)
    loss = rng.uniform(0, 3, size=(6, 3))
    penalty = 1.3

    def cost(path: tuple[int, ...]) -> float:
        jumps = sum(a != b for a, b in itertools.pairwise(path))
        return float(sum(loss[t, k] for t, k in enumerate(path)) + penalty * jumps)

    best = min(itertools.product(range(3), repeat=6), key=cost)
    path, objective = _decode(loss, penalty)
    assert tuple(path) == best
    assert np.isclose(objective, cost(best))


def test_fit_recovers_planted_persistent_states() -> None:
    x, states = _planted()
    model = fit_jump(x, 2, jump_penalty=10.0, restarts=3, seed=0)
    online = online_states(model, x)
    agreement = max(np.mean(online == states), np.mean(online != states))  # labels are arbitrary
    assert agreement > 0.95


def test_the_penalty_buys_persistence() -> None:
    x, states = _planted(noise=1.5)
    true_switches = int((np.diff(states) != 0).sum())
    switches = {
        penalty: int((np.diff(online_states(fit_jump(x, 2, penalty, restarts=3, seed=0), x)) != 0).sum())
        for penalty in (0.0, 20.0)
    }
    assert switches[0.0] > 5 * true_switches  # k-means flips on noise
    assert switches[20.0] < 2 * true_switches


def test_no_online_state_depends_on_a_later_row() -> None:
    x, _ = _planted(400)
    model = fit_jump(x, 2, jump_penalty=5.0, restarts=2, seed=0)
    rng = np.random.default_rng(2)
    for cut in rng.integers(10, 390, size=8):
        changed = x.copy()
        changed[cut + 1 :] = rng.normal(0, 5, size=changed[cut + 1 :].shape)
        np.testing.assert_array_equal(
            online_states(model, x)[: cut + 1], online_states(model, changed)[: cut + 1]
        )


def test_the_online_state_is_the_end_of_the_best_path_so_far() -> None:
    x, _ = _planted(200)
    model = JumpModel(np.array([[-1.0, -1.0], [1.0, 1.0]]), jump_penalty=4.0, objective=0.0)
    online = online_states(model, x)
    for t in (5, 50, 120, 199):
        path, _ = _decode(_loss(x[: t + 1], model.centroids), model.jump_penalty)
        assert online[t] == path[-1]


def test_risk_order_ranks_states_by_return_volatility() -> None:
    rng = np.random.default_rng(3)
    states = np.repeat([0, 1, 2], 100)
    returns = rng.standard_normal(300) * np.repeat([0.03, 0.01, 0.02], 100)
    np.testing.assert_array_equal(risk_order(states, returns, 3), [2, 0, 1])
