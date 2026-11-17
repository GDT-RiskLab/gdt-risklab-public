"""Checks for the CPT port of util_Based.m and the CVaR/CPT target wrappers."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from gdt_market import cpt  # noqa: E402
from gdt_market import replication as rp  # noqa: E402

RNG = np.random.default_rng(398)
RETURNS = RNG.normal(0.002, 0.03, (80, 6))


def matlab_cpt_objective2(x: np.ndarray) -> float:
    """Line-by-line transcription of cpt_objective2 in util_Based.m (sign flipped back)."""
    t = len(x)
    p = np.ones(t) / t
    gains, losses = np.sort(x[x >= 0]), np.sort(-x[x < 0])
    v_gain, v_loss = gains**0.88, -2.25 * losses**0.88
    pg, pl = np.cumsum(p[: len(gains)]), np.cumsum(p[: len(losses)])

    def w(q, g):
        return q**g / (q**g + (1 - q) ** g) ** (1 / g)

    pos = np.sum(np.diff(np.r_[0, w(pg, 0.61)]) * v_gain) if len(gains) else 0.0
    neg = np.sum(np.diff(np.r_[0, w(pl, 0.69)]) * v_loss) if len(losses) else 0.0
    return float(pos + neg)


def test_value_matches_the_matlab_objective() -> None:
    for k in range(RETURNS.shape[1]):
        assert cpt.cpt_value(RETURNS[:, k]) == pytest.approx(matlab_cpt_objective2(RETURNS[:, k]))
    assert np.allclose(cpt.cpt_value(RETURNS), [matlab_cpt_objective2(c) for c in RETURNS.T])


def test_textbook_ordering_puts_the_tail_weight_on_extremes() -> None:
    x = np.array([-0.10, -0.01, 0.01, 0.10])
    pi_matlab, _ = cpt._decision_weights(x, "matlab")
    pi_tk, _ = cpt._decision_weights(x, "tk")
    assert pi_matlab[2] > pi_matlab[3]  # MATLAB: the small gain gets w(1/T)
    assert pi_tk[3] > pi_tk[2]  # textbook: the large gain does


def test_gradient_matches_finite_differences() -> None:
    fun = cpt._objective(RETURNS, 0.0, "matlab")
    w = RNG.dirichlet(np.ones(RETURNS.shape[1]))
    eps = 1e-7
    numeric = [
        (fun(w + eps * e)[0] - fun(w - eps * e)[0]) / (2 * eps) for e in np.eye(len(w))
    ]
    assert np.allclose(fun(w)[1], numeric, atol=1e-6)


@pytest.mark.parametrize("model", rp.EXTRA_MODELS)
@pytest.mark.parametrize("relation", ["eq", "ge"])
def test_extra_models_meet_the_target(model: str, relation: str) -> None:
    target = float(rp.target_grid(RETURNS)[20])
    weights = rp.SOLVERS[model](RETURNS, target, relation=relation)
    assert weights.min() >= 0
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)
    gap = RETURNS.mean(axis=0) @ weights - target
    assert (abs(gap) < 1e-7) if relation == "eq" else (gap > -1e-7)


def test_cpt_stops_at_fmincons_budget_from_equal_weights() -> None:
    target = float(rp.target_grid(RETURNS)[25])
    weights = cpt.solve_cpt_fmincon(RETURNS, target)
    assert weights.min() >= 0
    assert RETURNS.mean(axis=0) @ weights == pytest.approx(target, abs=1e-7)
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)
