"""Tests for tail boundary mass, the MATLAB LP objective and temporal isolation."""

import numpy as np
import pytest

pytest.importorskip("scipy")
cp = pytest.importorskip("cvxpy")

from gdt_market.cvar import (  # noqa: E402
    empirical_cvar,
    empirical_var,
    matlab_tail_returns,
    solve_min_cvar,
    solve_min_variance,
)


def test_fractional_tail_matches_rockafellar_uryasev_objective():
    losses = np.arange(52, dtype=float) / 100
    expected = (0.51 + 0.50 + 0.6 * 0.49) / 2.6
    assert empirical_cvar(losses, 0.95) == pytest.approx(expected)
    assert empirical_cvar(losses[:12], 0.95) == pytest.approx(0.11)
    eta = empirical_var(losses)
    assert eta + np.maximum(losses - eta, 0).mean() / 0.05 == pytest.approx(expected)


def test_ties_do_not_overcount_the_tail():
    losses = np.array([0.10, 0.05, 0.05, 0, 0])
    assert empirical_cvar(losses, 0.7) == pytest.approx((0.10 + 0.5 * 0.05) / 1.5)
    assert empirical_cvar(np.full(5, -0.02)) == pytest.approx(-0.02)


def test_unrestricted_threshold_allows_negative_cvar_for_gains():
    returns = np.tile([0.02, 0.01], (52, 1))
    fit = solve_min_cvar(returns)
    assert fit.weights == pytest.approx([1, 0], abs=1e-8)
    assert fit.threshold_loss == pytest.approx(-0.02)
    assert fit.objective_loss == pytest.approx(-0.02)


def test_highs_agrees_with_independent_cvxpy_formulation_and_grid():
    rng = np.random.default_rng(31)
    returns = rng.normal(0.003, 0.04, (40, 2))
    fit = solve_min_cvar(returns, 0.9)
    weights, eta, slack = cp.Variable(2), cp.Variable(), cp.Variable(40, nonneg=True)
    problem = cp.Problem(
        cp.Minimize(eta + cp.sum(slack) / 4),
        [weights >= 0, cp.sum(weights) == 1, slack >= -returns @ weights - eta],
    )
    problem.solve(solver="CLARABEL")
    grid = [empirical_cvar(-returns @ np.array([x, 1 - x]), 0.9) for x in np.linspace(0, 1, 1001)]
    assert fit.objective_loss == pytest.approx(problem.value, abs=1e-7)
    assert fit.objective_loss <= min(grid) + 1e-9
    assert min(grid) - fit.objective_loss < 1e-4
    assert fit.max_constraint_violation < 1e-7


def test_scaling_returns_preserves_cvar_allocation():
    returns = np.random.default_rng(44).normal(0.002, 0.015, (52, 6))
    original = solve_min_cvar(returns)
    scaled = solve_min_cvar(returns * 5)
    assert scaled.weights == pytest.approx(original.weights, abs=1e-6)
    assert scaled.objective_loss == pytest.approx(original.objective_loss * 5, abs=1e-8)


def test_minimum_variance_simple_known_optimum():
    returns = np.array([[0.02, 0], [-0.02, 0], [0, 0.04], [0, -0.04]])
    assert solve_min_variance(returns) == pytest.approx([0.8, 0.2], abs=1e-4)


def test_legacy_quantile_mean_is_labeled_separately():
    returns = -np.arange(52, dtype=float) / 100
    _, legacy = matlab_tail_returns(returns)
    assert legacy == pytest.approx(-0.50)
    assert empirical_cvar(-returns) != pytest.approx(-legacy)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, np.nan])
def test_bad_confidence_rejected(confidence):
    with pytest.raises(ValueError, match="confidence"):
        solve_min_cvar(np.zeros((52, 3)), confidence)


@pytest.mark.parametrize("matrix", [np.zeros(3), np.zeros((0, 3)), [[np.nan]], [[-1.01]]])
def test_bad_input_rejected(matrix):
    with pytest.raises(ValueError):
        solve_min_cvar(matrix)
