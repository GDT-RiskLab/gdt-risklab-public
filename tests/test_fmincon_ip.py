"""Checks for the fmincon interior-point stand-in."""

from __future__ import annotations

import numpy as np
import pytest

from gdt_market import fmincon_ip as fi
from gdt_market import replication as rp

RETURNS = np.random.default_rng(398).normal(0.002, 0.03, (80, 6))
TARGET = float(rp.target_grid(RETURNS)[20])


def test_start_on_a_bound_moves_inside_by_45_percent_of_the_width() -> None:
    shifted = fi.shift_inside(np.array([0.2, -0.5, 0.5]), np.array([0.0, -1.0, 0.0]),
                              np.array([1.0, -0.5, 0.5]))
    assert shifted == pytest.approx([0.2, -0.725, 0.275])


@pytest.mark.parametrize("model", rp.MODELS)
def test_weights_are_long_only_fully_invested_and_on_target(model: str) -> None:
    w = fi.solve(model, RETURNS, TARGET)
    assert w.min() > 0
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert RETURNS.mean(axis=0) @ w == pytest.approx(TARGET, abs=1e-8)


def test_run_stops_at_the_function_evaluation_limit() -> None:
    result = fi.minimize(fi.set_b_problem("P4", RETURNS, TARGET))
    assert result.exitflag == 0
    assert 3000 <= result.func_count < 3000 + 2 * (RETURNS.shape[1] + 2)


def test_a_small_budget_stays_nearer_equal_weights_than_the_default_one() -> None:
    problem = fi.set_b_problem("P4", RETURNS, TARGET)
    early = fi.minimize(problem, max_function_evaluations=60).x[:6]
    late = fi.minimize(problem).x[:6]
    assert problem.fun(np.r_[late, -0.75]) < problem.fun(np.r_[early, -0.75])
    assert 1 / (early @ early) > 1 / (late @ late)


def test_floor_relation_keeps_the_mean_at_or_above_the_target() -> None:
    w = fi.solve("P4", RETURNS, TARGET, relation="ge")
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert RETURNS.mean(axis=0) @ w >= TARGET - 1e-9


def test_sample_covariance_changes_only_p1() -> None:
    assert not np.allclose(fi.solve("P1", RETURNS, TARGET, covariance="sample"),
                           fi.solve("P1", RETURNS, TARGET))
    assert np.allclose(fi.solve("P4", RETURNS, TARGET, covariance="sample"),
                       fi.solve("P4", RETURNS, TARGET))


def test_unreachable_target_is_reported_like_the_exact_solvers() -> None:
    with pytest.raises(rp.InfeasibleTarget):
        fi.solvers()["P2"](RETURNS, float(RETURNS.mean(axis=0).max()) + 0.01, relation="ge")
