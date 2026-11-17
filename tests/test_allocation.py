"""Checks for the z/zX allocation layer used by the operator interface."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cvxpy")

from gdt_market import allocation as al  # noqa: E402

RETURNS = np.random.default_rng(398).normal(0.002, 0.03, (52, 8))


@pytest.mark.parametrize(("z", "z_x"), [(-1.0, 0.0), (-0.5, 0.5), (0.0, 1.0)])
@pytest.mark.parametrize("target", [None, 0.002])
def test_allocation_is_feasible_and_beats_equal_weight(z, z_x, target) -> None:
    w = al.solve_mixed(RETURNS, z, z_x, cap=0.3, target=target)
    assert w.sum() == pytest.approx(1.0)
    assert w.min() >= 0 and w.max() <= 0.3 + 1e-9
    if target is not None:
        assert RETURNS.mean(axis=0) @ w == pytest.approx(target, abs=1e-7)
    else:
        eq = np.full(RETURNS.shape[1], 1 / RETURNS.shape[1])
        assert (al.portfolio_state(RETURNS, w, z, z_x).utility
                >= al.portfolio_state(RETURNS, eq, z, z_x).utility - 1e-9)


def test_reruns_are_identical() -> None:
    a = al.solve_mixed(RETURNS, -0.5, 0.5, cap=0.3)
    b = al.solve_mixed(RETURNS, -0.5, 0.5, cap=0.3)
    assert np.array_equal(a, b)
