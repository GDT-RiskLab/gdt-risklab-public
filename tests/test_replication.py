"""Checks for the in-sample replication helpers (no confidential data needed)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from gdt_market import replication as rp  # noqa: E402

RETURNS = np.random.default_rng(398).normal(0.002, 0.03, (150, 7))
TARGET = float(rp.target_grid(RETURNS)[20])


def test_matlab_loop_covariance_zeroes_the_first_asset_only() -> None:
    """MV.m never assigns a(:,1), so row and column 1 vanish; the rest is exact."""
    buggy = rp.matlab_loop_covariance(RETURNS)
    true = np.cov(RETURNS.T)
    assert np.allclose(buggy[0], 0.0) and np.allclose(buggy[:, 0], 0.0)
    assert np.allclose(buggy[1:, 1:], true[1:, 1:])


@pytest.mark.parametrize("model", rp.MODELS)
def test_every_solver_meets_the_equality_target(model: str) -> None:
    weights = rp.SOLVERS[model](RETURNS, TARGET)
    assert weights.min() >= 0
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)
    assert RETURNS.mean(axis=0) @ weights == pytest.approx(TARGET, abs=1e-7)


@pytest.mark.parametrize("model", rp.MODELS)
def test_p1_to_p6_are_the_fmincon_path_solver(model: str) -> None:
    from gdt_market import fmincon_ip

    assert np.allclose(rp.SOLVERS[model](RETURNS, TARGET),
                       fmincon_ip.solve(model, RETURNS, TARGET))
