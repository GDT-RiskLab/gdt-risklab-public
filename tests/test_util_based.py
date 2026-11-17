"""Checks for the util_Based.m port."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from gdt_market import util_based as ub  # noqa: E402

RETURNS = np.random.default_rng(398).normal(0.002, 0.03, (64, 6))


def test_windows_start_at_week_one_and_drop_the_incomplete_block() -> None:
    assert ub.windows(64) == [(0, 52, 64)]
    assert ub.windows(87) == [(0, 52, 64), (12, 64, 76)]


def test_free_risk_parameters_run_to_the_bound_that_rewards_risk() -> None:
    assert ub.mean_variance(RETURNS)["lambda"] == pytest.approx(-3.0)
    assert ub.rdt(RETURNS)["z"] == pytest.approx(0.0, abs=1e-8)
    assert ub.rdx(RETURNS)["zx"] == pytest.approx(1.0)


@pytest.mark.parametrize("model", ub.MODELS + ub.EXTRA)
def test_every_model_returns_a_long_only_fully_invested_portfolio(model: str) -> None:
    w = np.asarray(ub.SOLVE[model](RETURNS)["w"])
    assert w.min() >= -1e-9
    assert w.sum() == pytest.approx(1.0, abs=1e-8)


def test_diversity_is_zero_for_equal_weights_and_one_for_a_single_asset() -> None:
    n = RETURNS.shape[1]
    assert ub.compute_metrics(RETURNS, np.full(n, 1 / n))["Diversity"] == pytest.approx(0.0)
    assert ub.compute_metrics(RETURNS, np.eye(n)[0])["Diversity"] == pytest.approx(1.0)
