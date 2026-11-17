"""Checks for the rolling out-of-sample comparison on our own data."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("cvxpy")

from gdt_market import rolling_oos as ro  # noqa: E402

RETURNS = np.random.default_rng(398).normal(0.003, 0.03, (90, 25))


def test_ledoit_wolf_matches_scikit_learn() -> None:
    sklearn = pytest.importorskip("sklearn.covariance")
    cov, shrink = ro.ledoit_wolf(RETURNS)
    reference = sklearn.LedoitWolf().fit(RETURNS)
    assert shrink == pytest.approx(reference.shrinkage_)
    assert cov == pytest.approx(reference.covariance_, abs=1e-12)


@pytest.mark.parametrize("cap", [1.0, 0.05])
@pytest.mark.parametrize("model", ro.MODELS)
def test_every_model_is_long_only_fully_invested_and_under_the_cap(model: str, cap: float) -> None:
    w = ro.solve(model, RETURNS[:60], cap)
    assert w.min() >= 0
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert w.max() <= cap + 1e-7


def test_cara_and_mv_weights_are_optimal_against_random_portfolios() -> None:
    fit = RETURNS[:60]
    mu, cov = fit.mean(axis=0), np.cov(fit.T)
    trials = np.random.default_rng(1).dirichlet(np.ones(fit.shape[1]), 2000)
    w = ro.solve("CARA", fit)
    assert ro.ce_cara(fit @ w) >= max(ro.ce_cara(fit @ x) for x in trials)
    w = ro.solve("MV", fit)
    value = lambda x: mu @ x - ro.GAMMA / 2 * x @ cov @ x  # noqa: E731
    assert value(w) >= max(value(x) for x in trials)


def test_a_cap_too_small_to_invest_fully_is_rejected() -> None:
    with pytest.raises(ValueError):
        ro.solve("MV", RETURNS[:60], cap=0.03)


def test_backtest_uses_only_past_weeks_and_covers_every_later_week() -> None:
    seen = []

    def solver(model, fit, cap):
        seen.append(fit.copy())
        return np.full(fit.shape[1], 1 / fit.shape[1])

    out = ro.backtest(RETURNS, 60, 12, models=("EW",), solver=solver)
    assert ro.rebalance_dates(90, 60, 12) == [60, 72, 84]
    assert [len(f) for f in seen] == [60, 60, 60]
    assert np.array_equal(seen[1], RETURNS[12:72])
    assert out["weekly"]["week"].tolist() == list(range(60, 90))  # last period cut at 6 weeks


def test_turnover_cost_and_buy_and_hold_returns() -> None:
    returns = np.array([[0.0, 0.0], [0.10, 0.0], [0.0, 0.10], [0.05, -0.05], [0.0, 0.0]])
    out = ro.backtest(returns, 1, 2, models=("EW",), cost=0.01,
                      solver=lambda m, fit, cap: np.array([0.5, 0.5]))
    weekly, reb = out["weekly"], out["rebalances"]
    # weeks 1-2 are held without re-setting: wealth 1 -> 1.05 -> 1.10
    assert weekly["gross"].to_numpy()[:2] == pytest.approx([0.05, 0.10 / 2 / 1.05])
    # both assets grew by 10 %, so the weights drift back to 50/50: nothing to trade
    assert reb["turnover"].tolist() == pytest.approx([0.0, 0.0])
    drift = ro.backtest(returns[1:], 1, 1, models=("EW",), cost=0.01,
                        solver=lambda m, fit, cap: np.array([0.5, 0.5]))
    # after week (0, +10 %) the weights are 0.5/1.05 and 0.55/1.05
    turnover = 2 * (0.5 - 0.5 / 1.05)
    assert drift["rebalances"]["turnover"].iloc[1] == pytest.approx(turnover)
    row = drift["weekly"].iloc[1]
    assert row["gross"] == pytest.approx(0.0)
    assert row["net"] == pytest.approx(-0.01 * turnover)
    assert ro.metrics(drift).loc["EW", "cost_total"] == pytest.approx(
        drift["rebalances"]["cost"].iloc[1:].sum())


def test_series_metrics_definitions() -> None:
    r = np.array([0.02, -0.01, 0.03, -0.04, 0.01] * 4)
    m = ro.series_metrics(r)
    assert m["cum"] == pytest.approx(np.prod(1 + r) - 1)
    assert m["ann_sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(52))
    assert m["cvar95"] == pytest.approx(0.04)  # worst 5 % of 20 weeks is one week of -4 %
    assert m["ce_cara"] < r.mean()
    assert ro.ce_cara(np.full(10, 0.01)) == pytest.approx(0.01)
    assert m["ce_mv"] == pytest.approx(r.mean() - ro.GAMMA / 2 * r.var(ddof=1))
