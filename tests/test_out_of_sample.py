"""Checks for the out-of-sample protocol and the ``mu'x >= Rr`` solvers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from gdt_market import out_of_sample as oos  # noqa: E402
from gdt_market import replication as rp  # noqa: E402

RETURNS = np.random.default_rng(398).normal(0.002, 0.03, (52, 7))
MEANS = RETURNS.mean(axis=0)


def test_windows_start_at_week_53_and_advance_by_12() -> None:
    starts = oos.window_starts(1363)
    assert starts[0] == 52
    assert np.all(np.diff(starts) == 12)
    assert starts[-1] + 52 + 12 <= 1363 < starts[-1] + 12 + 52 + 12
    assert len(starts) == 104


def test_window_metrics_follow_the_paper_definitions() -> None:
    held = np.array([0.01, -0.02, 0.03, 0.0])
    index = np.array([0.0, -0.01, 0.01, 0.01])
    m = oos.window_metrics(held, 0.002, index)
    assert m["e"] == pytest.approx(held.mean())
    assert m["sharpe"] == pytest.approx((held.mean() - 0.002) / held.std(ddof=1))
    assert m["te"] == pytest.approx((held - index).std(ddof=1))
    assert m["info"] == pytest.approx((held - index).mean() / m["te"])
    assert np.isnan(oos.window_metrics(held, 0.002)["te"])
    assert m["cum"] == pytest.approx(1.01 * 0.98 * 1.03 * 1.0 - 1)


def test_summary_chains_cumulative_return_over_windows() -> None:
    frame = pd.DataFrame({"model": ["P1", "P1", "P2"], "e": [0.0, 0.0, 0.0],
                          "cum": [0.10, -0.05, 0.02]})
    out = oos.summarize(frame, ("e", "cum"))
    assert out.loc["P1", "cum"] == pytest.approx(1.10 * 0.95 - 1)
    assert out.loc["P2", "cum"] == pytest.approx(0.02)


@pytest.mark.parametrize("model", rp.MODELS)
def test_floor_solvers_return_long_only_fully_invested_weights(model: str) -> None:
    """Like fmincon, the run can stop at its evaluation budget before the floor is met,
    so only the bounds and the budget equality are guaranteed."""
    target = float(np.quantile(MEANS, 0.6))
    weights = oos.ge_solvers()[model](RETURNS, target)
    assert weights.min() >= 0
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)


def test_a_floor_keeps_the_mean_at_or_above_the_target() -> None:
    target = float(np.quantile(MEANS, 0.3))
    floor = oos.ge_solvers()["P1"](RETURNS, target)
    assert MEANS @ floor >= target - 1e-7


def test_a_target_above_every_asset_mean_is_infeasible() -> None:
    with pytest.raises(rp.InfeasibleTarget):
        oos.ge_solvers()["P4"](RETURNS, MEANS.max() + 1e-3)
