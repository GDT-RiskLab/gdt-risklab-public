"""Long-only minimum-CVaR portfolios and explicit empirical tail-risk measures.

The primary optimizer translates ``mean_cvar`` in the supplied util_Based.m:
there is no expected-return constraint or reward in that MATLAB function.
Returns are decimal simple returns; losses are their negative, not absolute values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CVaRSolution:
    weights: NDArray[np.float64]
    threshold_loss: float
    objective_loss: float
    empirical_cvar_loss: float
    max_constraint_violation: float
    solver: str


def _confidence(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    return value


def validate_returns(returns: ArrayLike) -> NDArray[np.float64]:
    """Validate a non-empty weeks-by-assets matrix of simple decimal returns."""
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError("returns must be a non-empty weeks-by-assets matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("returns contain non-finite values; do not silently fill them")
    if np.any(matrix < -1):
        raise ValueError("unlevered asset simple returns cannot be below -100%")
    return matrix


def empirical_cvar(losses: ArrayLike, confidence: float = 0.95) -> float:
    """Average the worst (1-confidence) probability mass of equal-weight scenarios.

    Fractional boundary observations are included. This equals the optimum over
    eta of eta + mean(max(loss - eta, 0)) / (1-confidence), including ties.
    Negative answers are valid when even the worst scenarios are gains.
    """
    confidence = _confidence(confidence)
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("losses must be a non-empty finite one-dimensional sequence")
    ordered = np.sort(values)[::-1]
    mass = (1 - confidence) * values.size
    if abs(mass - round(mass)) < 1e-12 and round(mass) > 0:
        mass = float(round(mass))
    whole = int(np.floor(mass))
    fraction = mass - whole
    total = float(ordered[:whole].sum())
    if fraction > 0:
        total += fraction * float(ordered[whole])
    return total / mass


def empirical_var(losses: ArrayLike, confidence: float = 0.95) -> float:
    """Left empirical quantile of loss, without interpolating between scenarios."""
    confidence = _confidence(confidence)
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("losses must be a non-empty finite one-dimensional sequence")
    return float(np.sort(values)[int(np.ceil(confidence * values.size)) - 1])


def matlab_tail_returns(
    portfolio_returns: ArrayLike, confidence: float = 0.95
) -> tuple[float, float]:
    """Legacy return-sign VaR and conditional mean below MATLAB's sample quantile.

    MATLAB's midpoint-rank quantile is represented by NumPy's Hazen convention.
    This conditional mean is retained for comparison, but differs from the exact
    fractional empirical CVaR when the tail mass is not an integer or has ties.
    """
    confidence = _confidence(confidence)
    values = np.asarray(portfolio_returns, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("portfolio_returns must be a non-empty finite sequence")
    quantile = float(np.quantile(values, 1 - confidence, method="hazen"))
    return quantile, float(values[values <= quantile].mean())


def _weight_cap(value: float | None, assets: int) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError("max_weight must be finite and in (0, 1]")
    if value * assets < 1 - 1e-12:
        raise ValueError("max_weight cannot accommodate a fully invested portfolio")
    return value


def solve_min_cvar(
    returns: ArrayLike,
    confidence: float = 0.95,
    *,
    max_weight: float | None = None,
    target_return: float | None = None,
    target_relation: str = "eq",
) -> CVaRSolution:
    """Minimize loss CVaR with w>=0, sum(w)=1 and an unrestricted loss threshold.

    Variables: [N weights, eta, T nonnegative excess-loss slacks].
    Constraints: -R[t] @ w - eta - u[t] <= 0. By default no target is added,
    preserving the supplied MATLAB objective. An optional equality mean target
    is a separate comparison variant for the paper's equality-target P1-P6;
    ``target_relation="ge"`` makes it the floor ``mean @ w >= target`` used by
    the Komaki out-of-sample protocol.
    """
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, eye, hstack, vstack

    matrix = validate_returns(returns)
    confidence = _confidence(confidence)
    weeks, assets = matrix.shape
    max_weight = _weight_cap(max_weight, assets)
    objective = np.r_[np.zeros(assets), 1.0, np.full(weeks, 1 / ((1 - confidence) * weeks))]
    inequalities = hstack(
        [csr_matrix(-matrix), csr_matrix(-np.ones((weeks, 1))), -eye(weeks)], format="csr"
    )
    equality_rows = [np.r_[np.ones(assets), np.zeros(weeks + 1)]]
    equality_rhs = [1.0]
    upper_rhs = np.zeros(weeks)
    if target_relation not in ("eq", "ge"):
        raise ValueError("target_relation must be 'eq' or 'ge'")
    if target_return is not None:
        target_return = float(target_return)
        means = matrix.mean(axis=0)
        if not np.isfinite(target_return):
            raise ValueError("target_return must be finite")
        below = target_relation == "eq" and target_return < means.min() - 1e-10
        if below or target_return > means.max() + 1e-10:
            raise ValueError("target_return is outside the long-only training mean range")
        if target_relation == "eq":
            equality_rows.append(np.r_[means, np.zeros(weeks + 1)])
            equality_rhs.append(target_return)
        else:
            inequalities = vstack(
                [inequalities, csr_matrix(np.r_[-means, np.zeros(weeks + 1)][None, :])],
                format="csr",
            )
            upper_rhs = np.r_[upper_rhs, -target_return]
    equality = csr_matrix(np.asarray(equality_rows))
    result = linprog(
        objective,
        A_ub=inequalities,
        b_ub=upper_rhs,
        A_eq=equality,
        b_eq=equality_rhs,
        bounds=[(0, max_weight)] * assets + [(None, None)] + [(0, None)] * weeks,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"CVaR optimization failed: {result.message}")
    weights = result.x[:assets].copy()
    eta = float(result.x[assets])
    slack = result.x[assets + 1 :]
    violation = max(
        abs(float(weights.sum()) - 1),
        max(0.0, -float(weights.min())),
        max(0.0, float(weights.max()) - max_weight) if max_weight is not None else 0.0,
        max(0.0, -float(slack.min())),
        max(0.0, float((-matrix @ weights - eta - slack).max())),
        abs(float(matrix.mean(axis=0) @ weights) - target_return)
        if target_return is not None and target_relation == "eq"
        else max(0.0, target_return - float(matrix.mean(axis=0) @ weights))
        if target_return is not None
        else 0.0,
    )
    evaluated = empirical_cvar(-matrix @ weights, confidence)
    if violation > 1e-7 or abs(evaluated - result.fun) > 1e-7:
        raise RuntimeError("CVaR solution failed independent feasibility/objective checks")
    return CVaRSolution(weights, eta, float(result.fun), evaluated, violation, "scipy-highs")


def solve_min_variance(
    returns: ArrayLike, *, max_weight: float | None = None
) -> NDArray[np.float64]:
    """Global long-only minimum sample variance, with no target-return constraint.

    Centered observations avoid inverting an underdetermined covariance matrix.
    This is a common-constraint comparator, not the original target-grid P1 table.
    """
    import cvxpy as cp

    matrix = validate_returns(returns)
    if matrix.shape[0] < 2:
        raise ValueError("sample variance requires at least two weeks")
    max_weight = _weight_cap(max_weight, matrix.shape[1])
    centered = matrix - matrix.mean(axis=0)
    weights = cp.Variable(matrix.shape[1])
    constraints = [weights >= 0, cp.sum(weights) == 1]
    if max_weight is not None:
        constraints.append(weights <= max_weight)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(centered @ weights) / (matrix.shape[0] - 1)),
        constraints,
    )
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-8, tol_feas=1e-9)
    if problem.status != "optimal" or weights.value is None:
        raise RuntimeError(f"minimum-variance optimization failed: {problem.status}")
    raw = np.asarray(weights.value, dtype=float)
    if float(raw.min()) < -1e-7 or abs(float(raw.sum()) - 1) > 1e-7:
        raise RuntimeError("minimum-variance weights violate portfolio constraints")
    cleaned = np.maximum(raw, 0)
    cleaned /= cleaned.sum()
    if max_weight is not None and float(cleaned.max()) > max_weight + 1e-7:
        raise RuntimeError("minimum-variance weights violate the holding cap")
    return cleaned
