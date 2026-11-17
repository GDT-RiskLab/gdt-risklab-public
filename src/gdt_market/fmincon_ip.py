"""Python stand-in for the MATLAB ``fmincon`` run of Komaki's set-B solvers.

``references/komaki_matlab/setB_equality/*.m`` call ``fmincon`` (default algorithm:
interior-point) from equal weights with step/optimality tolerances as small as 1e-60.
Those tolerances are never met, so on most targets MATLAB stops for a different reason:
the default ``MaxFunctionEvaluations = 3000``. Gradients are forward differences, one
iteration costs about ``n + 1`` evaluations, so a run gets roughly ``3000 / (n + 1)``
iterations (about 100 for DowJones, about 6 for SP500) and returns a point that is still
on its way to the optimum. The MATLAB numbers are therefore a property of the solver
path, not only of the model.

This module walks the same kind of path in NumPy:

* log-barrier primal-dual Newton steps, bounds and ``A x <= b`` carried by slacks,
  fraction-to-the-boundary 0.995;
* dense BFGS Hessian started from the identity (no rescaling -- that slowness is what
  keeps MATLAB short of the optimum);
* multipliers start at ``0.1 / slack`` and the first barrier parameter is 1e-3; when a
  barrier problem is solved to within its own parameter, the parameter is divided by 100
  if that took at most two iterations, otherwise by 5;
* a start on a bound is moved inside by 45% of the bound's width (what ``fmincon``
  reports as "shifted X0 to strictly satisfy the bounds");
* the run stops after 3000 function evaluations, counting ``n`` per gradient.

The update rules were identified from MATLAB R2026b iteration logs on DowJones
(``Display='iter'`` plus an ``OutputFcn``), where this code reproduces the P4 iterates
to four decimals for all 99 iterations. It is not ``fmincon``: MathWorks' implementation
is closed, and small differences change the iteration at which the barrier parameter
drops, which moves the final point. See ``experiments/run_fmincon_emulation.py`` for the
measured agreement.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import replication as rp

Array = NDArray[np.float64]

MAX_FUNCTION_EVALUATIONS = 3000  # fmincon's interior-point default
INITIAL_MULTIPLIER = 0.1
INITIAL_BARRIER = 1e-3
BOUNDARY_FRACTION = 0.995
SHIFT = 0.45
# ARDT.m's inequality x(n+2) - x(n+1) <= 1 is exactly active at the shifted start, so its
# slack has to be opened by hand; 0.5 fits the MATLAB weights best on DowJones.
INITIAL_SLACK = 0.5
SLACK_TOLERANCE = 1e-8


@dataclass
class Problem:
    """``min f(x)`` with ``Aeq x = beq``, ``A x <= b`` and ``lb <= x <= ub``."""

    fun: Callable[[Array], float]
    grad: Callable[[Array], Array]
    x0: Array
    aeq: Array
    beq: Array
    lb: Array
    ub: Array
    a: Array | None = None
    b: Array | None = None
    optimality_tolerance: float = 0.0
    step_tolerance: float = 0.0


@dataclass
class Result:
    x: Array
    exitflag: int  # 0 evaluation limit, 1 optimality tolerance, 2 step tolerance
    iterations: int
    func_count: int
    barrier: float
    path: list[tuple[int, int, float, float, Array]] = field(default_factory=list)


def shift_inside(x0: Array, lb: Array, ub: Array) -> Array:
    """Move components sitting on (or outside) a bound strictly inside, as fmincon does."""
    x = np.asarray(x0, dtype=float).copy()
    width = ub - lb
    high, low = x >= ub, x <= lb
    x[high] = ub[high] - SHIFT * width[high]
    x[low] = lb[low] + SHIFT * width[low]
    return x


def initial_slack(room: Array) -> Array:
    """Starting slack of ``A x <= b`` given ``room = b - A x`` at the start."""
    return np.where(room > SLACK_TOLERANCE, room, INITIAL_SLACK)


def _max_step(values: Array, steps: Array) -> float:
    shrinking = steps < 0
    if not shrinking.any():
        return 1.0
    return min(1.0, float((BOUNDARY_FRACTION * values[shrinking] / -steps[shrinking]).min()))


def minimize(
    problem: Problem,
    max_function_evaluations: int = MAX_FUNCTION_EVALUATIONS,
    keep_path: bool = False,
) -> Result:
    """Interior-point iterations until a tolerance or the evaluation budget is hit."""
    p = problem
    nv = p.x0.size
    x = shift_inside(p.x0, p.lb, p.ub)
    n_eq = p.aeq.shape[0]
    a = np.zeros((0, nv)) if p.a is None else p.a
    b = np.zeros(0) if p.b is None else p.b

    barrier = INITIAL_BARRIER
    s_low, s_up = x - p.lb, p.ub - x
    z_low, z_up = INITIAL_MULTIPLIER / s_low, INITIAL_MULTIPLIER / s_up
    slack = initial_slack(b - a @ x)
    z = INITIAL_MULTIPLIER / slack
    y = np.zeros(n_eq)
    hessian = np.eye(nv)

    f, g = p.fun(x), p.grad(x)
    func_count = nv + 1
    iteration = since_update = 0
    exitflag = 0
    path: list[tuple[int, int, float, float, Array]] = []

    while True:
        if keep_path:
            path.append((iteration, func_count, f, barrier, x.copy()))
        if func_count >= max_function_evaluations:
            break

        r_eq = p.aeq @ x - p.beq
        r_in = a @ x + slack - b
        dual = g + p.aeq.T @ y - z_low + z_up + a.T @ z
        feasibility = max(np.abs(r_eq).max(), np.abs(r_in).max(initial=0.0))
        while barrier > 1e-20:
            error = max(
                np.abs(dual).max(),
                np.abs(s_low * z_low - barrier).max(),
                np.abs(s_up * z_up - barrier).max(),
                np.abs(slack * z - barrier).max(initial=0.0),
                feasibility,
            )
            if error > barrier:
                break
            barrier /= 100.0 if since_update <= 2 else 5.0
            since_update = 0
        if p.optimality_tolerance:
            complementarity = max(
                (s_low * z_low).max(), (s_up * z_up).max(), (slack * z).max(initial=0.0)
            )
            if max(np.abs(dual).max(), complementarity) <= p.optimality_tolerance and (
                feasibility <= 1e-6
            ):
                exitflag = 1
                break

        sigma = z / slack
        kkt = np.block(
            [
                [hessian + np.diag(z_low / s_low + z_up / s_up) + a.T @ (sigma[:, None] * a),
                 p.aeq.T],
                [p.aeq, np.zeros((n_eq, n_eq))],
            ]
        )
        rhs = -np.r_[
            g - barrier / s_low + barrier / s_up + a.T @ (barrier / slack + sigma * r_in), r_eq
        ]
        try:
            solution = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        dx, y_new = solution[:nv], solution[nv:]
        d_slack = -r_in - a @ dx
        dz = barrier / slack - z - sigma * d_slack
        dz_low = barrier / s_low - z_low - z_low / s_low * dx
        dz_up = barrier / s_up - z_up + z_up / s_up * dx

        alpha = min(_max_step(s_low, dx), _max_step(s_up, -dx), _max_step(slack, d_slack))
        alpha_dual = min(_max_step(z_low, dz_low), _max_step(z_up, dz_up), _max_step(z, dz))
        penalty = np.abs(y_new).max() + 1.0

        def merit(point: Array, slacks: Array, value: float, *, _mu=barrier, _nu=penalty) -> float:
            logs = np.log(point - p.lb).sum() + np.log(p.ub - point).sum() + np.log(slacks).sum()
            infeasibility = np.abs(p.aeq @ point - p.beq).sum()
            infeasibility += np.abs(a @ point + slacks - b).sum()
            return value - _mu * logs + _nu * infeasibility

        start = merit(x, slack, f)
        for _ in range(60):
            x_new, slack_new = x + alpha * dx, slack + alpha * d_slack
            f_new = p.fun(x_new)
            func_count += 1
            if np.isfinite(f_new) and merit(x_new, slack_new, f_new) <= start + 1e-14:
                break
            alpha *= 0.5
        g_new = p.grad(x_new)
        func_count += nv  # what a forward-difference gradient costs fmincon

        # damped BFGS (Powell), no initial scaling
        d, change = x_new - x, g_new - g
        hd = hessian @ d
        dhd, dy = float(d @ hd), float(d @ change)
        if dhd > 0:
            theta = 1.0 if dy >= 0.2 * dhd else 0.8 * dhd / (dhd - dy)
            r = theta * change + (1 - theta) * hd
            if d @ r > 1e-300:
                hessian = hessian - np.outer(hd, hd) / dhd + np.outer(r, r) / (d @ r)

        x, f, g, slack, y = x_new, f_new, g_new, slack_new, y_new
        s_low, s_up = x - p.lb, p.ub - x
        z_low, z_up, z = z_low + alpha_dual * dz_low, z_up + alpha_dual * dz_up, z + alpha_dual * dz
        iteration += 1
        since_update += 1
        if p.step_tolerance and np.linalg.norm(d) < p.step_tolerance:
            exitflag = 2
            if keep_path:
                path.append((iteration, func_count, f, barrier, x.copy()))
            break

    return Result(x, exitflag, iteration, func_count, barrier, path)


# --------------------------------------------------------------------------
# the six set-B problems, objective for objective as the .m files write them
# --------------------------------------------------------------------------


def set_b_problem(
    model: str,
    returns: Array,
    b0: float,
    phi: float = rp.PHI,
    relation: str = "eq",
    covariance: str = "matlab",
) -> Problem:
    """``MV.m``, ``MAD.m``, ``TSided.m``, ``RDT.m``, ``RDTX.m`` or ``ARDT.m`` at target ``b0``.

    ``relation="eq"`` is ``mu'x = b0`` (in-sample); ``"ge"`` is the out-of-sample floor
    ``mu'x >= b0``, passed to the solver as the inequality ``-mu'x <= -b0``.
    ``covariance`` matters for P1 only: ``"matlab"`` is ``MV.m``'s loop, which zeroes every
    covariance of asset 1 (right for matching the MATLAB run of the paper's datasets);
    ``"sample"`` is the ordinary covariance (right for any other data).
    """
    problem = _equality_problem(model, returns, b0, phi, covariance)
    if relation == "eq":
        return problem
    if relation != "ge":
        raise ValueError(f"relation must be one of {rp.RELATIONS}")
    floor = -problem.aeq[1:2]
    rows = floor if problem.a is None else np.vstack([floor, problem.a])
    limits = np.r_[-b0, [] if problem.b is None else problem.b]
    return replace(problem, aeq=problem.aeq[:1], beq=problem.beq[:1], a=rows, b=limits)


def _equality_problem(
    model: str, returns: Array, b0: float, phi: float, covariance: str
) -> Problem:
    periods, n = returns.shape
    means = returns.mean(axis=0)
    lower, upper = rp.joint_reference_points(returns, phi)
    centred = returns - means

    def constraints(extra: int) -> tuple[Array, Array]:
        aeq = np.zeros((2, n + extra))
        aeq[0, :n], aeq[1, :n] = 1.0, means
        return aeq, np.array([1.0, b0])

    def padded(gradient: Array, extra: int) -> Array:
        return np.r_[gradient, np.zeros(extra)]

    def geo_low(w: Array) -> tuple[float, Array]:
        gap = returns @ w - lower
        if gap.min() <= 0:
            return np.nan, np.full(n, np.nan)
        value = float(np.exp(np.mean(np.log(gap))))
        return value, value * (returns.T @ (1.0 / gap)) / periods

    def geo_high(w: Array) -> tuple[float, Array]:
        gap = upper - returns @ w
        if gap.min() <= 0:
            return np.nan, np.full(n, np.nan)
        value = float(np.exp(np.mean(np.log(gap))))
        return value, -value * (returns.T @ (1.0 / gap)) / periods

    start, zeros, ones = np.full(n, 1.0 / n), np.zeros(n), np.ones(n)

    if model == "P1":  # MV.m; "matlab" keeps its covariance loop as written
        if covariance not in ("matlab", "sample"):
            raise ValueError("covariance must be 'matlab' or 'sample'")
        covar = rp.matlab_loop_covariance(returns) if covariance == "matlab" else np.cov(returns.T)
        return Problem(
            lambda x: float(np.sqrt(max(x @ covar @ x, 0.0))),
            lambda x: covar @ x / np.sqrt(x @ covar @ x),
            start, *constraints(0), zeros, ones,
            optimality_tolerance=1e-12, step_tolerance=1e-12,
        )
    if model == "P2":  # MAD.m; its (n+1)-long bounds are cut to n by fmincon
        return Problem(
            lambda x: float(np.abs(centred @ x).mean()),
            lambda x: centred.T @ np.sign(centred @ x) / periods,
            start, *constraints(0), zeros, ones,
        )
    if model == "P3":  # TSided.m

        def two_sided(x: Array) -> float:
            dev = centred @ x
            up = np.maximum(dev, 0.0).sum() / periods
            down = np.sqrt((np.minimum(dev, 0.0) ** 2).sum() / periods)
            return float(0.5 * up + 0.5 * down - means @ x)

        def two_sided_grad(x: Array) -> Array:
            dev = centred @ x
            below = np.minimum(dev, 0.0)
            down = np.sqrt((below**2).sum() / periods)
            gradient = 0.5 * centred.T @ (dev > 0) / periods - means
            if down > 0:
                gradient = gradient + 0.5 * (centred.T @ below) / (periods * down)
            return gradient

        return Problem(
            two_sided, two_sided_grad, start, *constraints(0), zeros, ones,
            optimality_tolerance=1e-6, step_tolerance=1e-6,
        )
    if model == "P4":  # RDT.m: one unused variable in [-1, -0.5], started on its bound
        return Problem(
            lambda x: float(means @ x[:n] - geo_low(x[:n])[0] - lower),
            lambda x: padded(means - geo_low(x[:n])[1], 1),
            np.r_[start, -0.5], *constraints(1), np.r_[zeros, -1.0], np.r_[ones, -0.5],
        )
    if model == "P5":  # RDTX.m: minimises the geometric mean of (upper - return)
        return Problem(
            lambda x: geo_high(x[:n])[0],
            lambda x: padded(geo_high(x[:n])[1], 1),
            np.r_[start, 0.5], *constraints(1), np.r_[zeros, 0.0], np.r_[ones, 0.5],
        )
    if model == "P6":  # ARDT.m: two unused variables and x(n+2) - x(n+1) <= 1
        tie = np.zeros((1, n + 2))
        tie[0, n], tie[0, n + 1] = -1.0, 1.0
        return Problem(
            lambda x: float((upper - geo_high(x[:n])[0]) - (geo_low(x[:n])[0] + lower)),
            lambda x: padded(-geo_high(x[:n])[1] - geo_low(x[:n])[1], 2),
            np.r_[start, -0.4, 0.4], *constraints(2),
            np.r_[zeros, -1.0, 0.0], np.r_[ones, -0.6, 0.4],
            a=tie, b=np.array([1.0]),
        )
    raise ValueError(f"unknown model {model!r}")


def solve(
    model: str, returns: Array, b0: float, relation: str = "eq", covariance: str = "matlab"
) -> Array:
    """Portfolio weights the emulated ``fmincon`` run returns for one model and target."""
    problem = set_b_problem(model, returns, b0, relation=relation, covariance=covariance)
    return minimize(problem).x[: returns.shape[1]]


def _solver(model: str, covariance: str) -> Callable[..., Array]:
    def run(returns: Array, b0: float, relation: str = "eq") -> Array:
        means = returns.mean(axis=0)
        slack = 1e-12 * max(1.0, means.max() - means.min())
        if b0 > means.max() + slack or (relation == "eq" and b0 < means.min() - slack):
            raise rp.InfeasibleTarget(f"target {b0:.6g} is outside the asset means")
        return solve(model, returns, b0, relation, covariance)

    return run


def solvers(covariance: str = "matlab") -> dict[str, Callable[..., Array]]:
    """Emulated solvers with the call signature of ``replication.SOLVERS``."""
    return {model: _solver(model, covariance) for model in rp.MODELS}


def ge_solvers(covariance: str = "matlab") -> dict[str, Callable[[Array, float], Array]]:
    """The six emulated solvers with the out-of-sample floor ``mu'x >= Rr``."""
    return {m: partial(f, relation="ge") for m, f in solvers(covariance).items()}


def run_in_sample(returns: Array, models: tuple[str, ...] = rp.MODELS) -> pd.DataFrame:
    """All models on the 50-target grid, same columns as ``{ds}_matlab_run.csv`` plus ``cum``."""
    rows = []
    for i, b0 in enumerate(rp.target_grid(returns)):
        for model in models:
            result = minimize(set_b_problem(model, returns, b0))
            stats = rp.portfolio_stats(returns, result.x[: returns.shape[1]])
            rows.append(
                {"i": i, "target": b0, **stats, "model": model,
                 "exitflag": result.exitflag, "iterations": result.iterations}
            )
    return pd.DataFrame(rows)
