"""Mixed RA/RP GDT allocation driven by the user's risk parameters z and zX.

This is the allocation layer of the operator interface. For a window of weekly
returns ``R`` (T x N) and a long-only portfolio ``w`` the portfolio signal is
``p = R w``. With the joint reference points ``yL, yU`` of the window (phi =
0.01, as in ``replication``):

* ``GV = yL + G(p - yL)`` and ``XV = yU - G(yU - p)``, with ``G`` the geometric
  mean, so ``GD = EV - GV`` and ``XD = XV - EV``;
* the allocation maximises the Mixed GDT utility ``EV + z GD + zX XD``
  (``gdt.mixed_gdt_utility``) with ``-1 <= z <= 0`` and ``0 <= zX <= 1``,
  subject to ``sum w = 1`` and ``0 <= w <= cap``.

Expanded, the utility is ``(1 + z - zX) EV - z G(p - yL) - zX G(yU - p) + const``.
The ``-z G`` term is concave, but ``-zX G`` is convex, so for ``zX > 0`` the
problem is non-concave. It is solved by the convex-concave procedure: the convex
term is replaced by its tangent at the current point (a lower bound), the
resulting concave program is solved, and the step is repeated until the utility
stops rising. Several fixed starts are run and the best end point is kept, so a
rerun from the same data gives the same answer. Because a convex objective peaks
at a vertex, the position cap is what keeps the allocation from collapsing into
one stock.

``cvxpy`` comes from the ``experiments`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .replication import PHI, joint_reference_points

Array = NDArray[np.float64]

N_RANDOM_STARTS = 3
MAX_ITER = 40
TOL = 1e-10


@dataclass(frozen=True, slots=True)
class PortfolioState:
    """EV, GV, GD, XV, XD of one portfolio signal under fixed reference points."""

    ev: float
    gv: float
    gd: float
    xv: float
    xd: float
    utility: float


def _geomean(values: Array) -> float:
    return float(np.exp(np.mean(np.log(values))))


def asset_states(returns: Array, phi: float = PHI) -> dict[str, Array]:
    """Per-asset EV, GV, GD, XV, XD under the joint reference points of the window."""
    lower, upper = joint_reference_points(returns, phi)
    ev = returns.mean(axis=0)
    gv = lower + np.exp(np.log(returns - lower).mean(axis=0))
    xv = upper - np.exp(np.log(upper - returns).mean(axis=0))
    return {"ev": ev, "gv": gv, "gd": ev - gv, "xv": xv, "xd": xv - ev,
            "y_l": np.array(lower), "y_u": np.array(upper)}


def rolling_states(returns: Array, window: int, phi: float = PHI) -> dict[str, Array]:
    """Per-asset GD and XD over a sliding window (one row per window end)."""
    t = returns.shape[0]
    gd, xd = [], []
    for end in range(window, t + 1):
        s = asset_states(returns[end - window : end], phi)
        gd.append(s["gd"])
        xd.append(s["xd"])
    return {"gd": np.array(gd), "xd": np.array(xd)}


def portfolio_state(
    returns: Array, w: Array, z: float, z_x: float, phi: float = PHI
) -> PortfolioState:
    """State and Mixed GDT utility of the portfolio ``w`` (joint reference points)."""
    lower, upper = joint_reference_points(returns, phi)
    p = returns @ w
    ev = float(p.mean())
    gv = lower + _geomean(p - lower)
    xv = upper - _geomean(upper - p)
    gd, xd = ev - gv, xv - ev
    return PortfolioState(ev, gv, gd, xv, xd, ev + z * gd + z_x * xd)


def _starts(returns: Array, cap: float) -> list[Array]:
    n = returns.shape[1]
    starts = [np.full(n, 1.0 / n)]
    # fill the highest-mean assets up to the cap
    greedy = np.zeros(n)
    left = 1.0
    for j in np.argsort(-returns.mean(axis=0)):
        greedy[j] = min(cap, left)
        left -= greedy[j]
        if left <= 0:
            break
    starts.append(greedy)
    rng = np.random.default_rng(398)
    for _ in range(N_RANDOM_STARTS):
        w = rng.dirichlet(np.ones(n))
        for _ in range(50):  # push into the capped simplex
            w = np.minimum(w, cap)
            w = w / w.sum()
            if w.max() <= cap + 1e-12:
                break
        starts.append(w)
    return starts


def solve_mixed(
    returns: Array,
    z: float,
    z_x: float,
    cap: float = 1.0,
    target: float | None = None,
    phi: float = PHI,
) -> Array:
    """Weights maximising ``EV + z GD + zX XD`` with ``sum w = 1``, ``0 <= w <= cap``.

    With ``target`` the mean return is fixed, ``mu'w = target``, as in the paper's
    P4-P6, so z and zX only decide how downside and upside dispersion are traded.
    """
    import cvxpy as cp

    if not (-1 <= z <= 0 and 0 <= z_x <= 1):
        raise ValueError("z must be in [-1, 0] and zX in [0, 1]")
    t, n = returns.shape
    if cap * n < 1 - 1e-12:
        raise ValueError(f"cap {cap} is too small for {n} assets")
    lower, upper = joint_reference_points(returns, phi)
    mu = returns.mean(axis=0)

    w = cp.Variable(n, nonneg=True)
    c = cp.Parameter(n)  # linear part: (1 + z - zX) mu plus the tangent of the convex term
    objective = c @ w
    constraints = [cp.sum(w) == 1, w <= cap]
    if target is not None:
        constraints.append(mu @ w == target)
    if z < 0:
        g = cp.Variable(nonneg=True)  # g <= G(R w - yL)
        constraints.append(cp.sum(-cp.rel_entr(g * np.ones(t), returns @ w - lower)) >= 0)
        objective = objective - z * g
    problem = cp.Problem(cp.Maximize(objective), constraints)

    def solve_with(coef: Array) -> Array:
        c.value = coef
        for solver in ("CLARABEL", "SCS"):
            try:
                problem.solve(solver=solver)
            except cp.error.SolverError:
                continue
            if problem.status in ("optimal", "optimal_inaccurate") and w.value is not None:
                v = np.clip(w.value, 0.0, cap)
                return v / v.sum()
        raise RuntimeError(f"no solver reached an optimum at z={z}, zX={z_x}")

    def utility(v: Array) -> float:
        return portfolio_state(returns, v, z, z_x, phi).utility

    base = (1 + z - z_x) * mu
    if z_x == 0:
        return solve_with(base)

    best, best_u = None, -np.inf
    for v in _starts(returns, cap):
        u = -np.inf  # a start need not meet the return target, so always take the first step
        for _ in range(MAX_ITER):
            a = upper - returns @ v
            grad = -_geomean(a) * (returns / a[:, None]).mean(axis=0)  # d G(yU - R w) / dw
            nxt = solve_with(base - z_x * grad)
            u_next = utility(nxt)
            if u_next <= u + TOL:
                if u_next > u:
                    v, u = nxt, u_next
                break
            v, u = nxt, u_next
        if u > best_u + TOL:
            best, best_u = v, u
    return best
