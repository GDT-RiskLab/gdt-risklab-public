"""Cumulative Prospect Theory (CPT) portfolios, ported from the team's util_Based.m.

Source: ``cpt_fixed`` / ``cpt_objective2`` in ``util_Based.m`` (Yue / Huan). That
MATLAB maximises the CPT value of the portfolio's weekly returns with the
Tversky-Kahneman (1992) parameters fixed:

* value function ``v(x) = x^0.88`` for gains, ``-2.25 (-x)^0.88`` for losses;
* probability weighting ``w(p) = p^g / (p^g + (1-p)^g)^(1/g)``, g = 0.61 (gains),
  0.69 (losses);
* reference point ``r0 = 0``, equal scenario probabilities ``1/T``;
* ``sum x = 1``, ``0 <= x <= 1``, ``fmincon`` (sqp) from ``x0 = 1/n``.

The ``cpt`` variant that also optimises alpha, beta, lambda and the two gammas is
not ported: with them as decision variables the optimiser drives the portfolio to
100 % in the highest-mean asset.

Fidelity notes:

* **Rank order.** The MATLAB sorts gains and losses in ascending magnitude and
  cumulates probabilities from the *smallest* one, so ``w(1/T)`` goes to the
  gain (and loss) closest to zero. Textbook CPT cumulates from the most extreme
  outcome. ``ordering="matlab"`` (default) keeps the MATLAB rule, ``"tk"`` gives
  the textbook one.
* **Target.** The MATLAB has no return constraint. To sit next to P1-P6 in the
  Komaki protocol, ``solve_cpt_fmincon`` adds the same target as the other models:
  ``mu'x = b0`` in-sample, ``mu'x >= b0`` out-of-sample.
* **Solver.** CPT is neither convex nor concave in the weights. As in the MATLAB,
  one SQP run from ``1/n``, stopped at fmincon's default budget
  (:func:`solve_cpt_fmincon`); no restarts, so the result is what ``cpt_fixed``
  returns, not a searched-for best CPT portfolio.
* ``cptCE`` in the MATLAB (certainty equivalent, used only for reporting) uses the
  Prelec weighting instead of the one optimised here; it is not needed for the
  comparison and is not ported.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

ALPHA, BETA, LAMBDA = 0.88, 0.88, 2.25
GAMMA_GAIN, GAMMA_LOSS = 0.61, 0.69
ORDERINGS = ("matlab", "tk")

def tk_weight(p: Array, gamma: float) -> Array:
    """Tversky-Kahneman probability weighting, w(0) = 0, w(1) = 1."""
    p = np.asarray(p, dtype=float)
    return p**gamma / (p**gamma + (1.0 - p) ** gamma) ** (1.0 / gamma)


def _decision_weights(series: Array, ordering: str) -> tuple[Array, Array]:
    """Per-scenario decision weights pi and outcomes x = series - r0, column-wise.

    ``series`` is (T,) or (T, K). Returns ``(pi, x)`` of the same shape.
    """
    if ordering not in ORDERINGS:
        raise ValueError(f"ordering must be one of {ORDERINGS}")
    x = np.asarray(series, dtype=float)
    flat = x.ndim == 1
    if flat:
        x = x[:, None]
    t = x.shape[0]
    order = np.argsort(x, axis=0, kind="stable")
    xs = np.take_along_axis(x, order, axis=0)
    gain = xs >= 0
    n_gain = gain.sum(axis=0)
    n_loss = t - n_gain
    pos = np.arange(t)[:, None]
    # rank 1..k counted from the outcome closest to zero (the MATLAB rule)
    rank_gain = pos - n_loss + 1
    rank_loss = n_loss - pos
    if ordering == "tk":  # count from the most extreme outcome instead
        rank_gain = n_gain - rank_gain + 1
        rank_loss = n_loss - rank_loss + 1
    rank = np.where(gain, rank_gain, rank_loss)
    gamma = np.where(gain, GAMMA_GAIN, GAMMA_LOSS)
    pi_sorted = tk_weight(rank / t, gamma) - tk_weight((rank - 1) / t, gamma)
    pi = np.empty_like(pi_sorted)
    np.put_along_axis(pi, order, pi_sorted, axis=0)
    return (pi[:, 0], x[:, 0]) if flat else (pi, x)


def _value(x: Array) -> Array:
    return np.where(x >= 0, np.abs(x) ** ALPHA, -LAMBDA * np.abs(x) ** BETA)


def cpt_value(series, r0: float = 0.0, ordering: str = "matlab") -> float | Array:
    """CPT value of a return series (or of each column of a T x K matrix)."""
    pi, x = _decision_weights(np.asarray(series, dtype=float) - r0, ordering)
    return (pi * _value(x)).sum(axis=0)


def _objective(returns: Array, r0: float, ordering: str):
    """-CPT(R x) and its gradient (exact wherever the rank order is locally fixed)."""

    def fun(w: Array) -> tuple[float, Array]:
        pi, x = _decision_weights(returns @ w - r0, ordering)
        ax = np.maximum(np.abs(x), 1e-12)
        slope = np.where(x >= 0, ALPHA * ax ** (ALPHA - 1), LAMBDA * BETA * ax ** (BETA - 1))
        return -float(pi @ _value(x)), -(pi * slope) @ returns

    return fun


class _Budget(Exception):
    pass


def solve_cpt_fmincon(
    returns: Array,
    b0: float | None = None,
    relation: str = "eq",
    r0: float = 0.0,
    ordering: str = "matlab",
    max_weight: float = 1.0,
) -> Array:
    """CPT as ``cpt_fixed`` runs it: one SQP run from ``1/n``, stopped by fmincon's budget.

    ``fmincon`` with ``Algorithm='sqp'`` has no objective gradient here, so it uses forward
    differences (``n`` evaluations per gradient) and stops at its default
    ``MaxFunctionEvaluations = 100 * n`` or at ``MaxIterations = 1000``. SciPy's SLSQP walks
    the same kind of path; this returns its last iterate when the budget runs out. The
    target (``mu'x = b0`` or ``>= b0``) is added so CPT sits on the P1-P6 grid; ``b0=None``
    is the unconstrained ``cpt_fixed``. ``max_weight`` caps every weight (1 in the MATLAB).
    """
    from scipy.optimize import minimize

    returns = np.asarray(returns, dtype=float)
    n = returns.shape[1]
    means = returns.mean(axis=0)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}]
    if b0 is not None:
        if relation not in ("eq", "ge"):
            raise ValueError("relation must be 'eq' or 'ge'")
        span = means.max() - means.min()
        if b0 > means.max() + 1e-12 * max(1.0, span):
            from .replication import InfeasibleTarget

            raise InfeasibleTarget(f"target {b0:.6g} is above every asset mean")
        if relation == "eq":
            for j in (int(np.argmin(means)), int(np.argmax(means))):
                if abs(b0 - means[j]) <= 1e-12 * max(1.0, span):
                    w = np.zeros(n)
                    w[j] = 1.0
                    return w
        kind = "eq" if relation == "eq" else "ineq"
        cons.append({"type": kind, "fun": lambda w: means @ w - b0, "jac": lambda w: means})

    budget = 100 * n
    count = [0]
    last = [np.full(n, 1.0 / n)]

    def fun(w: Array) -> float:
        count[0] += 1
        if count[0] > budget:
            raise _Budget
        return -float(cpt_value(returns @ w, r0, ordering))

    try:
        res = minimize(fun, last[0], method="SLSQP", bounds=[(0.0, max_weight)] * n,
                       constraints=cons, callback=lambda w: last.__setitem__(0, w.copy()),
                       options={"maxiter": 1000, "ftol": 1e-12})
        w = res.x
    except _Budget:
        w = last[0]
    if b0 is not None:
        w = _restore_target(w, means, b0, relation, max_weight)
    w = np.clip(w, 0.0, max_weight)
    return w / w.sum()


def _restore_target(w: Array, means: Array, b0: float, relation: str, cap: float) -> Array:
    """Nearest point to ``w`` with ``sum x = 1``, the target and ``0 <= x <= cap``.

    An SQP iterate can miss the linear constraints by a little (SciPy >= 1.16 leaves up to
    about 1e-6 on the target when the budget stops the run). ``fmincon`` keeps its iterates
    on linear constraints once it has reached them, so the iterate is moved back onto the
    feasible set, by the smallest Euclidean step. Points already feasible are returned as is.
    """
    w = np.clip(np.asarray(w, dtype=float), 0.0, cap)
    gap = means @ w / w.sum() - b0
    if abs(w.sum() - 1.0) <= 1e-12 and (gap >= -1e-12 if relation == "ge" else abs(gap) <= 1e-12):
        return w
    from scipy.optimize import minimize

    n = len(w)
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n)},
            {"type": "eq" if relation == "eq" else "ineq", "fun": lambda x: means @ x - b0,
             "jac": lambda x: means}]
    res = minimize(lambda x: (float((x - w) @ (x - w)), 2 * (x - w)), w, jac=True,
                   method="SLSQP", bounds=[(0.0, cap)] * n, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-16})
    return res.x
