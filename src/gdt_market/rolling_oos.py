"""Rolling out-of-sample comparison of the RA-GDT models with standard benchmarks.

Not a paper replication: this is the comparison asked for on our own data. No model has
a return target; every model picks the portfolio it likes best on the estimation window
under the same constraints, ``x >= 0``, ``sum x = 1`` and, in the capped variant,
``x_i <= 5 %``.

==============  ==========================================================================
model           portfolio chosen on the estimation window
==============  ==========================================================================
EW              equal weight 1/N (no estimation)
MV              max ``mu'x - gamma/2 x'Sx``, sample covariance
MV_LW           the same with the Ledoit-Wolf (2004) shrunk covariance
CARA            Arrow-Pratt expected utility, max ``E[-exp(-a r_p)]`` over the window's weeks
CVaR            min CVaR 95 % of the loss (``util_Based.m``, linear program)
CPT             ``cpt_fixed`` of ``util_Based.m``, Tversky-Kahneman parameters
RDT1            max ``mu / RD`` (``sharpe_ratio``, the advisor's RDT-1 ratio)
RDT_Fixed       max ``EV - 0.5 GD``                    (``util_based``)
RDX_Fixed       max ``EV + 0.5 XD``
ARDT_Fixed      max ``EV - 0.6 GD + 0.3 XD``
RDT, RDX, ARDT  the same with z / zx as decision variables; they run to the bound that
                rewards risk, so these versions only chase return (see ``util_based``)
==============  ==========================================================================

Protocol: at every rebalance date the weights are estimated on the last ``window`` weeks
and held for ``hold`` weeks; the dates move by ``hold`` weeks from week ``window`` to the
end of the sample, and the last holding period is cut at the end of the data. Chaining the
held weeks gives one out-of-sample weekly return series per model.

Turnover at a rebalance is ``sum_i |x_i_new - x_i_drifted|``, with the old weights drifted
by the returns of the weeks they were held. The cost of a rebalance is ``cost`` times its
turnover, taken from wealth before the first held week. The first purchase is not counted
(every model would pay it once). ``metrics`` scores gross and net series.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import util_based as ub
from .cpt import solve_cpt_fmincon
from .cvar import empirical_cvar, solve_min_cvar
from .sharpe_ratio import max_ratio_weights, reference_point

Array = NDArray[np.float64]

GAMMA = 5.0
"""Risk aversion of MV, of CARA and of the two certainty equivalents."""
BETA = 0.95
COST = 0.001
"""Proportional transaction cost per unit of turnover (10 basis points)."""
WEEKS_PER_YEAR = 52
MODELS = ("EW", "MV", "MV_LW", "CARA", "CVaR", "CPT", "RDT1", "RDT_Fixed", "RDX_Fixed",
          "ARDT_Fixed", "RDT", "RDX", "ARDT")


# --------------------------------------------------------------------------- estimators


def ledoit_wolf(returns: Array) -> tuple[Array, float]:
    """Ledoit-Wolf (2004) covariance shrunk toward ``mean variance * I``, and the intensity.

    ``S* = (1 - d) S + d m I`` with ``S`` the 1/T sample covariance, ``m = trace(S) / n``
    and ``d = min(1, b^2 / d^2)``, ``d^2 = ||S - m I||_F^2``,
    ``b^2 = sum_t ||x_t x_t' - S||_F^2 / T^2``. Same estimator as scikit-learn's
    ``LedoitWolf``.
    """
    x = np.asarray(returns, dtype=float)
    x = x - x.mean(axis=0)
    t, n = x.shape
    sample = x.T @ x / t
    m = np.trace(sample) / n
    d2 = np.sum((sample - m * np.eye(n)) ** 2)
    b2 = (np.sum(np.sum(x**2, axis=1) ** 2) / t - np.sum(sample**2)) / t
    shrink = 0.0 if d2 == 0 else float(min(1.0, max(0.0, b2 / d2)))
    return (1 - shrink) * sample + shrink * m * np.eye(n), shrink


def _simplex(fun, n: int, cap: float) -> Array:
    """max over ``x >= 0``, ``sum x = 1``, ``x <= cap`` from equal weights (SLSQP)."""
    x = ub._sqp(fun, np.full(n, 1 / n), np.zeros(n), np.full(n, cap), n, maxiter=2000,
                ftol=1e-13)
    return _clean(x, cap)


def _clean(x: Array, cap: float) -> Array:
    x = np.clip(np.asarray(x, dtype=float), 0.0, cap)
    return x / x.sum()


def mean_variance(returns: Array, cap: float = 1.0, gamma: float = GAMMA,
                  shrink: bool = False) -> Array:
    """max ``mu'x - gamma/2 x'Sx``; ``shrink`` swaps the sample covariance for Ledoit-Wolf."""
    mu = returns.mean(axis=0)
    cov = ledoit_wolf(returns)[0] if shrink else np.cov(returns.T)

    def f(x):
        return -(mu @ x - gamma / 2 * x @ cov @ x), -(mu - gamma * (cov @ x))

    return _simplex(f, len(mu), cap)


def cara(returns: Array, cap: float = 1.0, a: float = GAMMA) -> Array:
    """Arrow-Pratt expected utility with constant absolute risk aversion ``a``.

    ``u(r) = -exp(-a r)`` on the portfolio's weekly returns, equal scenario weights. The
    code minimises ``log mean exp(-a R x)``, the same problem (convex), better scaled.
    """
    def f(x):
        e = np.exp(-a * (returns @ x))
        return np.log(e.mean()), -a * (e @ returns) / e.sum()

    return _simplex(f, returns.shape[1], cap)


def rdt1(returns: Array, cap: float = 1.0) -> Array:
    """max ``mu'x / RD`` with ``sharpe_ratio.max_ratio_weights`` (Clarabel).

    When Clarabel does not reach its tolerances on a window, the ratio is maximised
    directly with SLSQP from equal weights; where both work they agree to 1e-6.
    """
    try:
        return _clean(max_ratio_weights(returns, "RDT1", max_weight=cap), cap)
    except RuntimeError:
        mu, above = returns.mean(axis=0), returns - reference_point(returns)

        def f(x):
            a = above @ x
            gm = np.exp(np.log(a).mean())
            rd = a.mean() - gm
            drd = above.mean(axis=0) - gm * (above / a[:, None]).mean(axis=0)
            return -(mu @ x) / rd, -(mu * rd - (mu @ x) * drd) / rd**2

        return _simplex(f, returns.shape[1], cap)


def solve(model: str, returns: Array, cap: float = 1.0) -> Array:
    """Weights of ``model`` on one estimation window, every weight at most ``cap``."""
    n = returns.shape[1]
    if cap * n < 1:
        raise ValueError("cap is too small for a fully invested portfolio")
    if model == "EW":
        return np.full(n, 1 / n)
    if model in ("MV", "MV_LW"):
        return mean_variance(returns, cap, shrink=model == "MV_LW")
    if model == "CARA":
        return cara(returns, cap)
    if model == "CVaR":
        return _clean(solve_min_cvar(returns, BETA, max_weight=cap).weights, cap)
    if model == "CPT":
        return solve_cpt_fmincon(returns, max_weight=cap)
    if model == "RDT1":
        return rdt1(returns, cap)
    if model in ("RDT", "RDT_Fixed", "RDX", "RDX_Fixed", "ARDT", "ARDT_Fixed"):
        return _clean(ub.SOLVE[model](returns, cap=cap)["w"], cap)
    raise ValueError(f"unknown model {model!r}")


# --------------------------------------------------------------------------- backtest


def rebalance_dates(n_weeks: int, window: int, hold: int) -> list[int]:
    """Index of the first held week of every holding period."""
    return list(range(window, n_weeks, hold))


def backtest(returns: Array, window: int, hold: int, cap: float = 1.0,
             models: tuple[str, ...] = MODELS, cost: float = COST,
             solver: Callable[[str, Array, float], Array] = solve) -> dict[str, pd.DataFrame]:
    """Roll every model through the sample.

    Returns ``weekly`` (one row per out-of-sample week and model: gross and net return),
    ``rebalances`` (turnover and cost of every rebalance) and ``weights`` (one row per
    rebalance and model, one column per asset).
    """
    returns = np.asarray(returns, dtype=float)
    weekly, rebalances, weights = [], [], []
    for model in models:
        drifted = None
        for k, t in enumerate(rebalance_dates(returns.shape[0], window, hold)):
            w = solver(model, returns[t - window : t], cap)
            turnover = 0.0 if drifted is None else float(np.abs(w - drifted).sum())
            held = returns[t : t + hold]
            growth = np.cumprod(1 + held, axis=0)
            path = growth @ w  # buy and hold inside the period, no weekly re-set
            gross = np.diff(np.r_[1.0, path]) / np.r_[1.0, path[:-1]]
            net = gross.copy()
            net[0] = (1 - cost * turnover) * (1 + gross[0]) - 1
            drifted = w * growth[-1] / path[-1]
            rebalances.append({"model": model, "rebalance": k, "week": t, "turnover": turnover,
                               "cost": cost * turnover})
            weights.append({"model": model, "rebalance": k, "week": t,
                            **{f"x{i}": v for i, v in enumerate(w)}})
            weekly += [{"model": model, "week": t + j, "gross": g, "net": m}
                       for j, (g, m) in enumerate(zip(gross, net, strict=True))]
    return {"weekly": pd.DataFrame(weekly), "rebalances": pd.DataFrame(rebalances),
            "weights": pd.DataFrame(weights)}


# --------------------------------------------------------------------------- metrics


def ce_cara(r: Array, a: float = GAMMA) -> float:
    """Certainty-equivalent weekly return under CARA: ``-log(mean exp(-a r)) / a``."""
    return float(-np.log(np.mean(np.exp(-a * np.asarray(r, dtype=float)))) / a)


def ce_mv(r: Array, gamma: float = GAMMA) -> float:
    """Mean-variance certainty equivalent ``mean - gamma/2 var`` (DeMiguel et al. 2009)."""
    r = np.asarray(r, dtype=float)
    return float(r.mean() - gamma / 2 * r.var(ddof=1))


def series_metrics(r: Array) -> dict[str, float]:
    """Realized measures of one weekly return series (rf = 0)."""
    r = np.asarray(r, dtype=float)
    return {
        "mean": float(r.mean()),
        "ann_return": float(r.mean() * WEEKS_PER_YEAR),
        "vol": float(r.std(ddof=1)),
        "sharpe": float(r.mean() / r.std(ddof=1)),
        "ann_sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)),
        "cvar95": empirical_cvar(-r, BETA),
        "ce_cara": ce_cara(r),
        "ce_mv": ce_mv(r),
        "cum": float(np.prod(1 + r) - 1),
    }


def metrics(result: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per model: gross measures, turnover and cost, and the net measures.

    ``turnover`` is the mean over the rebalances after the first purchase, ``cost_total``
    the sum of their costs (share of wealth), ``n_eff`` the mean of ``1 / sum x_i^2``.
    """
    rows = {}
    for model, frame in result["weekly"].groupby("model", sort=False):
        reb = result["rebalances"].query("model == @model and rebalance > 0")
        w = result["weights"].query("model == @model").filter(regex=r"^x\d+$").to_numpy()
        gross = series_metrics(frame["gross"].to_numpy())
        net = series_metrics(frame["net"].to_numpy())
        rows[model] = {
            **gross,
            "turnover": float(reb["turnover"].mean()) if len(reb) else 0.0,
            "cost_total": float(reb["cost"].sum()),
            **{f"net_{k}": net[k] for k in ("ann_return", "ann_sharpe", "ce_cara", "cum")},
            "n_eff": float(np.mean(1 / np.sum(w**2, axis=1))),
            "max_weight": float(w.max()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")
