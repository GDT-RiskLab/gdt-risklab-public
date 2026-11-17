"""Ratio-maximising portfolios: Sharpe (M-V), STARR (CVaR) and RDT-1 (GDT-1).

Python version of the advisor's ``Sharpe_19Performances.m`` (Oct. 28, 2026) and
the note ``SharpeRatio.pdf``. Protocol, same as the MATLAB code:

* chronological split, the first ``floor(0.7 T)`` weeks train, the rest test;
* long-only, ``sum x = 1``; each model maximises its ratio on training data:
  Sharpe ``(mu - rf) / std``, STARR ``(mu - rf) / CVaR_beta(rf - R_p)``,
  RDT-1 ``(mu - rf) / RD``;
* ``RD = AM - GM`` of ``R_p - r0``; ``r0`` is the joint training minimum minus
  1 % of the joint training range (no test data is used for it);
* the three weight vectors are scored with the same 19 measures, in sample and
  out of sample; std is population (divide by T), VaR is the nearest-rank
  empirical quantile, CVaR the fractional-tail average.

MATLAB maximises the ratios with multi-start ``fmincon`` (SQP). Here each ratio
is turned into a convex program with the Charnes-Cooper change of variables
``y = x / t``: the numerator and the three risks are all positively homogeneous
in ``x`` (``R_p - r0 = (R - r0) x`` when ``sum x = 1``), so maximising the ratio
is the same as minimising the risk of ``y`` subject to ``(mu - rf)' y = 1``,
``y >= 0``, and ``x = y / sum y``. This needs a positive optimal numerator,
which holds for every Bruni dataset. Sharpe is a QP, STARR an LP, RDT-1 an
exponential-cone program; Clarabel solves all three.

``cvxpy`` comes from the ``experiments`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Array = NDArray[np.float64]

MODELS = ("Sharpe", "STARR", "RDT1")

METRIC_NAMES = (
    "Mean return",
    "Volatility",
    "Sharpe ratio",
    "Downside deviation",
    "Sortino ratio",
    "Omega ratio",
    "Value-at-Risk (95%)",
    "CVaR (95%)",
    "STARR ratio",
    "RDT-1 risk",
    "RDT-1 ratio",
    "Reference-adjusted RDT ratio",
    "Cumulative return",
    "Geometric mean return",
    "Herfindahl index (HHI)",
    "Information ratio",
    "Effective number of holdings",
    "Diversification ratio",
    "Skewness",
)
# +1 higher is better, -1 lower is better, 0 context-dependent.
DIRECTIONS = (1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, 1, 1, 0)


@dataclass(frozen=True)
class Settings:
    train_fraction: float = 0.70
    rf: float = 0.0
    beta: float = 0.95
    reference_cushion: float = 0.01


DEFAULT = Settings()


# --------------------------------------------------------------------------
# risk measures (same definitions as the MATLAB local functions)
# --------------------------------------------------------------------------


def reference_point(train: Array, cushion: float = 0.01) -> float:
    """RDT reference r0: joint training minimum minus a cushion of the range."""
    lo, hi = float(np.min(train)), float(np.max(train))
    return lo - max(1e-8, cushion * (hi - lo))


def empirical_var(losses: Array, beta: float) -> float:
    """Nearest-rank empirical beta-quantile of the losses."""
    x = np.sort(np.asarray(losses, dtype=float).ravel())
    index = max(1, min(x.size, int(np.ceil(beta * x.size))))
    return float(x[index - 1])


def empirical_cvar(losses: Array, beta: float) -> float:
    """Mean of the worst (1 - beta) share of losses, with a fractional last term."""
    x = np.sort(np.asarray(losses, dtype=float).ravel())[::-1]
    q = x.size * (1 - beta)
    k = int(np.floor(q))
    if k == 0:
        return float(x[0])
    return float((x[:k].sum() + (q - k) * x[k]) / q)


def rdt_risk(returns: Array, r0: float) -> float:
    """RD = arithmetic mean minus geometric mean of ``returns - r0``."""
    a = np.asarray(returns, dtype=float).ravel() - r0
    if np.any(a <= 0) or not np.all(np.isfinite(a)):
        return float("nan")
    m = a.mean()
    return max(0.0, float(-m * np.expm1(np.mean(np.log(a / m)))))


def _ratio(numerator: float, denominator: float) -> float:
    if np.isfinite(numerator) and np.isfinite(denominator) and denominator > 1e-14:
        return numerator / denominator
    return float("nan")


# --------------------------------------------------------------------------
# optimisation
# --------------------------------------------------------------------------


def _normalise(y: Array) -> Array:
    w = np.maximum(np.asarray(y, dtype=float), 0.0)
    return w / w.sum()


def max_ratio_weights(train: Array, model: str, settings: Settings = DEFAULT,
                      max_weight: float | None = None) -> Array:
    """Long-only weights that maximise the model's ratio on the training data.

    ``max_weight`` caps every weight: ``x_i <= c`` is ``y_i <= c sum(y)`` after the
    change of variables.
    """
    import cvxpy as cp

    t, n = train.shape
    mu = train.mean(axis=0)
    y = cp.Variable(n, nonneg=True)
    scale = [(mu - settings.rf) @ y == 1]
    if max_weight is not None:
        scale.append(y <= max_weight * cp.sum(y))

    if model == "Sharpe":
        objective = cp.sum_squares((train - mu) @ y) / t
        constraints = scale
    elif model == "STARR":
        # Rockafellar-Uryasev: CVaR = min_eta eta + mean((loss - eta)^+) / (1 - beta)
        eta = cp.Variable()
        d = cp.Variable(t, nonneg=True)
        objective = eta + cp.sum(d) / (t * (1 - settings.beta))
        constraints = [*scale, d >= settings.rf * cp.sum(y) - train @ y - eta]
    elif model == "RDT1":
        # AM - GM of a = (R - r0) y; s <= GM(a)  <=>  sum_t s log(a_t / s) >= 0
        r0 = reference_point(train, settings.reference_cushion)
        a = (train - r0) @ y
        s = cp.Variable(pos=True)
        objective = cp.sum(a) / t - s
        constraints = [*scale, cp.sum(-cp.rel_entr(s, a)) >= 0]
    else:
        raise ValueError(f"unknown model {model!r}")

    problem = cp.Problem(cp.Minimize(objective), constraints)
    tight = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12}
    problem.solve(solver="CLARABEL", **tight)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{model}: solver status {problem.status}")
    return _normalise(y.value)


# --------------------------------------------------------------------------
# the 19 measures
# --------------------------------------------------------------------------


def all_metrics(returns: Array, w: Array, benchmark: Array, r0: float, settings: Settings) -> Array:
    """The 19 measures of ``allMetrics`` in the MATLAB code, same order."""
    rf, beta = settings.rf, settings.beta
    rp = returns @ w
    mu = rp.mean()
    vol = rp.std()
    excess = mu - rf
    downside = float(np.sqrt(np.mean(np.minimum(rp - rf, 0) ** 2)))
    var = empirical_var(rf - rp, beta)
    cvar = empirical_cvar(rf - rp, beta)
    rd = rdt_risk(rp, r0)
    total_log = np.sum(np.log1p(rp))
    hhi = float(np.sum(w**2))
    active = rp - benchmark
    asset_vol = returns.std(axis=0)
    skew = float(np.mean((rp - mu) ** 3) / vol**3) if vol > 1e-14 else float("nan")
    return np.array(
        [
            mu,
            vol,
            _ratio(excess, vol),
            downside,
            _ratio(excess, downside),
            _ratio(np.mean(np.maximum(rp - rf, 0)), np.mean(np.maximum(rf - rp, 0))),
            var,
            cvar,
            _ratio(excess, cvar),
            rd,
            _ratio(excess, rd),
            _ratio(mu - r0, rd),
            np.expm1(total_log),
            np.expm1(total_log / rp.size),
            hhi,
            _ratio(active.mean(), active.std()),
            _ratio(1.0, hhi),
            _ratio(float(w @ asset_vol), vol),
            skew,
        ]
    )


def best_model(values: Array) -> list[str]:
    """Winner per measure, as ``chooseBest`` in the MATLAB code."""
    best = []
    for row, direction in zip(values, DIRECTIONS, strict=True):
        if direction == 0:
            best.append("Context-dependent")
            continue
        valid = np.flatnonzero(np.isfinite(row))
        if valid.size == 0:
            best.append("Undefined")
            continue
        target = row[valid].max() if direction == 1 else row[valid].min()
        tie = valid[np.abs(row[valid] - target) <= 1e-8 * max(1e-12, abs(target))]
        best.append("Tie" if tie.size > 1 else MODELS[tie[0]])
    return best


# --------------------------------------------------------------------------
# full experiment
# --------------------------------------------------------------------------


def run(returns: Array, settings: Settings = DEFAULT) -> dict[str, pd.DataFrame]:
    """Optimise on the training block, score both blocks; tables as in the Excel."""
    returns = np.asarray(returns, dtype=float)
    t, n = returns.shape
    n_train = int(np.floor(settings.train_fraction * t))
    train, test = returns[:n_train], returns[n_train:]
    r0 = reference_point(train, settings.reference_cushion)
    equal = np.full(n, 1.0 / n)

    weights = np.column_stack([max_ratio_weights(train, m, settings) for m in MODELS])
    ins = np.column_stack([all_metrics(train, w, train @ equal, r0, settings) for w in weights.T])
    oos = np.column_stack([all_metrics(test, w, test @ equal, r0, settings) for w in weights.T])

    names = list(METRIC_NAMES)
    labels = {1: "Higher", -1: "Lower", 0: "Context-dependent"}
    direction = [labels[d] for d in DIRECTIONS]

    def table(values: Array) -> pd.DataFrame:
        frame = pd.DataFrame(values, columns=list(MODELS))
        frame.insert(0, "PreferredDirection", direction)
        frame.insert(0, "Metric", names)
        frame["BestModel"] = best_model(values)
        return frame

    comparison = pd.DataFrame({"Metric": names, "PreferredDirection": direction})
    change = comparison.copy()
    for j, m in enumerate(MODELS):
        comparison[f"{m}_IS"] = ins[:, j]
        comparison[f"{m}_OOS"] = oos[:, j]
        change[f"{m}_Change"] = oos[:, j] - ins[:, j]

    # training ratios of the optimised portfolios (rows 3, 9 and 11 of the measures)
    objectives = pd.DataFrame(
        {"Model": list(MODELS), "OptimizedTrainRatio": [ins[2, 0], ins[8, 1], ins[10, 2]]}
    )
    weight_table = pd.DataFrame(weights, columns=list(MODELS))
    weight_table.insert(0, "Asset", np.arange(1, n + 1))
    settings_table = pd.DataFrame(
        {
            "Setting": [
                "Assets",
                "TrainPeriods",
                "TestPeriods",
                "RiskFreeRate",
                "CVaR_Beta",
                "RDT_Reference",
            ],
            "Value": [n, n_train, t - n_train, settings.rf, settings.beta, r0],
        }
    )
    return {
        "InSample": table(ins),
        "OutOfSample": table(oos),
        "Comparison": comparison,
        "AbsoluteChanges": change,
        "Weights": weight_table,
        "Objectives": objectives,
        "Settings": settings_table,
    }
