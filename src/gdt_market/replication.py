"""In-sample replication of the Komaki & Malakooti portfolio experiments.

Data: the five Bruni et al. (2016) weekly-return datasets (DowJones, NASDAQ100,
FTSE100, SP500, FF49Industries). Reference results: the workbook embedded in the
web supplement, extracted to ``references/komaki_results/in_sample.xlsx``.

Protocol, reverse-engineered from that workbook and checked in the notebook
``notebooks/komaki_replication.ipynb``:

* the whole sample is used (no train/test split);
* 50 target returns ``Rr = linspace(min_j mu_j, max_j mu_j, 50)``;
* the target is an **equality**, ``mu'x = Rr`` (every achieved mean in the
  workbook equals its target to 1e-15), together with ``sum x = 1`` and
  ``0 <= x <= 1``;
* GDT reference points are joint over all assets and weeks, with phi = 0.01;
* Std is the sample standard deviation (N-1) of the portfolio series, Div is
  ``1 / sum x_i^2``, rmax and rmin are the extremes of the portfolio series;
* the summary rows are column means over the 50 targets, and the Sharpe ratio
  there is ``mean(mu_i / Std_i)``, not ``mean(mu) / mean(Std)``.

P1-P6 are solved with :mod:`gdt_market.fmincon_ip`, a Python stand-in for MATLAB's
``fmincon`` interior-point run as Professor Komaki's ``.m`` files call it: equal-weight
start, default options, stopped at 3000 function evaluations. It reproduces our MATLAB
run of his code (``{ds}_matlab_run.csv``). CVaR is a linear program (``linprog`` in
``util_Based.m``); CPT follows ``cpt_fixed``'s single SQP run from 1/n.

``scipy`` comes from the ``experiments`` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PHI = 0.01
N_GRID = 50
DATASETS = ("DowJones", "NASDAQ100", "FTSE100", "SP500", "FF49Industries")
MODELS = ("P1", "P2", "P3", "P4", "P5", "P6")
MODEL_NAMES = {
    "P1": "M-V",
    "P2": "MAD",
    "P3": "two-sided",
    "P4": "RA-GDT",
    "P5": "RP-GDT",
    "P6": "GDT",
    "CVaR": "CVaR",
    "CPT": "CPT",
}
EXTRA_MODELS = ("CVaR", "CPT")
"""Models added by the team (util_Based.m); not in the paper or Komaki's workbooks."""
ALL_MODELS = (*MODELS, *EXTRA_MODELS)
CVAR_CONFIDENCE = 0.95
STATS = ("mu", "std", "div", "rmax", "rmin")

Array = NDArray[np.float64]

class InfeasibleTarget(ValueError):
    """No long-only portfolio reaches the target return."""



# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def load_returns(data_dir: Path, dataset: str) -> Array:
    """Weekly asset returns (T x N) from the Bruni workbook's first sheet."""
    frame = pd.read_excel(Path(data_dir) / f"{dataset}.xlsx", sheet_name=0, header=None)
    returns = frame.to_numpy(dtype=float)
    if not np.all(np.isfinite(returns)):
        raise ValueError(f"{dataset}: non-finite returns")
    return returns


def load_reference(workbook: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 50-row grid table and the 6-row summary table for one dataset sheet.

    Returns ``(grid, summary)``. ``grid`` is long-format with columns
    ``model, i, mu, std, div, rmax, rmin``; ``summary`` is indexed by model with
    ``mu, std, div, rmax, rmin, sharpe``.
    """
    import openpyxl

    sheet = openpyxl.load_workbook(workbook, data_only=True, read_only=True)[dataset]
    rows = list(sheet.iter_rows(values_only=True))
    block = np.array([[rows[i][c] for c in range(30)] for i in range(2, 2 + N_GRID)], float)

    grid = pd.concat(
        [
            pd.DataFrame(block[:, 5 * k : 5 * k + 5], columns=STATS).assign(
                model=model, i=np.arange(N_GRID)
            )
            for k, model in enumerate(MODELS)
        ],
        ignore_index=True,
    )[["model", "i", *STATS]]

    head = next(i for i, r in enumerate(rows) if i > 2 and r[0] == "μ")
    summary = pd.DataFrame(
        [[rows[i][c] for c in range(6)] for i in range(head + 1, head + 7)],
        index=pd.Index(MODELS, name="model"),
        columns=[*STATS, "sharpe"],
    ).astype(float)
    return grid, summary


def target_grid(returns: Array, n: int = N_GRID) -> Array:
    """Target returns: evenly spaced from the lowest to the highest asset mean."""
    means = returns.mean(axis=0)
    return np.linspace(means.min(), means.max(), n)


def joint_reference_points(returns: Array, phi: float = PHI) -> tuple[float, float]:
    """Eq. (18) and (24): one pair of reference points over all assets and weeks."""
    low, high = float(returns.min()), float(returns.max())
    span = high - low
    return low - phi * span, high + phi * span


# --------------------------------------------------------------------------
# the MATLAB covariance
# --------------------------------------------------------------------------


def matlab_loop_covariance(returns: Array) -> Array:
    """Covariance exactly as ``MV.m`` builds it.

    ``MV.m`` fills a scratch matrix ``a`` one column at a time inside a loop
    over pairs ``(i, j > i)``. Column ``a(:,1)`` is never assigned, so MATLAB
    zero-fills it and every covariance involving asset 1 -- including its own
    variance -- comes out as 0. Asset 1 therefore looks riskless to the
    optimiser.
    """
    t, n = returns.shape
    scratch = np.zeros_like(returns)
    covar = np.zeros((n, n))
    for i in range(n):
        for j in range(n - 1, i, -1):
            scratch[:, j] = returns[:, j]
            c = np.cov(scratch[:, i], scratch[:, j])
            covar[i, i], covar[i, j], covar[j, i], covar[j, j] = c[0, 0], c[0, 1], c[0, 1], c[1, 1]
    return covar


# --------------------------------------------------------------------------
# solvers -- target mu'x = b0 (in-sample) or mu'x >= b0 (out-of-sample, Eq. 3),
# sum x = 1, 0 <= x <= 1
# --------------------------------------------------------------------------

RELATIONS = ("eq", "ge")


def _clean(weights: Array) -> Array:
    w = np.clip(np.asarray(weights, dtype=float).ravel(), 0.0, None)
    return w / w.sum()


def _endpoint(returns: Array, b0: float, relation: str = "eq") -> Array | None:
    """At the lowest or highest target only one portfolio is feasible: the extreme asset.

    The feasible set collapses to a point there, which interior-point solvers handle
    badly, so it is returned directly. With ``mu'x >= b0`` only the top end collapses.
    """
    if relation not in RELATIONS:
        raise ValueError(f"relation must be one of {RELATIONS}")
    means = returns.mean(axis=0)
    span = means.max() - means.min()
    if b0 > means.max() + 1e-12 * max(1.0, span):
        raise InfeasibleTarget(f"target {b0:.6g} is above every asset mean")
    edges = ((int(np.argmin(means)), means.min()), (int(np.argmax(means)), means.max()))
    for j, edge in edges if relation == "eq" else edges[1:]:
        if abs(b0 - edge) <= 1e-12 * max(1.0, span):
            w = np.zeros(returns.shape[1])
            w[j] = 1.0
            return w
    return None


def _fmincon(model: str, covariance: str = "matlab") -> Callable[..., Array]:
    """P1-P6 through :mod:`gdt_market.fmincon_ip` (imported late: it imports this module)."""

    def run(returns: Array, b0: float, relation: str = "eq") -> Array:
        from .fmincon_ip import solvers

        return solvers(covariance)[model](returns, b0, relation)

    run.__name__ = f"fmincon_{model}"
    return run


def solve_cvar(
    returns: Array, b0: float, relation: str = "eq", confidence: float = CVAR_CONFIDENCE
) -> Array:
    """Minimum CVaR95 of the loss (``mean_cvar`` in util_Based.m) at the same target.

    The MATLAB has no target; it is added here so CVaR sits on the same grid as P1-P6.
    """
    from .cvar import solve_min_cvar

    edge = _endpoint(returns, b0, relation)
    if edge is not None:
        return edge
    sol = solve_min_cvar(returns, confidence, target_return=b0, target_relation=relation)
    return _clean(sol.weights)


def solve_cpt(returns: Array, b0: float, relation: str = "eq") -> Array:
    """CPT value as ``cpt_fixed`` in util_Based.m maximises it (one SQP run from 1/n,
    fmincon's budget), at the same target; see cpt.py."""
    from .cpt import solve_cpt_fmincon

    edge = _endpoint(returns, b0, relation)
    if edge is not None:
        return edge
    return solve_cpt_fmincon(returns, b0, relation)


SOLVERS: dict[str, Callable[[Array, float], Array]] = {
    **{model: _fmincon(model) for model in MODELS},
    "CVaR": solve_cvar,
    "CPT": solve_cpt,
}


# --------------------------------------------------------------------------
# statistics and the experiment
# --------------------------------------------------------------------------


def cumulative_return(series: Array) -> float:
    """Compounded return of a series of simple returns, prod(1 + r_t) - 1."""
    return float(np.expm1(np.sum(np.log1p(series))))


def portfolio_stats(returns: Array, weights: Array) -> dict[str, float]:
    """mu, Std (N-1), Div = 1/sum x^2, rmax, rmin -- as in the workbook -- and cum.

    ``cum`` (not in the workbook) is the cumulative return over the whole sample,
    defined as in the advisor's ``Sharpe_19Performances.m``.
    """
    series = returns @ weights
    return {
        "mu": float(series.mean()),
        "std": float(series.std(ddof=1)),
        "div": float(1.0 / np.sum(weights**2)),
        "rmax": float(series.max()),
        "rmin": float(series.min()),
        "cum": cumulative_return(series),
    }


def run_in_sample(
    returns: Array,
    models: tuple[str, ...] = MODELS,
    solvers: dict[str, Callable[[Array, float], Array]] | None = None,
    n_grid: int = N_GRID,
    cache: Path | None = None,
) -> pd.DataFrame:
    """Solve every model at every target; long format, cached to CSV if asked."""
    if cache is not None and Path(cache).exists():
        return pd.read_csv(cache)
    solvers = solvers or SOLVERS
    rows = []
    for i, b0 in enumerate(target_grid(returns, n_grid)):
        for model in models:
            weights = solvers[model](returns, b0)
            rows.append({"model": model, "i": i, "target": b0, **portfolio_stats(returns, weights)})
    frame = pd.DataFrame(rows)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    return frame


def summarize(grid: pd.DataFrame) -> pd.DataFrame:
    """Column means over the targets, with Sharpe = mean(mu_i / Std_i), and mean cum if cached."""
    out = grid.groupby("model")[list(STATS)].mean()
    out["sharpe"] = (grid["mu"] / grid["std"]).groupby(grid["model"]).mean()
    if "cum" in grid:
        out["cum"] = grid.groupby("model")["cum"].mean()
    return out.loc[[m for m in ALL_MODELS if m in out.index]]
