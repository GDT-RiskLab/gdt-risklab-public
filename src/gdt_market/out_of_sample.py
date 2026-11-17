"""Out-of-sample experiment of the Komaki & Malakooti paper (Section 5.2.2).

The web supplement ships only the per-window solvers, not the loop over windows,
so the protocol here was recovered from Professor Komaki's out-of-sample
workbooks (``out_of_sample_Rr0.2.xlsx`` / ``_Rr0.3.xlsx``):

* each window estimates the portfolio on 52 weeks and holds it for the next 12;
* windows advance by 12 weeks and the first estimation window starts at week 53
  (index 52) -- the first 52 weeks of every dataset are never used;
* the return target is a floor, ``mu'x >= Rr`` (paper Eq. 3), with the joint
  reference points of the estimation window;
* per window, with ``r_p`` the 12 held returns and ``r_I`` the index:
  ``E(r_p) = mean(r_p)``, ``Sharpe = (mean(r_p) - Rr) / std(r_p)``,
  ``TE = std(r_p - r_I)`` and ``Info R = mean(r_p - r_I) / TE`` (std with N-1).

Not in the paper: ``cum`` is the cumulative return ``prod(1 + r_p) - 1`` of the 12
held weeks; in a summary, ``cum`` chains the windows, ``prod(1 + cum_k) - 1``,
which is the growth of 1 invested out of sample and re-allocated every 12 weeks.

Also not in the paper: with ``keep_held=True`` every row stores the 12 held weekly
portfolio returns as ``h0 .. h11``, so TE and Info R can be recomputed later against
any other benchmark (``benchmark_metrics``).

P1-P6 are solved with :mod:`gdt_market.fmincon_ip` (MATLAB's fmincon path from
equal weights, 3000 function evaluations), CVaR and CPT as in ``util_Based.m``; see the
notebook ``komaki_out_of_sample.ipynb``. Only DowJones ships index returns, so
TE and Info R can be recomputed for DowJones only.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import replication as rp

Array = np.ndarray

IN_WEEKS = 52
OUT_WEEKS = 12
STEP = 12
FIRST_START = 52
METRICS = ("te", "info", "sharpe", "e")
WORKBOOK_COLUMNS = ("te", "info", "sharpe", "sortino", "e")  # TE, Info R, Sharpe, Sortino, E(Rout)


def window_starts(
    n_weeks: int,
    first: int = FIRST_START,
    length: int = IN_WEEKS,
    horizon: int = OUT_WEEKS,
    step: int = STEP,
) -> list[int]:
    """Start index of every estimation window that leaves a full holding period."""
    return list(range(first, n_weeks - length - horizon + 1, step))


def window_metrics(held: Array, target: float, index: Array | None = None) -> dict[str, float]:
    """E(r_p), Sharpe, cum, and -- when an index is given -- TE and Info R for one window."""
    out = {
        "e": float(held.mean()),
        "sharpe": float((held.mean() - target) / held.std(ddof=1)),
        "cum": rp.cumulative_return(held),
        "te": np.nan,
        "info": np.nan,
    }
    if index is not None:
        active = held - index
        te = float(active.std(ddof=1))
        out.update(te=te, info=float(active.mean() / te))
    return out


HELD_COLUMNS = tuple(f"h{t}" for t in range(OUT_WEEKS))


def held_columns(held: Array) -> dict[str, float]:
    """The held weekly portfolio returns as ``h0 .. h11`` row entries."""
    return {c: float(v) for c, v in zip(HELD_COLUMNS, held, strict=True)}


def benchmark_metrics(frame: pd.DataFrame, index: Array) -> pd.DataFrame:
    """TE and Info R of every feasible row against ``index`` (weekly returns, all weeks).

    ``frame`` needs ``start`` and the ``h0 .. h11`` columns written with ``keep_held``.
    """
    ok = frame[frame["feasible"].astype(bool)]
    held = ok[list(HELD_COLUMNS)].to_numpy(float)
    bench = np.stack([index[s + IN_WEEKS : s + IN_WEEKS + OUT_WEEKS] for s in ok["start"]])
    active = held - bench
    te = active.std(axis=1, ddof=1)
    return pd.DataFrame({"model": ok["model"].to_numpy(), "window": ok["window"].to_numpy(),
                         "te": te, "info": active.mean(axis=1) / te})


def load_workbook_windows(workbook: Path, dataset: str) -> pd.DataFrame:
    """One row per (window, model) from an out-of-sample workbook sheet."""
    import openpyxl

    book = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
    rows = []
    for k, row in enumerate(list(book[dataset].iter_rows(values_only=True))[2:]):
        if not isinstance(row[0], int | float):
            break
        for m, model in enumerate(rp.MODELS):
            values = row[5 * m : 5 * m + 5]
            metrics = dict(zip(WORKBOOK_COLUMNS, values, strict=True))
            rows.append({"window": k, "model": model, **metrics})
    return pd.DataFrame(rows, columns=["window", "model", *WORKBOOK_COLUMNS])


def ge_solvers(p1_covariance: str = "sample") -> dict[str, Callable[[Array, float], Array]]:
    """P1-P6 (fmincon_ip) plus CVaR and CPT, with the out-of-sample floor ``mu'x >= Rr``.

    ``p1_covariance`` is ``"matlab"`` (MV.m's loop) on the paper's datasets and
    ``"sample"`` on any other data.
    """
    from .fmincon_ip import ge_solvers as fmincon_ge

    solvers = {m: partial(f, relation="ge") for m, f in rp.SOLVERS.items()}
    solvers.update(fmincon_ge(p1_covariance))
    return solvers


def run_out_of_sample(
    returns: Array,
    target: float,
    index: Array | None = None,
    models: tuple[str, ...] = rp.MODELS,
    solvers: dict[str, Callable[[Array, float], Array]] | None = None,
    cache: Path | None = None,
    keep_held: bool = False,
) -> pd.DataFrame:
    """Solve every model in every window; long format, cached to CSV if asked.

    Windows where no long-only portfolio reaches the target are kept with
    ``feasible = False`` and NaN metrics. ``keep_held`` adds the held weekly
    returns ``h0 .. h11`` to every feasible row.
    """
    if cache is not None and Path(cache).exists():
        return pd.read_csv(cache)
    solvers = solvers or ge_solvers()
    rows = []
    for k, start in enumerate(window_starts(returns.shape[0])):
        fit = returns[start : start + IN_WEEKS]
        hold = slice(start + IN_WEEKS, start + IN_WEEKS + OUT_WEEKS)
        for model in models:
            row = {"window": k, "start": start, "model": model}
            try:
                weights = solvers[model](fit, target)
            except rp.InfeasibleTarget:
                rows.append({**row, "feasible": False})
                continue
            bench = None if index is None else index[hold]
            held = returns[hold] @ weights
            rows.append({
                **row,
                "feasible": True,
                "div": float(1.0 / np.sum(weights**2)),
                **window_metrics(held, target, bench),
                **(held_columns(held) if keep_held else {}),
            })
    frame = pd.DataFrame(rows)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    return frame


def summarize(frame: pd.DataFrame, metrics: tuple[str, ...] = METRICS) -> pd.DataFrame:
    """Mean of each metric over the windows, per model (NaN windows skipped).

    ``cum`` is chained over the windows instead of averaged.
    """
    out = frame.groupby("model")[list(metrics)].mean()
    if "cum" in metrics:
        growth = np.log1p(frame["cum"].astype(float)).groupby(frame["model"]).sum(min_count=1)
        out["cum"] = np.expm1(growth)
    return out.loc[[m for m in rp.ALL_MODELS if m in out.index]]
