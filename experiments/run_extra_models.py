"""Add CVaR and CPT to the cached experiments on our data, in parallel.

Writes, next to the P1-P6 caches of ``run_our_data.py`` and in the same long format:

* ``results/our_data/in_sample_grid_extra.csv``  in-sample, 50 targets, ``mu'x = Rr``;
* ``results/our_data/oos_Rr{r}_extra.csv``       out-of-sample, ``mu'x >= Rr``, with the 12
  held weekly returns ``h0 .. h11`` so ``run_our_data.py`` can add the S&P 500 and Dow Jones.

``run_our_data.py`` and ``notebooks/our_data.ipynb`` add these rows to P1-P6. Run
``run_our_data.py`` first (it writes the weekly returns), then this script, then
``run_our_data.py`` again to rebuild the summaries with CVaR and CPT. Existing files are
kept; delete one to recompute it.

CVaR 95 % is a linear program, solved exactly. CPT (Tversky-Kahneman parameters) is one
SQP run from equal weights, stopped at ``fmincon``'s default budget (see ``cpt.py``).

    python experiments/run_extra_models.py [--workers 8]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdt_market import out_of_sample as oos  # noqa: E402
from gdt_market import replication as rp  # noqa: E402

OURS = ROOT / "results" / "our_data"
TARGETS = {"0.2": 0.002, "0.3": 0.003}
MODELS = rp.EXTRA_MODELS


def in_sample_job(returns: np.ndarray, i: int, b0: float, model: str) -> dict:
    weights = rp.SOLVERS[model](returns, b0)
    return {"model": model, "i": i, "target": b0, **rp.portfolio_stats(returns, weights)}


def oos_job(returns, index, target, k, start, model) -> dict:
    fit = returns[start : start + oos.IN_WEEKS]
    hold = slice(start + oos.IN_WEEKS, start + oos.IN_WEEKS + oos.OUT_WEEKS)
    row = {"window": k, "start": start, "model": model}
    try:
        weights = rp.SOLVERS[model](fit, target, relation="ge")
    except rp.InfeasibleTarget:
        return {**row, "feasible": False}
    held = returns[hold] @ weights
    return {**row, "feasible": True, "div": float(1.0 / np.sum(weights**2)),
            **oos.window_metrics(held, target, index[hold]), **oos.held_columns(held)}


def call(item):
    fn, args = item
    return fn(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    returns = pd.read_csv(OURS / "weekly_returns.csv", index_col=0).to_numpy()
    # TE / Info R in the cache are against the Nasdaq-100; the held returns h0..h11
    # let run_our_data.py add the S&P 500 and Dow Jones
    index = pd.read_csv(OURS / "weekly_index_returns.csv", index_col=0)["NASDAQ100"].to_numpy()

    jobs = []
    path = OURS / "in_sample_grid_extra.csv"
    if not path.exists():
        jobs.append((path, ["i", "model"],
                     [(in_sample_job, (returns, i, b0, m))
                      for i, b0 in enumerate(rp.target_grid(returns)) for m in MODELS]))
    for r, target in TARGETS.items():
        path = OURS / f"oos_Rr{r}_extra.csv"
        if not path.exists():
            jobs.append((path, ["window", "model"],
                         [(oos_job, (returns, index, target, k, s, m))
                          for k, s in enumerate(oos.window_starts(returns.shape[0]))
                          for m in MODELS]))
    print(f"{sum(len(t) for _, _, t in jobs)} problems in {len(jobs)} files")
    with ProcessPoolExecutor(args.workers) as pool:
        for path, keys, tasks in jobs:
            frame = pd.DataFrame(pool.map(call, tasks)).sort_values(keys, kind="stable")
            frame.to_csv(path, index=False)
            print("wrote", path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
