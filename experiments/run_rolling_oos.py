"""Rolling out-of-sample comparison on our own data (``gdt_market.rolling_oos``).

RA-GDT models against 1/N, mean-variance (sample and Ledoit-Wolf covariance), CARA
expected utility, CVaR and CPT, on ``results/our_data/weekly_returns.csv`` (written by
``experiments/run_our_data.py``). No return target; ``x >= 0``, ``sum x = 1``, and each
run is done twice: without a holding cap and with ``x_i <= 5 %``.

* ``main``: all ten years. Weights are estimated on the last 260 weeks (5 years) and
  held 12 weeks, from week 261 to the end, so the last 5 years are out of sample.
* ``robust5y``: only the last 5 years of data. 130 weeks (2.5 years) of estimation,
  the last 2.5 years out of sample, same 12-week holding period.

Written to ``results/our_data_rolling/``: ``summary_{run}.csv`` (one row per cap and
model), ``weekly_{run}.csv`` (out-of-sample weekly returns, gross and net of costs),
``rebalances_{run}.csv`` and ``weights_{run}.csv``. Existing summaries are kept; delete
one to recompute it. The paper-replication results are not touched.

    python experiments/run_rolling_oos.py [--workers 8] [--hold 12] [--cost-bps 10]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdt_market import rolling_oos as ro  # noqa: E402

RETURNS = ROOT / "results" / "our_data" / "weekly_returns.csv"
OUT = ROOT / "results" / "our_data_rolling"
CAPS = {"none": 1.0, "5%": 0.05}
# run -> (weeks of data used, counted from the end; None = all), estimation weeks
RUNS = {"main": (None, 260), "robust5y": (261, 130)}


def job(task):
    returns, window, hold, cap, model, cost = task
    warnings.filterwarnings("ignore")
    return ro.backtest(returns, window, hold, cap, (model,), cost)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hold", type=int, default=12, help="weeks between rebalances")
    parser.add_argument("--cost-bps", type=float, default=ro.COST * 1e4)
    args = parser.parse_args()
    cost = args.cost_bps / 1e4

    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(RETURNS, index_col=0, parse_dates=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for run, (last, window) in RUNS.items():
            path = OUT / f"summary_{run}.csv"
            if path.exists():
                print(f"{run}: kept {path.relative_to(ROOT)}")
                continue
            data = frame if last is None else frame.iloc[-last:]
            returns, dates = data.to_numpy(), data.index
            tasks = [(returns, window, args.hold, cap, model, cost)
                     for cap in CAPS.values() for model in ro.MODELS]
            keys = [(name, model) for name in CAPS for model in ro.MODELS]
            parts: dict[str, list] = {"weekly": [], "rebalances": [], "weights": []}
            tables = []
            results = list(pool.map(job, tasks))
            for name in CAPS:
                done = [r for (c, _), r in zip(keys, results, strict=True) if c == name]
                result = {k: pd.concat([r[k] for r in done], ignore_index=True) for k in parts}
                tables.append(ro.metrics(result).reset_index().assign(cap=name))
                for k in parts:
                    out = result[k].assign(cap=name)
                    out.insert(2, "date", dates[out["week"]].strftime("%Y-%m-%d"))
                    parts[k].append(out)
            for k, frames in parts.items():
                out = pd.concat(frames, ignore_index=True)
                if k == "weights":
                    out = out.rename(columns={f"x{i}": c for i, c in enumerate(data.columns)})
                out.to_csv(OUT / f"{k}_{run}.csv", index=False, float_format="%.10g")
            summary = pd.concat(tables, ignore_index=True).set_index(["cap", "model"])
            summary.to_csv(path, float_format="%.10g")
            oos = dates[window:]
            print(f"\n{run}: {len(dates)} weeks x {returns.shape[1]} assets, estimation "
                  f"{window} weeks, out of sample {oos[0].date()} .. {oos[-1].date()} "
                  f"({len(oos)} weeks), hold {args.hold}, cost {args.cost_bps:g} bps")
            show = summary[["ann_return", "ann_sharpe", "cvar95", "ce_cara", "cum", "turnover",
                            "cost_total", "net_cum", "net_ann_sharpe", "n_eff"]]
            print(show.round(4).to_string())


if __name__ == "__main__":
    main()
