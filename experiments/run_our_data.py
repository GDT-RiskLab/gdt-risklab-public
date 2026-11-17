"""Run the Komaki in-sample and out-of-sample experiments on our own Nasdaq CSVs.

Daily closes from ``data/raw/*Historical.csv`` are resampled to weekly closes
(last close of each Friday-ending week), turned into weekly simple returns, and
fed to the same P1-P6 models and protocols used for the Bruni datasets:

* in-sample: 50 targets from min to max asset mean, ``mu'x = Rr``;
* out-of-sample: estimate 52 weeks, hold 12, step 12, first window at week 53,
  ``mu'x >= Rr`` with Rr = 0.2 % and 0.3 %.

CVaR and CPT (``*_extra.csv``) come from ``experiments/run_extra_models.py``; when
those files exist they are added to the summaries.

Assets whose history does not cover the common range are dropped, and the last
week is dropped when it is incomplete.

Benchmarks: the Nasdaq-100, S&P 500 and Dow Jones weekly closes in
``data/processed/index_weekly_closes.csv`` (``experiments/fetch_indices.py``), on the
same Friday weeks. ``te`` / ``info`` in ``oos_summary_Rr*.csv`` are against the
Nasdaq-100. The out-of-sample caches keep the 12 held weekly returns of every window
(``h0 .. h11``), so ``oos_benchmarks_Rr*.csv`` adds, for each index, TE, Info R and the
share of windows in which the portfolio's 12-week return beat the index (``hit``), plus a
row per index with its own E(r), Sharpe and chained cumulative return over the same weeks.

The solver follows the MATLAB ``fmincon`` path of the professor's code
(``gdt_market.fmincon_ip``: interior point from equal weights, stops at 3000 function
evaluations), so the portfolios are the ones his code would return, not certified optima.
P1 uses the ordinary covariance, not ``MV.m``'s loop (which zeroes the first asset's
covariances).

The figures are drawn by ``notebooks/our_data.ipynb`` from the same cache files.

    python experiments/run_our_data.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdt_market import fmincon_ip  # noqa: E402
from gdt_market import out_of_sample as oos  # noqa: E402
from gdt_market import replication as rp  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "our_data"
INDEX_CLOSES = ROOT / "data" / "processed" / "index_weekly_closes.csv"
TARGETS = {"0.2": 0.002, "0.3": 0.003}
# column of index_weekly_closes.csv -> display name; the first is the TE / Info R benchmark
INDICES = {"NASDAQ100": "Nasdaq-100", "SP500": "S&P 500", "DJIA": "Dow Jones"}


def load_closes(raw_dir: Path) -> pd.DataFrame:
    """Daily closes, one column per asset, chronological."""
    series = {}
    for path in sorted(raw_dir.glob("*Historical.csv")):
        frame = pd.read_csv(path)
        dates = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
        close = frame["Close/Last"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
        series[path.stem.removesuffix("Historical")] = pd.Series(close.to_numpy(), index=dates)
    return pd.DataFrame(series).sort_index()


def weekly_returns(daily: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Weekly simple returns over the range every kept asset covers fully."""
    starts = daily.apply(pd.Series.first_valid_index)
    common_start = starts.min()
    short = sorted(starts[starts > common_start].index)
    daily = daily.drop(columns=short)

    weekly = daily.resample("W-FRI").last()
    last_day = daily.index.max()
    if last_day.weekday() < 4:  # last week stops before Friday
        weekly = weekly.iloc[:-1]
    returns = weekly.pct_change().iloc[1:]
    if returns.isna().any().any():
        raise ValueError("missing weekly closes inside the common range")
    return returns, short


def index_returns(path: Path, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekly simple returns of the benchmark indices, on the same Friday weeks."""
    closes = pd.read_csv(path, index_col=0, parse_dates=True)[list(INDICES)]
    weekly = closes.pct_change().reindex(weeks)
    if weekly.isna().any().any():
        raise ValueError(f"{path.name}: no close for some weeks; run experiments/fetch_indices.py")
    weekly.index.name = weeks.name
    return weekly


def benchmark_table(frame: pd.DataFrame, index: pd.DataFrame, target: float) -> pd.DataFrame:
    """Per model and per index: TE, Info R and hit rate; plus one row per index.

    The index rows hold the index's own E(r), Sharpe (same Rr) and chained cumulative
    return over the held weeks of the same windows, so they line up with the models.
    """
    ok = frame[frame["feasible"].astype(bool)]
    starts = ok.drop_duplicates("window")["start"]
    out = oos.summarize(ok, ("e", "sharpe", "cum"))
    for key in INDICES:
        bench = index[key].to_numpy()
        m = oos.benchmark_metrics(ok, bench).groupby("model")[["te", "info"]].mean()
        held = {s: bench[s + oos.IN_WEEKS : s + oos.IN_WEEKS + oos.OUT_WEEKS] for s in starts}
        bench_cum = ok["start"].map(lambda s, h=held: float(np.prod(1 + h[s]) - 1))
        hit = (ok["cum"] > bench_cum).groupby(ok["model"]).mean()
        out[f"te_{key}"], out[f"info_{key}"], out[f"hit_{key}"] = m["te"], m["info"], hit
    out.index = [label(m) for m in out.index]
    rows = []
    for key, name in INDICES.items():
        held = [index[key].to_numpy()[s + oos.IN_WEEKS : s + oos.IN_WEEKS + oos.OUT_WEEKS]
                for s in starts]
        metrics = [oos.window_metrics(h, target) for h in held]
        rows.append(pd.Series({
            "e": np.mean([w["e"] for w in metrics]),
            "sharpe": np.mean([w["sharpe"] for w in metrics]),
            "cum": float(np.expm1(sum(np.log1p(w["cum"]) for w in metrics))),
        }, name=name))
    return pd.concat([out, pd.DataFrame(rows)])


def label(model: str) -> str:
    return f"{model} {rp.MODEL_NAMES[model]}" if model in rp.MODELS else model


def with_extra(frame: pd.DataFrame, extra: Path) -> pd.DataFrame:
    """Append the cached CVaR/CPT rows, if they have been computed."""
    return pd.concat([frame, pd.read_csv(extra)], ignore_index=True) if extra.exists() else frame


def main() -> None:
    # ordinary covariance for P1: MV.m's loop would make our first asset look riskless
    in_solvers = fmincon_ip.solvers("sample")
    oos_solvers = fmincon_ip.ge_solvers("sample")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    OUT.mkdir(parents=True, exist_ok=True)
    weekly, dropped = weekly_returns(load_closes(RAW))
    weekly.to_csv(OUT / "weekly_returns.csv", float_format="%.10g")
    returns = weekly.to_numpy()
    print(f"weeks {weekly.index[0].date()} .. {weekly.index[-1].date()}: "
          f"{returns.shape[0]} weeks x {returns.shape[1]} assets; dropped {dropped}")

    grid = with_extra(rp.run_in_sample(returns, solvers=in_solvers,
                                       cache=OUT / "in_sample_grid.csv"),
                      OUT / "in_sample_grid_extra.csv")
    ins = rp.summarize(grid)
    ins.index = [label(m) for m in ins.index]
    ins.to_csv(OUT / "in_sample_summary.csv")
    print("\nIn-sample (means over 50 targets)")
    print(ins.round(4).to_string())

    index = index_returns(INDEX_CLOSES, weekly.index)
    index.to_csv(OUT / "weekly_index_returns.csv", float_format="%.10g")
    bench = index["NASDAQ100"].to_numpy()
    n_windows = len(oos.window_starts(returns.shape[0]))
    for r, target in TARGETS.items():
        frame = with_extra(oos.run_out_of_sample(returns, target, bench, solvers=oos_solvers,
                                                 cache=OUT / f"oos_Rr{r}.csv",
                                                 keep_held=True),
                           OUT / f"oos_Rr{r}_extra.csv")
        if not set(oos.HELD_COLUMNS) <= set(frame.columns):
            raise ValueError(f"oos_Rr{r} caches predate the held returns; delete them to re-solve")
        ok = frame[frame["feasible"]]
        table = oos.summarize(ok, ("e", "sharpe", "te", "info", "div", "cum"))
        table["windows"] = ok.groupby("model").size()
        table.index = [label(m) for m in table.index]
        table.to_csv(OUT / f"oos_summary_Rr{r}.csv")
        print(f"\nOut-of-sample, Rr = {r}% ({n_windows} windows; infeasible ones skipped)")
        print(table.round(4).to_string())
        versus = benchmark_table(frame, index, target)
        versus.to_csv(OUT / f"oos_benchmarks_Rr{r}.csv")
        print(f"\nAgainst the indices, Rr = {r}%")
        print(versus.round(4).to_string())


if __name__ == "__main__":
    main()
