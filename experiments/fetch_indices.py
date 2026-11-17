"""Cache the weekly closes of the benchmark indices the operator interface plots.

The walk-forward backtest in ``app/dreas_app.py`` and the out-of-sample experiment on
our data (``experiments/run_our_data.py``) are compared with the Dow Jones Industrial
Average, the Nasdaq-100 and the S&P 500. Daily closes live in
``data/raw/index/<NAME>.csv`` in the FRED layout (``observation_date,<NAME>``):

* ``NASDAQ100.csv`` is the FRED series the report already uses for TE and Info R;
* ``DJIA.csv`` (Yahoo ``^DJI``) and ``SP500.csv`` (Yahoo ``^GSPC``) are downloaded
  here when they are missing, or always with ``--refresh``.

They are resampled to the same Friday weeks as the stocks and written to
``data/processed/index_weekly_closes.csv``, the small file the interface reads.

    python experiments/fetch_indices.py
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "index"
OUT = ROOT / "data" / "processed" / "index_weekly_closes.csv"
YAHOO = {"DJIA": "%5EDJI", "SP500": "%5EGSPC"}  # file stem -> Yahoo symbol
INDICES = ("DJIA", "NASDAQ100", "SP500")
START = "2016-09-01"  # first day of NASDAQ100.csv
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={a}&period2={b}&interval=1d"


def download(symbol: str) -> pd.Series:
    """Daily closes of a Yahoo symbol from ``START`` to today."""
    a = int(pd.Timestamp(START, tz="UTC").timestamp())
    b = int(pd.Timestamp.now(tz="UTC").timestamp())
    request = urllib.request.Request(URL.format(symbol=symbol, a=a, b=b),
                                     headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.load(response)["chart"]["result"][0]
    days = (pd.to_datetime(result["timestamp"], unit="s", utc=True)
            .tz_convert(result["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    return pd.Series(result["indicators"]["quote"][0]["close"], index=days).dropna()


def weekly_closes(raw_dir: Path = RAW) -> pd.DataFrame:
    """Last close of each Friday-ending week, one column per index."""
    columns = {}
    for name in INDICES:
        daily = pd.read_csv(raw_dir / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        columns[name] = daily.dropna().resample("W-FRI").last()
    frame = pd.DataFrame(columns).dropna()
    frame.index.name = "week"
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    for name, symbol in YAHOO.items():
        path = RAW / f"{name}.csv"
        if args.refresh or not path.exists():
            close = download(symbol).rename(name).rename_axis("observation_date")
            close.to_csv(path, float_format="%.3f")
            print(f"downloaded {path.relative_to(ROOT)}: {len(close)} days")

    frame = weekly_closes()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, float_format="%.3f", date_format="%Y-%m-%d")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frame)} weeks, "
          f"{frame.index[0].date()} .. {frame.index[-1].date()}")


if __name__ == "__main__":
    main()
