"""Build the cached snapshot the operator interface (``app/dreas_app.py``) runs from.

This is the full recalculation path. It reads the raw data once and writes
``data/processed/ui_snapshot.npz``, after which the interface needs no network,
no raw files and no solver for the sliders:

* our data: weekly returns of the 45 stocks (same weekly conversion as
  ``run_our_data.py``) and the last daily close of each stock;
* the five Bruni datasets, when ``../PortfolioData`` exists (risk-state pages only);
* the Mixed GDT allocation (``allocation.solve_mixed``) on our data for every
  z in {-1.0, -0.9, ..., 0} and zX in {0, 0.1, ..., 1}, for each estimation
  window, position cap and return target below. The sliders look these up
  (interactive path). Target "none" is the plain utility; the others fix
  ``mu'w`` at 25 / 50 / 75 % of the range the capped portfolio can reach.

    python experiments/build_ui_snapshot.py            # about 15 min
    python experiments/build_ui_snapshot.py --quick    # coarse 0.25 grid, under a minute
    python experiments/build_ui_snapshot.py --public   # our 45 stocks only, for deployment

``--public`` skips the Bruni workbooks (supplied material, not ours to publish) and
writes ``ui_snapshot_public.npz``, the only snapshot that is committed. The interface
uses it when the full ``ui_snapshot.npz`` is absent. ``--public --from-full`` makes it
from an existing full snapshot by dropping the ``paper_*`` arrays (every other array
depends on our data only), so the 15-minute grid is not solved again.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_our_data import RAW, load_closes, weekly_returns  # noqa: E402

from gdt_market import allocation as al  # noqa: E402
from gdt_market import replication as rp  # noqa: E402

OUT = ROOT / "data" / "processed" / "ui_snapshot.npz"
OUT_PUBLIC = OUT.with_name("ui_snapshot_public.npz")
PAPER_DATA = ROOT.parent / "PortfolioData"
WINDOWS = (52, 260)  # last year, last five years of weeks
CAPS = (0.1, 0.2, 0.3)
TARGET_LEVELS = (np.nan, 0.25, 0.5, 0.75)  # nan: no return target


def reachable(mu: np.ndarray, cap: float) -> tuple[float, float]:
    """Lowest and highest mean return a capped long-only portfolio can reach."""
    def fill(order: np.ndarray) -> float:
        w = np.zeros_like(mu)
        left = 1.0
        for j in order:
            w[j] = min(cap, left)
            left -= w[j]
        return float(mu @ w)

    return fill(np.argsort(mu)), fill(np.argsort(-mu))


def _solve(args: tuple) -> tuple:
    returns, z, z_x, cap, target, key = args
    warnings.filterwarnings("ignore")
    return key, al.solve_mixed(returns, z, z_x, cap, None if np.isnan(target) else target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="0.25 grid instead of 0.1")
    parser.add_argument("--public", action="store_true",
                        help="our data only, written to ui_snapshot_public.npz")
    parser.add_argument("--from-full", action="store_true",
                        help="with --public: strip the paper arrays from ui_snapshot.npz")
    args = parser.parse_args()
    if args.from_full:
        if not args.public:
            parser.error("--from-full needs --public")
        with np.load(OUT) as full:
            snap = {k: full[k] for k in full.files if not k.startswith("paper_")}
        snap["paper_datasets"] = np.array([], dtype=str)
        np.savez_compressed(OUT_PUBLIC, **snap)
        print(f"wrote {OUT_PUBLIC.relative_to(ROOT)} from {OUT.relative_to(ROOT)}")
        return
    step = 0.25 if args.quick else 0.1
    z_grid = np.round(np.arange(-1, 1e-9, step), 2)
    zx_grid = np.round(np.arange(0, 1 + 1e-9, step), 2)

    daily = load_closes(RAW)
    weekly, dropped = weekly_returns(daily)
    tickers = list(weekly.columns)
    returns = weekly.to_numpy()
    last = daily[tickers].ffill().iloc[-1]
    print(f"our data: {returns.shape[0]} weeks x {len(tickers)} stocks (dropped {dropped})")

    snap: dict[str, np.ndarray] = {
        "tickers": np.array(tickers, dtype=str),
        "weeks": np.array(weekly.index.strftime("%Y-%m-%d"), dtype=str),
        "returns": returns,
        "last_price": last.to_numpy(float),
        "price_date": np.array(daily.index.max().strftime("%Y-%m-%d")),
        "z_grid": z_grid,
        "zx_grid": zx_grid,
        "windows": np.array(WINDOWS),
        "caps": np.array(CAPS),
        "target_levels": np.array(TARGET_LEVELS),
    }

    paper = []
    for name in () if args.public else rp.DATASETS:
        if (PAPER_DATA / f"{name}.xlsx").exists():
            snap[f"paper_{name}"] = rp.load_returns(PAPER_DATA, name)
            paper.append(name)
    snap["paper_datasets"] = np.array(paper, dtype=str)
    print(f"paper datasets: {paper or 'none found'}")

    targets = np.full((len(WINDOWS), len(CAPS), len(TARGET_LEVELS)), np.nan)
    for a, win in enumerate(WINDOWS):
        for b, cap in enumerate(CAPS):
            lo, hi = reachable(returns[-win:].mean(axis=0), cap)
            targets[a, b] = [lo + q * (hi - lo) for q in TARGET_LEVELS]
    snap["targets"] = targets

    jobs = [
        (returns[-win:], float(z), float(zx), cap, targets[a, b, c], (a, b, c, i, j))
        for a, win in enumerate(WINDOWS)
        for b, cap in enumerate(CAPS)
        for c in range(len(TARGET_LEVELS))
        for i, z in enumerate(z_grid)
        for j, zx in enumerate(zx_grid)
    ]
    shape = (len(WINDOWS), len(CAPS), len(TARGET_LEVELS), len(z_grid), len(zx_grid))
    weights = np.zeros((*shape, len(tickers)))
    start = time.time()
    with ProcessPoolExecutor() as pool:
        for k, (key, w) in enumerate(pool.map(_solve, jobs, chunksize=4), 1):
            weights[key] = w
            if k % 250 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} allocations, {time.time() - start:.0f} s")
    snap["weights"] = weights

    out = OUT_PUBLIC if args.public else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **snap)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
