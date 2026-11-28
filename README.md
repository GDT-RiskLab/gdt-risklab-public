# GDT RiskLab

Portfolio selection with Geometric Dispersion Theory (GDT), compared with mean-variance,
MAD, two-sided coherent risk, CVaR and Cumulative Prospect Theory (CPT) on ten years of
weekly returns for 45 large US stocks.

CWRU ECSE 398/399, Team 19: Weikang Sun, Lottie Li, Cilla Nee. Faculty advisor:
Professor Behnam Malakooti.

## What is here

| Path | Contents |
| --- | --- |
| `src/gdt_market/fmincon_ip.py` | Interior-point solver for P1-P6 (M-V, MAD, two-sided, RA-GDT, RP-GDT, asymmetric GDT) that follows MATLAB `fmincon`'s default run |
| `src/gdt_market/cpt.py` | CPT portfolios, solved by SQP from equal weights |
| `src/gdt_market/cvar.py` | Minimum CVaR 95 % as a linear program (`scipy.optimize.linprog`) |
| `src/gdt_market/util_based.py`, `sharpe_ratio.py` | Utility-form models (EUT/CARA, GDT, CPT, CVaR) and max-ratio models |
| `src/gdt_market/rolling_oos.py` | Rolling out-of-sample comparison: RA-GDT vs 1/N, M-V with Ledoit-Wolf, CARA, CVaR and CPT, with a 5 % holding cap |
| `src/gdt_market/replication.py`, `out_of_sample.py` | 50-target in-sample frontier and the 52/12-week out-of-sample protocol |
| `src/gdt_market/allocation.py` | Mixed GDT allocation used by the app |
| `experiments/` | `run_our_data.py`, `run_extra_models.py` (CVaR and CPT), `run_rolling_oos.py`, `fetch_indices.py`, `build_ui_snapshot.py` |
| `notebooks/our_data.ipynb` | Weekly returns, in-sample frontiers, out-of-sample tables and figures, comparison with the indices, rolling growth-of-1 figure |
| `app/dreas_app.py` | Streamlit interface |
| `data/raw/` | Daily price history from Nasdaq.com, Sept 2016 to Sept 2026 (47 stocks; Corteva and Palantir are dropped for short history, leaving 45) |
| `data/processed/` | Weekly Dow Jones, Nasdaq-100 and S&P 500 closes (FRED / Yahoo Finance) and the app snapshot |
| `results/` | Summary tables of the in-sample, out-of-sample and rolling runs |

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments,ui]"
```

## Run

```bash
python experiments/run_our_data.py       # in-sample and 52/12 out-of-sample, writes results/our_data/
python experiments/run_extra_models.py   # CVaR and CPT on the same grid and windows
python experiments/run_our_data.py       # again, to add CVaR and CPT to the summaries
python experiments/run_rolling_oos.py    # rolling comparison, writes results/our_data_rolling/
jupyter notebook notebooks/our_data.ipynb
streamlit run app/dreas_app.py
pytest
ruff check .
```

`run_rolling_oos.py` reads `results/our_data/weekly_returns.csv`, so run `run_our_data.py`
first. The app runs from `data/processed/ui_snapshot_public.npz`; rebuild it with
`python experiments/build_ui_snapshot.py --public`.

## Notes

Weekly returns are Friday-to-Friday closes. P1-P6 are where the `fmincon`-style run stops
(3000 function evaluations from equal weights), not exact optima. Index returns are price
returns without dividends. No method is claimed to be best in every setting; see the
notebook and the summary tables for the numbers.
