"""Operator interface for the directional risk estimation and allocation system.

The core flow is: enter a target return, pick a model, get the portfolio. Around
it sit a side-by-side model comparison, a walk-forward backtest, the GD/XD risk
states and the z/zX risk-preference panel.

Runs offline from the cached snapshot built by ``experiments/build_ui_snapshot.py``.
Target-return portfolios are solved on demand (and cached); the z/zX sliders only
look up a precomputed grid, so that panel refreshes within the 500 ms the Project
Definition asks for.

    python experiments/build_ui_snapshot.py   # once, or after the data changes
    python experiments/fetch_indices.py       # once: benchmark indices for the backtest
    streamlit run app/dreas_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdt_market import allocation as al  # noqa: E402
from gdt_market import cpt, fmincon_ip  # noqa: E402
from gdt_market import replication as rp  # noqa: E402
from gdt_market.cvar import empirical_cvar  # noqa: E402

# The full snapshot also holds the five Bruni workbooks, which stay local. A deployed copy
# ships only ``ui_snapshot_public.npz`` (our 45 stocks), built with ``--public``.
SNAPSHOT = ROOT / "data" / "processed" / "ui_snapshot.npz"
if not SNAPSHOT.exists():
    SNAPSHOT = SNAPSHOT.with_name("ui_snapshot_public.npz")
INDEX_CLOSES = ROOT / "data" / "processed" / "index_weekly_closes.csv"
RESULTS = ROOT / "results"
OUR = "Our data (45 stocks)"
ROLL = 52
HOLD = 12  # weeks a backtest portfolio is held before it is re-estimated
BLUE, ORANGE, GREY = "#1f4e79", "#d9822b", "#8a94a3"
MODEL_COLORS = ["#1f4e79", "#4f8fc0", "#8a94a3", "#2a9d8f", "#d9822b", "#7b5ea7", "#c0392b",
                "#b8860b"]
# P1-P6 plus the team's models, shown as P7 (CPT) and P8 (CVaR). Display only: the
# solver still receives "CPT" / "CVaR".
MODELS = (*rp.MODELS, "CPT", "CVaR")
# Backtest benchmarks: column of ``index_weekly_closes.csv`` -> (display name, colour).
INDICES = {"DJIA": ("Dow Jones", "#111111"), "NASDAQ100": ("Nasdaq-100", "#e6399b"),
           "SP500": ("S&P 500", "#6b8e23")}
EQUAL = "Equal weight 1/N"
UI_NUMBER = {"CPT": "P7", "CVaR": "P8"}
# Rolling out-of-sample comparison, written by ``experiments/run_rolling_oos.py``:
# run -> name, model in the file -> name, column -> (name, number format).
ROLLING = RESULTS / "our_data_rolling"
ROLLING_RUNS = {"main": "Main (10 years, 260-week estimation)",
                "robust5y": "Robust 5y (last 5 years, 130-week estimation)"}
ROLLING_MODELS = {"EW": "1/N", "MV_LW": "MV Ledoit-Wolf", "CARA": "CARA", "CVaR": "CVaR",
                  "CPT": "CPT", "RDT1": "RDT-1", "RDT_Fixed": "RDT_Fixed",
                  "ARDT_Fixed": "ARDT_Fixed", "RDX_Fixed": "RDX_Fixed"}
ROLLING_METRICS = {"ann_return": ("Return / yr", ".1%"), "ann_sharpe": ("Sharpe (yr)", ".2f"),
                   "cvar95": ("CVaR 95% / wk", ".2%"),
                   "net_cum": ("Net cumulative return", ".1%"),
                   "turnover": ("Turnover / rebalance", ".1%"),
                   "ce_cara": ("Certainty equivalent / wk", ".3%")}
ROLLING_NOTE = {
    "main": "weights are estimated on the last 260 weeks (5 years) and held 12 weeks, from "
            "week 261 to the end, so the last 5 years are out of sample",
    "robust5y": "only the last 5 years of data: 130 weeks (2.5 years) of estimation, the last "
                "2.5 years out of sample, same 12-week holding period",
}

st.set_page_config(page_title="GDT Portfolio Console", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1280px;}
      h1 {font-size: 1.7rem !important; margin-bottom: 0;}
      h3 {font-size: 1.1rem !important; margin-top: 1.2rem;}
      [data-testid="stMetric"] {background: #f5f7fa; border: 1px solid #e3e8ef;
        border-radius: 10px; padding: 12px 14px;}
      [data-testid="stMetricLabel"] p {font-size: 0.8rem; color: #5b6573;}
      [data-testid="stMetricValue"] {font-size: 1.45rem;}
      [data-testid="stSidebar"] {background: #f5f7fa;}
    </style>
    """,
    unsafe_allow_html=True,
)


def label(model: str) -> str:
    return f"{UI_NUMBER.get(model, model)} · {rp.MODEL_NAMES[model]}"


def annual(weekly: float) -> float:
    return (1 + weekly) ** 52 - 1


# ---------------------------------------------------------------- data and solvers
@st.cache_resource
def load_snapshot() -> dict[str, np.ndarray]:
    with np.load(SNAPSHOT) as f:
        return {k: f[k] for k in f.files}


@st.cache_data
def dataset(name: str) -> pd.DataFrame:
    """Weekly returns as a frame: dates and tickers for our data, numbers for the paper's."""
    s = load_snapshot()
    if name == OUR:
        return pd.DataFrame(s["returns"], index=pd.to_datetime(s["weeks"]), columns=s["tickers"])
    r = s[f"paper_{name}"]
    return pd.DataFrame(r, columns=[f"Asset {j + 1}" for j in range(r.shape[1])])


@st.cache_data
def rolling(name: str, window: int) -> dict[str, np.ndarray]:
    return al.rolling_states(dataset(name).to_numpy(), window)


@st.cache_data
def index_returns() -> pd.DataFrame | None:
    """Weekly simple returns of the benchmark indices on the snapshot's Friday weeks.

    ``None`` when ``experiments/fetch_indices.py`` has not been run yet.
    """
    if not INDEX_CLOSES.exists():
        return None
    closes = pd.read_csv(INDEX_CLOSES, index_col=0, parse_dates=True)
    weekly = closes.pct_change().reindex(pd.to_datetime(load_snapshot()["weeks"]))
    return weekly[[k for k in INDICES if k in weekly]]


def benchmarks(window: int, with_equal: bool) -> tuple[dict[str, np.ndarray], list[str]]:
    """Benchmark weekly returns over the backtest weeks, and the colour of each line."""
    out, colors = {}, []
    index = index_returns()
    if index is not None:
        for key, (name, color) in INDICES.items():
            held = index[key].to_numpy()[window:] if key in index else np.array([np.nan])
            if np.isfinite(held).all():
                out[name] = held
                colors.append(color)
    if with_equal or not out:
        out[EQUAL] = load_snapshot()["returns"][window:].mean(axis=1)
        colors.append(GREY)
    return out, colors


def benchmark_note(shown: dict[str, np.ndarray]) -> str:
    if len(shown) == (EQUAL in shown):
        return ("Index benchmarks are not cached; run `python experiments/fetch_indices.py` "
                "to add the Dow Jones, Nasdaq-100 and S&P 500.")
    return ("Dashed lines are benchmarks: index price levels (no dividends) at weekly closes "
            "on the same weeks as the backtest.")


def solve(model: str, est: np.ndarray, tau: float) -> np.ndarray:
    """Weights of ``model`` at ``mu'x = tau``. The one place to switch the solver.

    P1-P6 use the fmincon-path solver (``gdt_market.fmincon_ip``) with the sample
    covariance, the same one ``experiments/run_our_data.py`` uses for our data. CVaR and
    CPT follow ``experiments/run_extra_models.py``: CVaR95 is a linear
    program solved exactly, CPT is ``cpt_fixed``'s single SQP run from ``1/n``.
    """
    if model == "CVaR":
        return rp.solve_cvar(est, tau, relation="eq")
    if model == "CPT":
        return cpt.solve_cpt_fmincon(est, tau, relation="eq")
    return fmincon_ip.solve(model, est, tau, relation="eq", covariance="sample")


@st.cache_data(show_spinner="Solving the portfolio...")
def target_weights(model: str, window: int, tau: float) -> np.ndarray:
    """Model ``model`` at the target mean return ``mu'x = tau`` on the last ``window`` weeks."""
    return solve(model, load_snapshot()["returns"][-window:], tau)


@st.cache_data(show_spinner="Running the walk-forward backtest...")
def backtest(model: str, window: int, tau: float) -> tuple[np.ndarray, int, int]:
    """Estimate on ``window`` weeks, hold ``HOLD`` weeks, move on; no look-ahead.

    Returns the held weekly returns from week ``window`` on, the number of
    estimation windows, and how many of them could not reach ``tau`` (there the
    target is moved to the nearest reachable mean return).
    """
    returns = load_snapshot()["returns"]
    held, moved, n = [], 0, 0
    for start in range(window, returns.shape[0], HOLD):
        est = returns[start - window : start]
        mu = est.mean(axis=0)
        span = mu.max() - mu.min()
        t = float(np.clip(tau, mu.min() + 1e-6 * span, mu.max() - 1e-6 * span))
        moved += t != tau
        n += 1
        held.append(returns[start : start + HOLD] @ solve(model, est, t))
    return np.concatenate(held), n, moved


def cvar95(series: np.ndarray) -> float:
    """Mean loss of the worst 5 % of weeks, positive = loss (as in ``rolling_oos``)."""
    return empirical_cvar(-series, 0.95)


def rolling_summary(run: str) -> pd.DataFrame | None:
    """``summary_{run}.csv`` of the rolling comparison; ``None`` when missing or unreadable."""
    try:
        frame = pd.read_csv(ROLLING / f"summary_{run}.csv", dtype={"cap": str})
    except (OSError, ValueError):
        return None
    return frame if {"cap", "model", *ROLLING_METRICS} <= set(frame.columns) else None


def performance(series: np.ndarray) -> dict[str, float]:
    growth = np.cumprod(1 + series)
    return {
        "Total return": growth[-1] - 1,
        "Return / yr": growth[-1] ** (52 / len(series)) - 1,
        "Volatility / yr": series.std(ddof=1) * np.sqrt(52),
        "Sharpe (yr)": series.mean() / series.std(ddof=1) * np.sqrt(52),
        "CVaR 95% / wk": cvar95(series),
        "Max drawdown": float((growth / np.maximum.accumulate(growth) - 1).min()),
    }


def risk_row(est: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """In-window risk measures of the portfolio ``w``."""
    series = est @ w
    state = al.portfolio_state(est, w, -1.0, 0.0)
    growth = np.cumprod(1 + series)
    return {
        "Std / wk": series.std(ddof=1),
        "GD": state.gd,
        "XD": state.xd,
        "Worst week": series.min(),
        "Best week": series.max(),
        "CVaR 95%": cvar95(series),
        "Max drawdown": float((growth / np.maximum.accumulate(growth) - 1).min()),
        "Div": 1 / np.sum(w**2),
        "Holdings": int((w > 1e-4).sum()),
    }


def whole_shares(amount: float, w: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Round down to whole shares, then spend the cash left on the most under-filled stocks."""
    shares = np.floor(amount * w / price)
    held = w > 1e-4
    while True:
        cash = amount - shares @ price
        gap = np.where(held & (price <= cash), amount * w - shares * price, -np.inf)
        j = int(np.argmax(gap))
        if not np.isfinite(gap[j]) or gap[j] <= 0:
            return shares
        shares[j] += 1


def grid_index(s: dict, window: int, cap: float) -> tuple[int, int]:
    a = int(np.flatnonzero(s["windows"] == window)[0])
    b = int(np.flatnonzero(np.isclose(s["caps"], cap))[0])
    return a, b


def line_chart(frame: pd.DataFrame, x: str, y: str, color: str, colors: list[str],
               dashed: tuple[str, ...] = ()) -> alt.Chart:
    order = list(dict.fromkeys(frame[color]))
    dash = alt.condition(alt.FieldOneOfPredicate(field=color, oneOf=list(dashed)),
                         alt.value([5, 4]), alt.value([1, 0]))
    return alt.Chart(frame).mark_line(strokeWidth=2).encode(
        strokeDash=dash,
        x=alt.X(x, title=None),
        y=alt.Y(y, scale=alt.Scale(zero=False)),
        color=alt.Color(color, title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=order, range=colors[: len(order)])),
        tooltip=[x, color, alt.Tooltip(y, format=".3f")],
    ).properties(height=300)


if not SNAPSHOT.exists():
    st.error("No cached snapshot. Run `python experiments/build_ui_snapshot.py` first.")
    st.stop()

snap = load_snapshot()
tickers = snap["tickers"]
returns_all = snap["returns"]
weeks = pd.to_datetime(snap["weeks"])
price = snap["last_price"]
n_weeks = returns_all.shape[0]

# ---------------------------------------------------------------- sidebar: the request
st.sidebar.markdown("## 📈 GDT Portfolio Console")
st.sidebar.caption(f"{len(tickers)} stocks · weekly data {snap['weeks'][0]} to "
                   f"{snap['weeks'][-1]} · prices of {snap['price_date']} · runs offline")
st.sidebar.markdown("### Your request")
per_year = st.sidebar.radio("Target return per", ["year", "week"], horizontal=True) == "year"
if per_year:
    pct = st.sidebar.number_input("Target return (% per year)", value=6.0, step=0.5, format="%.2f")
    tau = (1 + pct / 100) ** (1 / 52) - 1
else:
    pct = st.sidebar.number_input("Target return (% per week)", value=0.2, step=0.05,
                                  format="%.3f")
    tau = pct / 100
amount = st.sidebar.number_input("Amount to invest ($)", min_value=0.0, value=10000.0, step=500.0)
model = st.sidebar.selectbox("Model", list(MODELS), index=3, format_func=label)
window = st.sidebar.selectbox("Estimation window", [52, 260, n_weeks], index=1,
                              format_func=lambda n: f"last {n} weeks")
est = returns_all[-window:]
mu = est.mean(axis=0)
lo, hi = float(mu.min()), float(mu.max())
feasible = lo <= tau <= hi
if per_year:
    st.sidebar.caption(f"= {tau:.4%} per week. Reachable in this window: "
                       f"{annual(lo):.1%} to {annual(hi):.1%} per year.")
else:
    st.sidebar.caption(f"= {annual(tau):.2%} per year. Reachable in this window: "
                       f"{lo:.3%} to {hi:.3%} per week.")
st.sidebar.divider()
st.sidebar.caption("The model finds long-only weights (sum = 1) whose mean weekly return equals "
                   "the target, mu'x = tau, with the least risk as that model measures it. "
                   "Course project output, not investment advice.")

st.title("GDT Portfolio Console")
st.caption("Directional risk estimation and allocation · CWRU ECSE 398 Team 19")
tabs = st.tabs(["Portfolio builder", "Compare models", "Risk explorer", "Risk preference (z, zX)",
                "Research results"])


def need_feasible() -> bool:
    if not feasible:
        st.error("No long-only portfolio of these stocks has this mean return in the chosen "
                 "window. Pick a target inside the reachable range shown in the sidebar.")
    return feasible


# ---------------------------------------------------------------- 1. portfolio builder
with tabs[0]:
    if need_feasible():
        t0 = time.perf_counter()
        w = target_weights(model, int(window), float(tau))
        solve_ms = (time.perf_counter() - t0) * 1000
        risk = risk_row(est, w)
        shares = whole_shares(amount, w, price)
        cost = shares * price

        st.subheader(f"{label(model)} portfolio for {annual(tau):.2%} per year")
        c = st.columns(6)
        c[0].metric("Mean return / wk", f"{est.mean(axis=0) @ w:.3%}")
        c[1].metric("Std / wk", f"{risk['Std / wk']:.3%}")
        c[2].metric("GD (downside)", f"{risk['GD']:.5f}")
        c[3].metric("XD (upside)", f"{risk['XD']:.5f}")
        c[4].metric("Holdings", risk["Holdings"])
        c[5].metric("Invested", f"${cost.sum():,.0f}", f"${amount - cost.sum():,.2f} cash left",
                    delta_color="off")

        plan = pd.DataFrame({
            "stock": tickers, "weight %": w * 100, "target $": amount * w, "price $": price,
            "shares": shares, "cost $": cost,
        }).query("`weight %` > 1e-2").sort_values("weight %", ascending=False)
        left, right = st.columns([5, 6])
        left.altair_chart(
            alt.Chart(plan).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                x=alt.X("weight %", title="weight (%)"),
                y=alt.Y("stock", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                tooltip=["stock", alt.Tooltip("weight %", format=".1f")],
            ).properties(height=max(220, 22 * len(plan))),
            width="stretch",
        )
        right.dataframe(
            plan, hide_index=True, width="stretch",
            height=min(600, 38 + 35 * len(plan)),
            column_config={
                "weight %": st.column_config.NumberColumn(format="%.1f"),
                "target $": st.column_config.NumberColumn(format="$%.2f"),
                "price $": st.column_config.NumberColumn(format="$%.2f"),
                "shares": st.column_config.NumberColumn(format="%.0f"),
                "cost $": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        right.download_button(
            "Download this portfolio (CSV)", plan.to_csv(index=False).encode(),
            file_name=f"portfolio_{model}_{pct:g}pct.csv", mime="text/csv",
        )

        st.subheader("Risk over the estimation window")
        c = st.columns(5)
        c[0].metric("Worst week", f"{risk['Worst week']:.2%}")
        c[1].metric("Best week", f"{risk['Best week']:.2%}")
        c[2].metric("CVaR 95% (loss / wk)", f"{risk['CVaR 95%']:.2%}",
                    help="Mean loss of the worst 5% of weeks in the window.")
        c[3].metric("Max drawdown", f"{risk['Max drawdown']:.2%}")
        c[4].metric("Diversification 1/Σx²", f"{risk['Div']:.2f}")

        st.subheader("Walk-forward backtest")
        if window + HOLD > n_weeks:
            st.info("The backtest needs weeks left after the estimation window; "
                    "choose a shorter window.")
        else:
            series, n_win, moved = backtest(model, int(window), float(tau))
            bench, bench_colors = benchmarks(
                int(window), st.checkbox(f"Also show {EQUAL}", key="equal_builder"))
            runs = {label(model): series, **bench}
            curve = pd.DataFrame({"week": weeks[window:],
                                  **{k: np.cumprod(1 + v) for k, v in runs.items()}}
                                 ).melt("week", var_name="portfolio", value_name="growth of $1")
            st.altair_chart(line_chart(curve, "week", "growth of $1", "portfolio",
                                       [BLUE, *bench_colors], tuple(bench)), width="stretch")
            st.caption(benchmark_note(bench))
            perf = pd.DataFrame({k: performance(v) for k, v in runs.items()}).T
            st.dataframe(perf.style.format({
                "Total return": "{:.1%}", "Return / yr": "{:.1%}", "Volatility / yr": "{:.1%}",
                "Sharpe (yr)": "{:.2f}", "CVaR 95% / wk": "{:.2%}",
                "Max drawdown": "{:.1%}"}), width="stretch")
            note = (f"Every {HOLD} weeks the portfolio is re-estimated on the previous {window} "
                    f"weeks at the same target and held for the next {HOLD}; no future data "
                    f"is used. {n_win} estimation windows. CVaR 95% is the mean loss of the "
                    "worst 5% of held weeks.")
            if moved:
                note += (f" In {moved} of them the target was out of reach and was moved to the "
                         "nearest reachable return.")
            st.caption(note)
        st.caption(f"Solved in {solve_ms:.0f} ms (cached after the first run).")

# ---------------------------------------------------------------- 2. compare models
with tabs[1]:
    if need_feasible():
        st.subheader(f"All {len(MODELS)} models at the same target, {annual(tau):.2%} per year")
        all_w = {m: target_weights(m, int(window), float(tau)) for m in MODELS}
        table = pd.DataFrame({label(m): risk_row(est, v) for m, v in all_w.items()}).T
        st.dataframe(table.style.format({
            "Std / wk": "{:.3%}", "GD": "{:.5f}", "XD": "{:.5f}", "Worst week": "{:.2%}",
            "Best week": "{:.2%}", "CVaR 95%": "{:.2%}", "Max drawdown": "{:.2%}",
            "Div": "{:.2f}", "Holdings": "{:.0f}"}), width="stretch")
        st.caption("CVaR 95% is the mean loss of the worst 5% of weeks in the estimation "
                   "window (positive = loss).")

        st.subheader("Weights side by side")
        wide = pd.DataFrame({label(m): v for m, v in all_w.items()}, index=tickers)
        wide = wide[(wide > 1e-3).any(axis=1)]
        long = wide.reset_index(names="stock").melt("stock", var_name="model", value_name="weight")
        st.altair_chart(
            alt.Chart(long).mark_rect().encode(
                x=alt.X("model", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("stock", title=None, axis=alt.Axis(labelOverlap=False)),
                color=alt.Color("weight", scale=alt.Scale(scheme="blues"),
                                legend=alt.Legend(format=".0%")),
                tooltip=["stock", "model", alt.Tooltip("weight", format=".1%")],
            ).properties(height=max(260, 18 * len(wide))),
            width="stretch",
        )
        st.download_button(
            "Download all weights (CSV)",
            pd.DataFrame({m: v for m, v in all_w.items()}, index=tickers).to_csv().encode(),
            file_name=f"weights_all_models_{pct:g}pct.csv", mime="text/csv",
        )

        st.subheader("Walk-forward backtest, all models")
        if window + HOLD > n_weeks:
            st.info("Choose a shorter estimation window to run the backtest.")
        elif st.toggle(f"Run the backtest for all {len(MODELS)} models", value=True):
            bench, bench_colors = benchmarks(
                int(window), st.checkbox(f"Also show {EQUAL}", key="equal_compare"))
            runs = {label(m): backtest(m, int(window), float(tau))[0] for m in MODELS} | bench
            curve = pd.DataFrame({k: np.cumprod(1 + v) for k, v in runs.items()})
            curve.insert(0, "week", weeks[window:])
            st.altair_chart(
                line_chart(curve.melt("week", var_name="model", value_name="growth of $1"),
                           "week", "growth of $1", "model", [*MODEL_COLORS, *bench_colors],
                           tuple(bench)),
                width="stretch",
            )
            st.caption(benchmark_note(bench))
            st.dataframe(pd.DataFrame({k: performance(v) for k, v in runs.items()}).T.style.format({
                "Total return": "{:.1%}", "Return / yr": "{:.1%}", "Volatility / yr": "{:.1%}",
                "Sharpe (yr)": "{:.2f}", "CVaR 95% / wk": "{:.2%}",
                "Max drawdown": "{:.1%}"}), width="stretch")

    # Read from the result files; it does not depend on the target in the sidebar.
    st.subheader("Rolling out-of-sample comparison")
    c = st.columns([3, 2, 4])
    run = c[0].radio("Sample", list(ROLLING_RUNS), format_func=ROLLING_RUNS.get, key="roll_run")
    summary = rolling_summary(run)
    if summary is None:
        st.info(f"{(ROLLING / f'summary_{run}.csv').relative_to(ROOT)} not found or not "
                "readable; run experiments/run_rolling_oos.py.")
    else:
        roll_cap = c[1].radio("Per-stock cap", list(dict.fromkeys(summary["cap"])),
                              key="roll_cap")
        metric = c[2].radio("Chart metric", list(ROLLING_METRICS), index=1, horizontal=True,
                            format_func=lambda k: ROLLING_METRICS[k][0], key="roll_metric")
        rows = summary[summary["cap"] == roll_cap].set_index("model")
        rows = rows.loc[[m for m in ROLLING_MODELS if m in rows.index], list(ROLLING_METRICS)]
        rows = rows.rename(index=ROLLING_MODELS,
                           columns={k: name for k, (name, _) in ROLLING_METRICS.items()})
        name, fmt = ROLLING_METRICS[metric]
        left, right = st.columns([2, 3])
        left.altair_chart(
            alt.Chart(rows.reset_index()).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                y=alt.Y("model", sort=None, title=None),
                x=alt.X(name, title=f"out-of-sample {name}",
                        axis=alt.Axis(format="%" if fmt.endswith("%") else "")),
                tooltip=["model", alt.Tooltip(name, format=fmt)],
            ).properties(height=300),
            width="stretch",
        )
        right.dataframe(rows.style.format({name: f"{{:{fmt}}}"
                                           for name, fmt in ROLLING_METRICS.values()}),
                        width="stretch")
        capped = "" if roll_cap == "none" else f", x_i ≤ {roll_cap}"
        st.caption(f"Our data, no return target, x ≥ 0, Σx = 1{capped}; {ROLLING_NOTE[run]}. "
                   "Return, Sharpe, CVaR 95% (mean loss of the worst 5% of weeks) and the "
                   "CARA certainty equivalent (risk aversion 5) are before costs; the net "
                   "cumulative return is after 10 bps per unit of turnover; turnover is the "
                   "mean per rebalance.")

# ---------------------------------------------------------------- 3. risk explorer
with tabs[2]:
    names = [OUR, *[str(n) for n in snap["paper_datasets"]]]
    c1, c2 = st.columns([1, 2])
    name = c1.selectbox("Dataset", names)
    df = dataset(name)
    win = c2.slider("Window (most recent weeks)", 26, df.shape[0], min(ROLL, df.shape[0]))
    s = al.asset_states(df.to_numpy()[-win:])
    c = st.columns(4)
    c[0].metric("Weeks", df.shape[0])
    c[1].metric("Assets", df.shape[1])
    c[2].metric("Lower reference point yL", f"{float(s['y_l']):.4f}")
    c[3].metric("Upper reference point yU", f"{float(s['y_u']):.4f}")

    st.subheader("Downside against upside dispersion, per asset")
    states = pd.DataFrame({"asset": df.columns, "EV": s["ev"], "GD (downside)": s["gd"],
                           "XD (upside)": s["xd"]})
    left, right = st.columns([3, 2])
    left.altair_chart(
        alt.Chart(states).mark_circle(size=80, opacity=0.85).encode(
            x=alt.X("GD (downside)", scale=alt.Scale(zero=False)),
            y=alt.Y("XD (upside)", scale=alt.Scale(zero=False)),
            color=alt.Color("EV", scale=alt.Scale(scheme="redblue", domainMid=0)),
            tooltip=["asset", alt.Tooltip("EV", format=".4f"),
                     alt.Tooltip("GD (downside)", format=".4f"),
                     alt.Tooltip("XD (upside)", format=".4f")],
        ).properties(height=380),
        width="stretch",
    )
    right.dataframe(states.sort_values("GD (downside)"), hide_index=True, height=380,
                    width="stretch",
                    column_config={k: st.column_config.NumberColumn(format="%.4f")
                                   for k in ("EV", "GD (downside)", "XD (upside)")})

    left, right = st.columns(2)
    with left:
        st.subheader("Return signal")
        picked = st.multiselect("Assets", list(df.columns), default=list(df.columns[:4]))
        if picked:
            growth = (1 + df[picked]).cumprod()
            growth.index.name = "week"
            st.altair_chart(
                line_chart(growth.reset_index().melt("week", var_name="asset",
                                                     value_name="growth of $1"),
                           "week", "growth of $1", "asset", MODEL_COLORS * 20),
                width="stretch",
            )
    with right:
        st.subheader(f"State trajectory ({ROLL}-week sliding window)")
        if df.shape[0] > ROLL:
            asset = st.selectbox("Asset", list(df.columns))
            j = list(df.columns).index(asset)
            traj = rolling(name, ROLL)
            tr = pd.DataFrame({"window end": df.index[ROLL - 1 :], "GD": traj["gd"][:, j],
                               "XD": traj["xd"][:, j]})
            st.altair_chart(
                line_chart(tr.melt("window end", var_name="state", value_name="value"),
                           "window end", "value", "state", [ORANGE, BLUE]),
                width="stretch",
            )

# ---------------------------------------------------------------- 4. risk preference
with tabs[3]:
    st.caption("Mixed GDT utility EV + z·GD + zX·XD on our data. The sliders look up a "
               "precomputed grid, so the panel refreshes at once.")
    c = st.columns(5)
    z = c[0].select_slider("z (downside weight)", [float(v) for v in snap["z_grid"]],
                           value=float(snap["z_grid"][len(snap["z_grid"]) // 2]))
    z_x = c[1].select_slider("zX (upside weight)", [float(v) for v in snap["zx_grid"]], value=0.0)
    cap = c[2].selectbox("Position cap", [float(v) for v in snap["caps"]], index=1,
                         format_func="{:.0%}".format)
    g_window = c[3].selectbox("Window", [int(v) for v in snap["windows"]],
                              format_func=lambda n: f"last {n} weeks")
    levels = snap["target_levels"]
    a_idx, b_idx = grid_index(snap, g_window, cap)
    c_idx = c[4].selectbox(
        "Return target", range(len(levels)), index=2,
        format_func=lambda k: "none" if np.isnan(levels[k]) else
        f"{snap['targets'][a_idx, b_idx, k]:.2%} / wk",
    )
    t0 = time.perf_counter()
    grid = snap["weights"][a_idx, b_idx, c_idx]
    gw = grid[int(np.argmin(abs(snap["z_grid"] - z))), int(np.argmin(abs(snap["zx_grid"] - z_x)))]
    g_est = returns_all[-g_window:]
    state = al.portfolio_state(g_est, gw, z, z_x)
    refresh_ms = (time.perf_counter() - t0) * 1000

    key = (g_window, cap, c_idx, z, z_x)
    prev = st.session_state.get("prev")
    if prev is not None and prev[0] != key:
        st.session_state["l1"] = float(abs(gw - prev[1]).sum())
    st.session_state["prev"] = (key, gw)

    c = st.columns(6)
    c[0].metric("EV / wk", f"{state.ev:.3%}")
    c[1].metric("GD", f"{state.gd:.5f}")
    c[2].metric("XD", f"{state.xd:.5f}")
    c[3].metric("Holdings", int((gw > 1e-4).sum()))
    c[4].metric("L1 change vs last setting",
                f"{st.session_state['l1']:.1%}" if "l1" in st.session_state else "—")
    c[5].metric("Refresh", f"{refresh_ms:.1f} ms")

    left, right = st.columns(2)
    with left:
        st.subheader("Allocation")
        held = pd.DataFrame({"stock": tickers, "weight": gw}).query("weight > 1e-4")
        st.altair_chart(
            alt.Chart(held).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                x=alt.X("weight", axis=alt.Axis(format="%")),
                y=alt.Y("stock", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                tooltip=["stock", alt.Tooltip("weight", format=".1%")],
            ).properties(height=max(220, 20 * len(held))),
            width="stretch",
        )
    with right:
        st.subheader("How the allocation moves with z and zX")
        rows = []
        for i, zv in enumerate(snap["z_grid"]):
            for j, xv in enumerate(snap["zx_grid"]):
                ps = al.portfolio_state(g_est, grid[i, j], float(zv), float(xv))
                rows.append({"z": float(zv), "zX": float(xv), "GD": ps.gd, "XD": ps.xd,
                             "holdings": int((grid[i, j] > 1e-4).sum())})
        pick = st.radio("Colour by", ["GD", "XD", "holdings"], horizontal=True)
        st.altair_chart(
            alt.Chart(pd.DataFrame(rows)).mark_rect().encode(
                x="zX:O", y=alt.Y("z:O", sort="descending"),
                color=alt.Color(f"{pick}:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["z", "zX", alt.Tooltip("GD", format=".5f"),
                         alt.Tooltip("XD", format=".5f"), "holdings"],
            ).properties(height=340),
            width="stretch",
        )

# ---------------------------------------------------------------- 5. research results
with tabs[4]:
    our = RESULTS / "our_data"
    st.subheader("Our data: all models through the same signal path and protocol")
    rr = st.radio("Out-of-sample return floor Rr (% per week)", ["0.2", "0.3"], horizontal=True)
    oos_file = our / f"oos_summary_Rr{rr}.csv"
    if oos_file.exists():
        oos = pd.read_csv(oos_file)
        oos = oos.rename(columns={oos.columns[0]: "model"})  # the index column has no header
        left, right = st.columns([2, 3])
        left.altair_chart(
            alt.Chart(oos).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                y=alt.Y("model", sort=None, title=None),
                x=alt.X("sharpe", title="out-of-sample Sharpe (mean over windows)"),
                tooltip=["model", alt.Tooltip("sharpe", format=".4f")],
            ).properties(height=300),
            width="stretch",
        )
        right.dataframe(
            oos.rename(columns={"e": "E(r)", "sharpe": "Sharpe", "te": "TE (Nasdaq-100)",
                                "info": "Info R (Nasdaq-100)", "div": "Div", "cum": "Cum"}),
            hide_index=True, width="stretch",
        )
        st.caption("Out-of-sample: estimate on 52 weeks, hold 12, mean over the windows. "
                   "Cum chains the 12-week holding periods.")
    else:
        st.info(f"{oos_file.relative_to(ROOT)} not found; run experiments/run_our_data.py.")

    vs_file = our / f"oos_benchmarks_Rr{rr}.csv"
    if vs_file.exists():
        st.markdown("**Against the indices** (same windows and held weeks)")
        vs = pd.read_csv(vs_file)
        vs = vs.rename(columns={vs.columns[0]: "model"})
        is_index = vs["model"].isin([name for name, _ in INDICES.values()])
        long = pd.concat(
            [pd.DataFrame({"model": vs.loc[~is_index, "model"], "index": name,
                           "TE": vs.loc[~is_index, f"te_{key}"],
                           "Info R": vs.loc[~is_index, f"info_{key}"],
                           "windows beating it": vs.loc[~is_index, f"hit_{key}"]})
             for key, (name, _) in INDICES.items()],
            ignore_index=True,
        )
        metric = st.segmented_control("Metric", ["Info R", "TE", "windows beating it"],
                                      default="Info R", key="vs_metric") or "Info R"
        left, right = st.columns([3, 2])
        left.altair_chart(
            alt.Chart(long).mark_bar().encode(
                y=alt.Y("model", sort=None, title=None),
                yOffset=alt.YOffset("index", sort=list(n for n, _ in INDICES.values())),
                x=alt.X(metric, title=f"{metric} (Rr = {rr} %)",
                        axis=alt.Axis(format="%" if metric == "windows beating it" else "")),
                color=alt.Color("index", title=None, scale=alt.Scale(
                    domain=[n for n, _ in INDICES.values()],
                    range=[c for _, c in INDICES.values()])),
                tooltip=["model", "index", alt.Tooltip(metric, format=".3f")],
            ).properties(height=380),
            width="stretch",
        )
        right.dataframe(
            vs[["model", "cum", "e", "sharpe"]].rename(
                columns={"cum": "Cum", "e": "E(r)", "sharpe": "Sharpe"}),
            hide_index=True, width="stretch",
            column_config={"Cum": st.column_config.NumberColumn(format="%.2f"),
                           "E(r)": st.column_config.NumberColumn(format="%.4f"),
                           "Sharpe": st.column_config.NumberColumn(format="%.3f")},
        )
        st.caption("TE = std(r_p − r_I) and Info R = mean(r_p − r_I) / TE per 12-week window, "
                   "mean over windows; 'windows beating it' is the share of windows in which "
                   "the portfolio's 12-week return beat the index. The index rows on the right "
                   "are the indices themselves over the same held weeks (price levels, no "
                   "dividends).")
    ins_file = our / "in_sample_summary.csv"
    if ins_file.exists():
        st.markdown("**In-sample** (means over 50 return targets)")
        st.dataframe(pd.read_csv(ins_file), hide_index=True, width="stretch")

    sr_file = RESULTS / "sharpe_ratio" / "SP500_Portfolio_Comparison.xlsx"
    st.subheader("Ratio models (Sharpe, STARR, RDT-1), SP500, 70/30 split")
    if sr_file.exists():
        st.dataframe(pd.read_excel(sr_file, sheet_name="Comparison"), hide_index=True,
                     width="stretch")
    else:
        st.info(f"{sr_file.relative_to(ROOT)} not found; run experiments/run_sharpe_ratio.py.")
