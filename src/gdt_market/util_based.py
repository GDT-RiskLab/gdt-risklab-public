"""Python port of ``util_Based.m``, the team's utility-form backtest (the paper's code).

Unlike the Komaki web-supplement programs (``komaki.py`` / ``replication.py``), every
model here maximises a utility of the portfolio's weekly returns **without** a return
target, with ``sum x = 1`` and ``0 <= x <= 1``:

==============  =====================================================  ==================
model           objective (maximised)                                   extra variables
==============  =====================================================  ==================
MV              mu'x - lam/2 x'Sx                                        lam in [-3, 3]
EUT             mean(sign(r) |r|^a)                                      a in [0.01, 1]
SEMIDEV         EU - 0.5 rho mean((Y - EU)^+),  Y = sign(r)|r|^a         rho in [-1, 1], a in [0, 1]
CVAR            -CVaR_0.95 of the loss (linear program)                 --
MVSK            mu - g1/2 v + g2/6 s - g3/24 k  (commented out in .m)   g1..g3 in [0, 10]
CPT             CPT value, alpha, beta, lambda, gamma+, gamma- free      see ``cpt``
CPT_fixed       CPT value, (0.88, 0.88, 2.25, 0.61, 0.69)               --
RDT             EV + z GD                                                z in [-1, 0]
RDT_Fixed       EV - 0.5 GD                                              --
RDX             EV + zx XD                                               zx in [0, 1]
RDX_Fixed       EV + 0.5 XD                                              --
ARDT            EV + z GD + zx XD,  -z + zx <= 1,  z - zx <= 0           z, zx as above
ARDT_Fixed      EV - 0.6 GD + 0.3 XD                                     --
==============  =====================================================  ==================

GD = EV - exp(mean log(r - Phi)) - Phi and XD = Phi_X - EV - exp(mean log(Phi_X - r)),
with Phi, Phi_X = min / max of the window's returns over all assets -/+ 1 % of the range.

When a risk-attitude parameter is a decision variable, the optimiser simply pushes it to
the bound that makes the risk term a bonus (lam -> -3, z -> 0, zx -> 1, rho -> -1, ...):
those versions only chase return. This is reproduced, not corrected.

Protocol (the script part of the .m): windows of 52 training and 12 test weeks, moving
12 weeks, **starting at week 1**; per window and model the metrics of ``compute_metrics``
on the training and the test block, and IKLM against EUT. Solved with SLSQP from the
MATLAB start points (``fmincon`` with ``'sqp'`` in the .m).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import kurtosis, skew

from . import cpt as _cpt
from .cvar import solve_min_cvar

Array = NDArray[np.float64]

MODELS = ("MV", "EUT", "SEMIDEV", "CVAR", "CPT", "CPT_fixed", "RDT", "RDT_Fixed",
          "RDX", "RDX_Fixed", "ARDT", "ARDT_Fixed")
"""The ``models`` list of util_Based.m, in its order."""
EXTRA = ("MVSK",)
"""In util_Based.m but commented out of the loop; the paper's table has a row for it."""
TRAIN, TEST, STEP = 52, 12, 12
BETA = 0.95
PHI = 0.01
CPT_FIXED = (0.88, 0.88, 2.25, 0.61, 0.69)


# --------------------------------------------------------------------------- helpers


def _sqp(fun, x0, lo, hi, n, ineq=None, maxiter=1000, ftol=1e-10):
    """fmincon(..., Aeq=[1..1 0..0], beq=1, lb, ub) with SLSQP; fmincon clips x0 to bounds."""
    k = len(x0)
    eq_jac = np.r_[np.ones(n), np.zeros(k - n)]
    cons = [{"type": "eq", "fun": lambda x: x[:n].sum() - 1.0, "jac": lambda x: eq_jac}]
    if ineq is not None:
        cons.append(ineq)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x0 = np.clip(np.asarray(x0, float), lo, hi)
    bounds = list(zip(lo, np.where(np.isinf(hi), None, hi), strict=True))
    res = minimize(fun, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": maxiter, "ftol": ftol})
    return res.x


def reference_points(returns: Array) -> tuple[float, float]:
    lo, hi = float(returns.min()), float(returns.max())
    return lo - PHI * (hi - lo), hi + PHI * (hi - lo)


def _powered(r: Array, a: float) -> tuple[Array, Array, Array]:
    """Y = sign(r)|r|^a, dY/dr and dY/da."""
    ar = np.maximum(np.abs(r), 1e-300)
    y = np.sign(r) * ar**a
    dy_dr = a * ar ** (a - 1)
    dy_da = y * np.log(ar)
    return y, dy_dr, dy_da


# --------------------------------------------------------------------------- models


def mean_variance(R: Array) -> dict:
    mu, cov = R.mean(axis=0), np.cov(R.T)
    n = len(mu)

    def f(x):
        w, lam = x[:n], x[n]
        q = w @ cov @ w
        return -(mu @ w - lam / 2 * q), -np.r_[mu - lam * (cov @ w), -q / 2]

    x = _sqp(f, np.r_[np.full(n, 1 / n), 1.0], np.r_[np.zeros(n), -3], np.r_[np.ones(n), 3], n)
    return {"w": x[:n], "lambda": x[n]}


def eut(R: Array) -> dict:
    t, n = R.shape

    def f(x):
        w, a = x[:n], x[n]
        y, dr, da = _powered(R @ w, a)
        return -y.mean(), -np.r_[(dr[:, None] * R).mean(axis=0), da.mean()]

    x = _sqp(f, np.r_[np.full(n, 1 / n), 0.5], np.r_[np.zeros(n), 0.01], np.r_[np.ones(n), 1],
             n, maxiter=5000)
    return {"w": x[:n], "alpha": x[n]}


def mean_semidev(R: Array) -> dict:
    t, n = R.shape

    def f(x):
        w, rho, a = x[:n], x[n], x[n + 1]
        y, dr, da = _powered(R @ w, a)
        eu = y.mean()
        above = y > eu
        disp = np.maximum(y - eu, 0).mean()
        dy_dw = dr[:, None] * R
        deu_dw, deu_da = dy_dw.mean(axis=0), da.mean()
        ddisp_dw = (above[:, None] * (dy_dw - deu_dw)).mean(axis=0)
        ddisp_da = (above * (da - deu_da)).mean()
        g = np.r_[deu_dw - 0.5 * rho * ddisp_dw, -0.5 * disp, deu_da - 0.5 * rho * ddisp_da]
        return -(eu - 0.5 * rho * disp), -g

    x = _sqp(f, np.r_[np.full(n, 1 / n), 0.5, 0.5], np.r_[np.zeros(n), -1, 0],
             np.r_[np.ones(n), 1, 1], n, maxiter=5000)
    return {"w": x[:n], "rho": x[n], "alpha": x[n + 1]}


def mean_cvar(R: Array, beta: float = BETA) -> dict:
    sol = solve_min_cvar(R, beta)
    return {"w": sol.weights, "alpha": sol.threshold_loss}


def mvsk(R: Array) -> dict:
    t, n = R.shape

    def f(x):
        w, g1, g2, g3 = x[:n], x[n], x[n + 1], x[n + 2]
        r = R @ w
        d = r - r.mean()
        dc = R - R.mean(axis=0)
        v, s, k = (d**2).mean(), (d**3).mean(), (d**4).mean()
        dv = 2 * (d[:, None] * dc).mean(axis=0)
        ds = 3 * ((d**2)[:, None] * dc).mean(axis=0)
        dk = 4 * ((d**3)[:, None] * dc).mean(axis=0)
        val = r.mean() - g1 / 2 * v + g2 / 6 * s - g3 / 24 * k
        g = np.r_[R.mean(axis=0) - g1 / 2 * dv + g2 / 6 * ds - g3 / 24 * dk, -v / 2, s / 6, -k / 24]
        return -val, -g

    x = _sqp(f, np.r_[np.full(n, 1 / n), 0.5, 0.5, 0.5], np.r_[np.zeros(n), 0, 0, 0],
             np.r_[np.ones(n), 10, 10, 10], n)
    return {"w": x[:n]}


def _cpt_value(r: Array, alpha, beta, lam, g_gain, g_loss) -> float:
    """cpt_objective (sign flipped back) with arbitrary parameters, MATLAB rank order."""
    x = np.asarray(r, float)
    t = len(x)
    gains, losses = np.sort(x[x >= 0]), np.sort(-x[x < 0])
    pg, pl = np.arange(1, len(gains) + 1) / t, np.arange(1, len(losses) + 1) / t
    w = _cpt.tk_weight
    pos = np.sum(np.diff(np.r_[0, w(pg, g_gain)]) * gains**alpha) if len(gains) else 0.0
    neg = np.sum(np.diff(np.r_[0, w(pl, g_loss)]) * -lam * losses**beta) if len(losses) else 0.0
    return float(pos + neg)


def cpt_free(R: Array) -> dict:
    """``cpt``: weights and the five CPT parameters optimised together."""
    t, n = R.shape

    def f(x):
        w, p = x[:n], x[n:]
        r = R @ w
        val = _cpt_value(r, *p)
        # weights: exact gradient for a locally fixed rank order; parameters: finite differences
        order = np.argsort(r, kind="stable")
        n_loss = int((r < 0).sum())
        pos = np.arange(t)
        ranks = np.where(pos >= n_loss, pos - n_loss + 1, n_loss - pos)
        gam = np.where(pos >= n_loss, p[3], p[4])
        pi = np.empty(t)
        pi[order] = _cpt.tk_weight(ranks / t, gam) - _cpt.tk_weight((ranks - 1) / t, gam)
        ax = np.maximum(np.abs(r), 1e-12)
        slope = np.where(r >= 0, p[0] * ax ** (p[0] - 1), p[2] * p[1] * ax ** (p[1] - 1))
        gw = (pi * slope) @ R
        gp = np.zeros(5)
        for i in range(5):
            h = 1e-7 * max(1.0, abs(p[i]))
            q = p.copy()
            q[i] += h
            gp[i] = (_cpt_value(r, *q) - val) / h
        return -val, -np.r_[gw, gp]

    x0 = np.full(n + 5, 1 / (n + 5))
    lo = np.r_[np.zeros(n + 2), 1, 0.28, 0.28]
    hi = np.r_[np.ones(n + 2), np.inf, 1, 1]
    x = _sqp(f, x0, lo, hi, n)
    return {"w": x[:n], "alpha": x[n], "beta": x[n + 1], "lambda": x[n + 2],
            "gamma_gain": x[n + 3], "gamma_loss": x[n + 4]}


def cpt_fixed(R: Array) -> dict:
    return {"w": _cpt.solve_cpt_fmincon(R)}


def _gdt_parts(R: Array, w: Array, lower: float, upper: float):
    """EV, GD, XD and their gradients in w."""
    r = R @ w
    ev, dev = r.mean(), R.mean(axis=0)
    a, b = r - lower, upper - r
    ga, gb = np.exp(np.log(a).mean()), np.exp(np.log(b).mean())
    dga = ga * (R / a[:, None]).mean(axis=0)
    dgb = -gb * (R / b[:, None]).mean(axis=0)
    gd, dgd = ev - ga - lower, dev - dga
    xd, dxd = upper - ev - gb, -dev - dgb
    return ev, dev, gd, dgd, xd, dxd


def _gdt(R: Array, z0: tuple, zlo: tuple, zhi: tuple, fixed: tuple | None, ineq=None,
         cap: float = 1.0) -> dict:
    """max EV + z GD + zx XD; ``fixed`` gives (z, zx) constants, else they are variables.

    ``cap`` is the largest weight of one asset (1 in util_Based.m; 0.05 in the rolling
    out-of-sample comparison).
    """
    t, n = R.shape
    lower, upper = reference_points(R)

    def f(x):
        w = x[:n]
        ev, dev, gd, dgd, xd, dxd = _gdt_parts(R, w, lower, upper)
        z, zx = fixed if fixed is not None else (x[n], x[n + 1])
        val = ev + z * gd + zx * xd
        g = dev + z * dgd + zx * dxd
        extra = [] if fixed is not None else [gd, xd]
        return -val, -np.r_[g, extra]

    if fixed is not None:
        x = _sqp(f, np.full(n, 1 / n), np.zeros(n), np.full(n, cap), n, maxiter=5000,
                 ftol=1e-12)
        return {"w": x[:n]}
    x = _sqp(f, np.r_[np.full(n, 1 / n), z0], np.r_[np.zeros(n), zlo],
             np.r_[np.full(n, cap), zhi], n, ineq=ineq, maxiter=5000, ftol=1e-12)
    return {"w": x[:n], "z": x[n], "zx": x[n + 1]}


def rdt(R, cap: float = 1.0):
    # zx pinned to 0: RDT has no XD term
    return _gdt(R, (-0.5, 0.0), (-1, 0), (0, 0), None, cap=cap)


def rdt_fixed(R, cap: float = 1.0):
    return _gdt(R, (), (), (), (-0.5, 0.0), cap=cap)


def rdx(R, cap: float = 1.0):
    return _gdt(R, (0.0, 0.5), (0, 0), (0, 1), None, cap=cap)  # z pinned to 0: RDX has no GD term


def rdx_fixed(R, cap: float = 1.0):
    return _gdt(R, (), (), (), (0.0, 0.5), cap=cap)


def ardt(R, cap: float = 1.0):
    n = R.shape[1]
    a = np.zeros((2, n + 2))
    a[0, n:], a[1, n:] = (-1, 1), (1, -1)  # A x <= b with b = [1; 0]
    ineq = {"type": "ineq", "fun": lambda x: np.array([1.0, 0.0]) - a @ x, "jac": lambda x: -a}
    return _gdt(R, (-0.5, 0.5), (-1, 0), (0, 1), None, ineq, cap=cap)


def ardt_fixed(R, cap: float = 1.0):
    return _gdt(R, (), (), (), (-0.6, 0.3), cap=cap)


SOLVE = {"MV": mean_variance, "EUT": eut, "SEMIDEV": mean_semidev, "CVAR": mean_cvar,
         "MVSK": mvsk, "CPT": cpt_free, "CPT_fixed": cpt_fixed, "RDT": rdt,
         "RDT_Fixed": rdt_fixed, "RDX": rdx, "RDX_Fixed": rdx_fixed, "ARDT": ardt,
         "ARDT_Fixed": ardt_fixed}


# --------------------------------------------------------------------------- metrics


def matlab_quantile(x: Array, p: float) -> float:
    """MATLAB ``quantile`` for a vector (midpoint ranks, linear interpolation)."""
    return float(np.quantile(x, p, method="hazen"))


def compute_metrics(returns: Array, w: Array, rf: float = 0.0, tau: float = 0.0) -> dict:
    r = returns @ w
    q = matlab_quantile(r, 1 - 0.95)
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(wealth)
    bench = returns.mean(axis=1)
    loss = np.maximum(tau - r, 0).mean()
    n = len(w)
    return {
        "MeanReturn": r.mean(),
        "CumReturn": np.prod(1 + r) - 1,
        "CAGR": np.prod(1 + r) ** (1 / len(r)) - 1,  # paper Eq. (35); not in the .m
        "Volatility": r.std(ddof=1),
        "Variance": r.var(ddof=1),
        "VaR95": q,
        "CVaR95": r[r <= q].mean(),
        "MaxDrawdown": ((peak - wealth) / peak).max(),
        "Sharpe": (r - rf).mean() / r.std(ddof=1),
        "Omega": np.maximum(r - tau, 0).mean() / loss if loss > 0 else np.inf,
        "Skewness": skew(r, bias=True),
        "Kurtosis": kurtosis(r, fisher=False, bias=True),
        "InfoRatio": (r - bench).mean() / (r - bench).std(ddof=1),
        "Diversity": (np.sum(w**2) - 1 / n) / (1 - 1 / n),
    }


# certainty equivalents used by IKLM -----------------------------------------------------


def _matlab_power(base: float, expo: float) -> float:
    """``base^expo`` as MATLAB evaluates it; a negative base gives a complex number.

    The real part is returned (MATLAB's ``writetable`` would carry the complex value).
    """
    return float(np.real(np.power(complex(base), expo)))


def ce_eut(R: Array, w: Array, alpha: float) -> float:
    y = np.sign(R @ w) * np.abs(R @ w) ** alpha
    return _matlab_power(y.mean(), 1 / alpha)


def ce_mv(R: Array, w: Array, lam: float) -> float:
    return float(R.mean(axis=0) @ w - lam / 2 * w @ np.cov(R.T) @ w)


def ce_semidev(R: Array, w: Array, rho: float, alpha: float) -> float:
    y = np.sign(R @ w) * np.abs(R @ w) ** alpha
    eu = y.mean()
    return float(eu - 0.5 * rho * np.maximum(y - eu, 0).mean())


def ce_cvar(R: Array, w: Array, beta: float = BETA) -> float:
    r = R @ w
    q = matlab_quantile(r, 1 - beta)
    return float(r.mean() - r[r <= q].mean())


def ce_cpt(R: Array, w: Array, alpha, beta, lam, g_gain, g_loss) -> float:
    """``cptCE``: note the Prelec weighting exp(-(-ln p)^g), unlike the objective."""
    x = R @ w
    t = len(x)
    gains, losses = np.sort(x[x >= 0]), np.sort(-x[x < 0])
    pg, pl = np.arange(1, len(gains) + 1) / t, np.arange(1, len(losses) + 1) / t
    prelec = lambda p, g: np.exp(-((-np.log(p)) ** g))  # noqa: E731
    pos = np.sum(np.diff(np.r_[0, prelec(pg, g_gain)]) * gains**alpha) if len(gains) else 0.0
    neg = (np.sum(np.diff(np.r_[0, prelec(pl, g_loss)]) * -lam * losses**beta)
           if len(losses) else 0.0)
    v = pos + neg
    return float(abs(v) ** (1 / alpha) if v >= 0 else -(abs(v) ** (1 / beta)))


def ce_gdt(R: Array, w: Array, z: float, zx: float) -> float:
    """RDT1 / RDTX / ARDTCE: EV + z GD + zx XD with the reference points of ``R``."""
    lower, upper = reference_points(R)
    ev, _, gd, _, xd, _ = _gdt_parts(R, w, lower, upper)
    return float(ev + z * gd + zx * xd)


def _ce(model: str, R: Array, w: Array, sol: dict) -> float:
    if model == "MV":
        return ce_mv(R, w, sol["lambda"])
    if model == "SEMIDEV":
        return ce_semidev(R, w, sol["rho"], sol["alpha"])
    if model == "CVAR":
        return ce_cvar(R, w)
    if model == "CPT":
        return ce_cpt(R, w, sol["alpha"], sol["beta"], sol["lambda"], sol["gamma_gain"],
                      sol["gamma_loss"])
    if model == "CPT_fixed":
        return ce_cpt(R, w, *CPT_FIXED)
    if model in ("RDT", "RDX", "ARDT"):
        return ce_gdt(R, w, sol.get("z", 0.0) if model != "RDX" else 0.0,
                      sol.get("zx", 0.0) if model != "RDT" else 0.0)
    fixed = {"RDT_Fixed": (-0.5, 0.0), "RDX_Fixed": (0.0, 0.5),
             "ARDT_Fixed": (-0.4, 0.6)}  # ARDT_Fixed: the .m evaluates with -0.4 / 0.6
    if model in fixed:
        return ce_gdt(R, w, *fixed[model])
    return np.nan


def iklm(model_opt: float, model_naive: float, eut_opt: float, eut_naive: float) -> float:
    """``compute_IKLM`` as coded: (EUT_opt - EUT_naive) / (model_opt - model_naive)."""
    denom = model_opt - model_naive
    return np.nan if abs(denom) < 1e-12 else (eut_opt - eut_naive) / denom


# --------------------------------------------------------------------------- backtest


def windows(t: int) -> list[tuple[int, int, int]]:
    """(train_start, train_end, test_end), 0-based and exclusive, as the while-loop builds them."""
    out, k = [], 0
    while k * STEP + TRAIN + TEST <= t:
        s = k * STEP
        out.append((s, s + TRAIN, s + TRAIN + TEST))
        k += 1
    return out


def run_window(returns: Array, k: int, models=MODELS) -> list[dict]:
    s, e, te = windows(len(returns))[k]
    rin, rout = returns[s:e], returns[e:te]
    n = returns.shape[1]
    naive = np.full(n, 1 / n)
    sol_eut = eut(rin)
    eut_ce = {"Train": (ce_eut(rin, sol_eut["w"], sol_eut["alpha"]),
                        ce_eut(rin, naive, sol_eut["alpha"])),
              "Test": (ce_eut(rout, sol_eut["w"], sol_eut["alpha"]),
                       ce_eut(rout, naive, sol_eut["alpha"]))}
    sols = {m: (sol_eut if m == "EUT" else SOLVE[m](rin)) for m in models}
    w_rdt = np.asarray((sols.get("RDT_Fixed") or rdt_fixed(rin))["w"], float)
    rows = []
    for model in models:
        sol = sols[model]
        w = np.asarray(sol["w"], float)
        for split, block in (("Train", rin), ("Test", rout)):
            if model in ("EUT", "MVSK"):
                value = 1.0 if model == "EUT" else np.nan
            else:
                ref = eut_ce["Train"] if (model == "SEMIDEV") else eut_ce[split]  # .m quirk
                value = iklm(_ce(model, block, w, sol), _ce(model, block, naive, sol), *ref)
            rows.append({"Window": k + 1, "Model": model, "Dataset": split,
                         **compute_metrics(block, w), "IKLM": value,
                         "ICER": icer(model, block, w, w_rdt, sol),
                         **{f"param_{p}": v for p, v in sol.items() if p != "w"}})
    return rows


def icer(model: str, R: Array, w: Array, w_rdt: Array, sol: dict) -> float:
    """Paper Eq. (37), not coded in the .m: (u(x_opt) - u(x_RDT)) / u(x_opt).

    u is the model's own certainty equivalent and x_RDT the RDT_Fixed portfolio of the
    same window, so ICER = 0 means the model values RDT's portfolio as much as its own.
    """
    if model == "MVSK":
        return np.nan
    if model == "EUT":
        u, u_rdt = ce_eut(R, w, sol["alpha"]), ce_eut(R, w_rdt, sol["alpha"])
    else:
        u, u_rdt = _ce(model, R, w, sol), _ce(model, R, w_rdt, sol)
    return np.nan if abs(u) < 1e-12 else (u - u_rdt) / u
