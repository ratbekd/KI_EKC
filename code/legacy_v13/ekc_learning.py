#!/usr/bin/env python3
"""Reproduce the learning-by-doing illustration and planner in KI_EKC_v10.

Model
-----
    c_t = y_t - sum_j G_jt
    P_t = y_t * product_j (1 + G_jt/g_jt)^(-theta_j)
    g_jt = g_j0 * exp(-gamma_j*t) * (K_jt/K_j0)^(-lambda_j)
    K_j,t+1 = K_jt + G_jt
    y_t = y_0 * (1+g_y)^t

The script computes three allocations:
1. No learning: costs remain at g_j0.
2. Learning, decentralised: each date solves the static log-damage problem,
   taking the current experience stock as given, then experience accumulates.
3. Learning planner: finite-horizon optimal control internalises the effect
   of current abatement on all future activation costs. The planner problem is
   solved with L-BFGS-B using an analytic gradient and a softmax resource
   parameterisation, which guarantees c_t > 0 and sum_j G_jt < y_t.

Defaults match the Table 6 illustration in the manuscript: J=10, Theta=.9,
learning exponent lambda=.32 (20% reduction per doubling), g_y=2%, y_0=2,
300 periods, long-run decentralised abatement share 3%, activation incomes
log-spaced from 8 to 25, K_j0=.1 and beta=.97.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def solve_static(y: float, nu: float, theta: np.ndarray, g: np.ndarray) -> Tuple[float, float, np.ndarray, int]:
    """Exact static solution with log damages; returns P,c,G,active count."""
    theta = np.asarray(theta, float)
    g = np.asarray(g, float)
    r = g / (nu * theta)
    order = np.argsort(r)
    active = []
    c = float(y)
    for j in order:
        trial = active + [int(j)]
        c_try = (y + g[trial].sum()) / (1.0 + nu * theta[trial].sum())
        if c_try > r[j]:
            active = trial
            c = float(c_try)
        else:
            break
    G = np.zeros_like(theta)
    if active:
        G[active] = np.maximum(nu * theta[active] * c - g[active], 0.0)
    # Enforce the resource identity to machine tolerance.
    total = G.sum()
    if total >= y:
        G *= (0.999999 * y / total)
        c = y - G.sum()
    else:
        c = y - total
    P = y * np.prod((1.0 + G / g) ** (-theta))
    return float(P), float(c), G, len(active)


def make_parameters(J=10, Theta=0.9, long_run_share=0.03, income_growth=0.02,
                    y0=2.0, horizon=300, start_low=8.0, start_high=25.0,
                    learning_lambda=0.32, trend_gamma=0.0, K0=0.1, beta=0.97):
    theta = np.full(J, Theta / J, dtype=float)
    nu = long_run_share / (Theta * (1.0 - long_run_share))
    activation_income = np.exp(np.linspace(np.log(start_low), np.log(start_high), J))
    g0 = activation_income * nu * theta
    K_init = np.full(J, K0, dtype=float)
    lam = np.full(J, learning_lambda, dtype=float)
    gam = np.full(J, trend_gamma, dtype=float)
    t = np.arange(horizon, dtype=int)
    y = y0 * (1.0 + income_growth) ** t
    return {"J": J, "Theta": Theta, "share_lr": long_run_share, "g_y": income_growth,
            "y0": y0, "horizon": horizon, "beta": beta, "nu": nu,
            "theta": theta, "g0": g0, "K0": K_init, "lambda": lam,
            "gamma": gam, "activation_income": activation_income,
            "t": t, "y": y}


def simulate_no_learning(par: dict) -> dict:
    y, theta, nu, g0 = par["y"], par["theta"], par["nu"], par["g0"]
    H, J = len(y), len(theta)
    P = np.empty(H); c = np.empty(H); G = np.zeros((H, J)); active = np.empty(H, int)
    for t in range(H):
        P[t], c[t], G[t], active[t] = solve_static(y[t], nu, theta, g0)
    return {"P": P, "c": c, "G": G, "share": G.sum(axis=1) / y, "active": active,
            "K": None, "g": np.tile(g0, (H, 1))}


def simulate_learning_decentralised(par: dict) -> dict:
    y, theta, nu = par["y"], par["theta"], par["nu"]
    H, J = len(y), len(theta)
    K = np.empty((H + 1, J)); K[0] = par["K0"]
    g = np.empty((H, J)); P = np.empty(H); c = np.empty(H)
    G = np.zeros((H, J)); active = np.empty(H, int)
    for t in range(H):
        g[t] = par["g0"] * np.exp(-par["gamma"] * t) * (K[t] / par["K0"]) ** (-par["lambda"])
        P[t], c[t], G[t], active[t] = solve_static(y[t], nu, theta, g[t])
        K[t + 1] = K[t] + G[t]
    return {"P": P, "c": c, "G": G, "share": G.sum(axis=1) / y, "active": active, "K": K, "g": g}


def softmax_resource(z: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map unconstrained z[t,j] to positive expenditure shares and consumption."""
    z = np.asarray(z, float)
    mx = np.maximum(0.0, np.max(z, axis=1, keepdims=True))
    ez = np.exp(z - mx)
    e0 = np.exp(-mx)
    den = e0 + ez.sum(axis=1, keepdims=True)
    p = ez / den
    p0 = e0[:, 0] / den[:, 0]
    G = y[:, None] * p
    c = y * p0
    return G, c, p


def planner_paths(z_flat: np.ndarray, par: dict, return_grad: bool = True):
    """Negative planner value and analytic gradient with respect to z controls."""
    y, theta, nu = par["y"], par["theta"], par["nu"]
    g0, K0, lam, gamma = par["g0"], par["K0"], par["lambda"], par["gamma"]
    beta = par["beta"]
    H, J = len(y), len(theta)
    z = np.asarray(z_flat, float).reshape(H, J)
    G, c, p = softmax_resource(z, y)
    K = np.empty((H + 1, J)); K[0] = K0
    g = np.empty((H, J))
    for t in range(H):
        g[t] = g0 * np.exp(-gamma * t) * (K[t] / K0) ** (-lam)
        K[t + 1] = K[t] + G[t]
    P = y * np.prod((1.0 + G / g) ** (-theta[None, :]), axis=1)
    disc = beta ** np.arange(H)
    utility = np.log(c) - nu * np.log(P)
    value = float(np.dot(disc, utility))
    # Experience shadow term used both in the gradient and for reporting the
    # decentralising activity-specific subsidy.
    h = G / ((g + G) * K[:-1])
    future = np.zeros((H, J))
    acc = np.zeros(J)
    for t in range(H - 1, -1, -1):
        future[t] = acc
        acc = beta * (h[t] + acc)
    if not return_grad:
        return -value, {"P": P, "c": c, "G": G, "share": G.sum(axis=1)/y,
                        "K": K, "g": g, "utility": utility, "future_shadow": future}

    # For a one-unit increase in G_jt, the current-period derivative is
    # -1/c_t + nu*theta_j/(g_jt+G_jt). It also increases each future K_ju
    # by one, lowering future g_ju and raising future utility.
    direct = -1.0 / c[:, None] + nu * theta[None, :] / (g + G)
    # future[t] = sum_{u>t} beta^(u-t) * h[u], computed above.
    marginal = disc[:, None] * (direct + nu * theta[None, :] * lam[None, :] * future)
    # dG_k/dz_j = y*p_k*(1{k=j} - p_j)
    weighted_mean = np.sum(p * marginal, axis=1, keepdims=True)
    grad_z = y[:, None] * p * (marginal - weighted_mean)
    return -value, -grad_z.ravel(), {"P": P, "c": c, "G": G,
                                      "share": G.sum(axis=1)/y, "K": K, "g": g,
                                      "utility": utility, "future_shadow": future}


def initial_planner_z(par: dict, decentralized: dict) -> np.ndarray:
    y = par["y"]
    G = decentralized["G"]
    c = np.maximum(y - G.sum(axis=1), 1e-12)
    # Softmax logits have vanishing gradients when a control is initialised
    # exactly at a corner. A small interior seed lets the optimiser discover
    # early learning investments whose private return is initially negative
    # but whose social return is positive.
    shares = np.maximum(G / y[:, None], 1e-3)
    shares = shares / np.maximum(1.0, shares.sum(axis=1, keepdims=True) / 0.95)
    cshare = np.maximum(1.0 - shares.sum(axis=1), 1e-8)
    z = np.log(shares / cshare[:, None])
    return np.clip(z, -20.0, 8.0)


def solve_planner(par: dict, maxiter: int = 2500, tolerance: float = 1e-10) -> dict:
    dec = simulate_learning_decentralised(par)
    z0 = initial_planner_z(par, dec)
    def fun(z):
        f, g, _ = planner_paths(z, par, True)
        return f, g
    res = minimize(fun, z0.ravel(), method="L-BFGS-B", jac=True,
                   bounds=[(-25.0, 10.0)] * z0.size,
                   options={"maxiter": maxiter, "ftol": tolerance, "gtol": 2e-7,
                            "maxls": 40, "maxcor": 20})
    _, paths = planner_paths(res.x, par, False)
    paths["optimizer_success"] = bool(res.success)
    paths["optimizer_message"] = str(res.message)
    paths["optimizer_iterations"] = int(res.nit)
    paths["optimizer_objective"] = float(-res.fun)
    # Private marginal value of experience and the decentralising subsidy rate.
    shadow = par["nu"] * par["theta"][None, :] * par["lambda"][None, :] * paths["future_shadow"]
    paths["subsidy_j"] = paths["c"][:, None] * shadow
    spend = paths["G"].sum(axis=1)
    paths["subsidy"] = np.divide((paths["G"] * paths["subsidy_j"]).sum(axis=1), spend,
                                 out=np.zeros_like(spend), where=spend > 0)
    # At numerical corner solutions, softmax leaves machine-small positive
    # controls. Report no subsidy when total abatement is economically zero.
    paths["subsidy"] = np.where(spend / par["y"] < 1e-6, 0.0, paths["subsidy"])
    paths["active"] = (paths["G"] > 1e-7).sum(axis=1)
    return paths


def finite_difference_check(par: dict, seed: int = 7) -> float:
    """Check analytic gradient on a small random interior control vector."""
    small = dict(par)
    small["y"] = par["y"][:8]
    small["horizon"] = 8
    rng = np.random.default_rng(seed)
    z = rng.normal(-4.0, 0.5, size=(8, par["J"]))
    f, grad, _ = planner_paths(z.ravel(), small, True)
    idx = rng.choice(z.size, size=min(15, z.size), replace=False)
    maxerr = 0.0
    for i in idx:
        h = 1e-6
        zp = z.ravel().copy(); zm = z.ravel().copy()
        zp[i] += h; zm[i] -= h
        fp = planner_paths(zp, small, False)[0]
        fm = planner_paths(zm, small, False)[0]
        fd = (fp - fm) / (2*h)
        maxerr = max(maxerr, abs(fd - grad[i]) / max(1.0, abs(fd), abs(grad[i])))
    return maxerr


def create_table(par: dict, nolearn: dict, learn: dict, planner: dict) -> pd.DataFrame:
    rows = []
    for t in [40, 60, 80, 100, 120, 150, 200, 250]:
        if t >= len(par["y"]):
            continue
        rows.append({
            "year": t, "income": par["y"][t],
            "P_no_learning": nolearn["P"][t],
            "P_learning": learn["P"][t], "share_learning_pct": 100*learn["share"][t],
            "P_planner": planner["P"][t], "share_planner_pct": 100*planner["share"][t],
            "subsidy_pct": 100*planner["subsidy"][t],
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("ekc_learning_results"))
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--maxiter", type=int, default=2500)
    ap.add_argument("--no-planner", action="store_true", help="run the two decentralised paths only")
    ap.add_argument("--self-test", action="store_true", help="check analytic planner gradient")
    args = ap.parse_args()
    par = make_parameters(horizon=args.horizon)
    nolearn = simulate_no_learning(par)
    learn = simulate_learning_decentralised(par)
    if args.self_test:
        err = finite_difference_check(par)
        print(f"Analytic gradient maximum relative error: {err:.3e}")
        if err > 2e-5:
            raise SystemExit("Gradient self-test failed")
    if args.no_planner:
        planner = None
        print("Planner optimisation skipped by request")
    else:
        print(f"Solving planner: {par['J']} activities x {par['horizon']} periods "
              f"({par['J']*par['horizon']} controls)")
        planner = solve_planner(par, maxiter=args.maxiter)
        print(f"  success={planner['optimizer_success']}; iterations={planner['optimizer_iterations']}; "
              f"message={planner['optimizer_message']}")
        if not planner["optimizer_success"]:
            print("WARNING: optimiser did not report convergence; inspect diagnostics and increase --maxiter.")
    args.output.mkdir(parents=True, exist_ok=True)
    table = create_table(par, nolearn, learn, planner) if planner is not None else pd.DataFrame({
        "year": [40,60,80,100,120,150,200,250],
        "income": par["y"][[40,60,80,100,120,150,200,250]],
        "P_no_learning": nolearn["P"][[40,60,80,100,120,150,200,250]],
        "P_learning": learn["P"][[40,60,80,100,120,150,200,250]],
        "share_learning_pct": 100*learn["share"][[40,60,80,100,120,150,200,250]],
    })
    table.to_csv(args.output / "table6_reproduction.csv", index=False)
    # Paper-ready diagnostic plots use the same simulated paths as the CSV.
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0, 0].plot(par["t"], nolearn["P"], label="No learning")
    axs[0, 0].plot(par["t"], learn["P"], label="Decentralised learning")
    if planner is not None:
        axs[0, 0].plot(par["t"], planner["P"], "--", label="Learning planner")
    axs[0, 0].set(title="Emissions over time", xlabel="Year", ylabel="Emissions")
    axs[0, 0].legend(fontsize=8)
    axs[0, 1].plot(par["t"], 100 * learn["share"], label="Decentralised learning")
    if planner is not None:
        axs[0, 1].plot(par["t"], 100 * planner["share"], "--", label="Learning planner")
    axs[0, 1].set(title="Abatement spending", xlabel="Year", ylabel="Share of income (%)")
    axs[0, 1].legend(fontsize=8)
    axs[1, 0].plot(par["t"], learn["P"] / par["y"], label="Decentralised learning")
    if planner is not None:
        axs[1, 0].plot(par["t"], planner["P"] / par["y"], "--", label="Learning planner")
    axs[1, 0].set(title="Emission intensity", xlabel="Year", ylabel="P / y")
    axs[1, 0].legend(fontsize=8)
    if planner is not None:
        axs[1, 1].plot(par["t"], 100 * planner["subsidy"], label="Spending-weighted subsidy")
        axs[1, 1].axhline(100 * par["lambda"][0] * par["beta"] * par["g_y"] /
                          (1 + par["g_y"] - par["beta"] + par["lambda"][0] * par["beta"] * par["g_y"]),
                          linestyle=":", label="Long-run formula")
        axs[1, 1].set(title="Learning subsidy", xlabel="Year", ylabel="Subsidy rate (%)")
        axs[1, 1].legend(fontsize=8)
    else:
        axs[1, 1].plot(par["t"], learn["active"], label="Active activities")
        axs[1, 1].set(title="Active activities", xlabel="Year", ylabel="Count")
        axs[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "learning_paths.png", dpi=180)
    plt.close(fig)

    paths = {"t": par["t"], "y": par["y"], "P_no_learning": nolearn["P"],
             "P_learning": learn["P"], "share_learning": learn["share"],
             "K_learning": learn["K"]}
    if planner is not None:
        paths.update({"P_planner": planner["P"], "share_planner": planner["share"],
                      "subsidy_planner": planner["subsidy"], "K_planner": planner["K"]})
    pd.DataFrame({k: np.asarray(v).ravel() if np.asarray(v).ndim == 1 else [None]*len(par["t"])
                  for k, v in paths.items() if np.asarray(v).ndim == 1}).to_csv(args.output / "learning_paths.csv", index=False)
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in par.items()
             if k not in {"t", "y", "theta", "g0", "K0", "lambda", "gamma", "activation_income"}}
    meta.update({"theta": par["theta"].tolist(), "g0": par["g0"].tolist(), "K0": par["K0"].tolist(),
                 "lambda": par["lambda"].tolist(), "gamma": par["gamma"].tolist(),
                 "activation_income": par["activation_income"].tolist()})
    if planner is not None:
        meta.update({"planner_success": planner["optimizer_success"], "planner_message": planner["optimizer_message"],
                     "planner_iterations": planner["optimizer_iterations"], "planner_objective": planner["optimizer_objective"]})
    with (args.output / "run_metadata.json").open("w") as f:
        json.dump(meta, f, indent=2)
    print("\nTable 6 comparison (levels may differ slightly from the original optimiser tolerance):")
    print(table.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    for name, path in [("no learning", nolearn["P"]), ("learning", learn["P"])]:
        k = int(np.argmax(path))
        print(f"{name}: peak year {k}, income {par['y'][k]:.2f}, P {path[k]:.4f}")
    if planner is not None:
        k = int(np.argmax(planner["P"]))
        print(f"planner: peak year {k}, income {par['y'][k]:.2f}, P {planner['P'][k]:.4f}")
    print(f"\nWrote results to {args.output.resolve()}")

if __name__ == "__main__":
    main()
