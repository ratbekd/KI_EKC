#!/usr/bin/env python3
"""Robustness of the structural estimates to cross-sectional dependence (Section 7, Table 9).

The baseline estimates in ekc_estimation.py use country fixed effects. Common shocks,
such as world energy prices or the global diffusion of technology, then load on all
countries and make the errors cross-sectionally dependent. If those common factors
are correlated with income, the baseline estimates can be biased.

This script re-estimates Panels A and C of Table 7 with common correlated effects
(CCE; Pesaran 2006). Each country's equation is augmented with its own coefficients on
the yearly cross-section averages of the dependent variables and of log income. The
country-specific loadings are concentrated out by projecting each country's residuals
on [1, cross-section averages], so the structural parameters are estimated by nonlinear
least squares on the projected residuals. CCE remains valid when the unobserved common
factors have unit roots (Kapetanios, Pesaran and Yamagata 2011).

It also reports Pesaran's (2015) CD statistic for the residuals of the fixed-effects
and CCE fits. Under weak cross-sectional dependence, CD is approximately N(0, 1).

Usage:
    python ekc_robustness.py --data data/owid-co2-data.csv --output ekc_robustness_results
    python ekc_robustness.py --self-test     # synthetic check with a non-stationary common factor
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import ekc_estimation as est

MIN_YEARS = 15   # each country needs enough years for its own projection on [1, averages]


# ---------------------------------------------------------------------------
# Cross-section averages and per-country projections
# ---------------------------------------------------------------------------
def add_cross_section_averages(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[f"csa_{c}"] = out.groupby("year")[c].transform("mean")
    return out


class Projector:
    """Applies M_i = I - Z_i (Z_i'Z_i)^+ Z_i' country by country."""

    def __init__(self, df: pd.DataFrame, zcols):
        self.blocks = []
        for _, idx in df.groupby("country_id").indices.items():
            Z = np.column_stack([np.ones(len(idx))] + [df[c].to_numpy(float)[idx] for c in zcols])
            Q, _ = np.linalg.qr(Z)
            self.blocks.append((idx, Q))
        self.n = len(df)

    def __call__(self, v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v, dtype=float)
        for idx, Q in self.blocks:
            x = v[idx]
            out[idx] = x - Q @ (Q.T @ x)
        return out


def restrict_sample(df: pd.DataFrame) -> pd.DataFrame:
    keep = df.groupby("country_id")["year"].transform("size") >= MIN_YEARS
    d = df[keep].copy()
    d["country_id"] = pd.factorize(d["iso_code"] if "iso_code" in d else d["country_id"], sort=True)[0]
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def _fit(fun, starts, lb, ub, max_nfev):
    best = None
    for x0 in starts:
        r = least_squares(fun, np.asarray(x0, float), bounds=(lb, ub), x_scale="jac",
                          max_nfev=max_nfev, ftol=1e-11, xtol=1e-11, gtol=1e-9)
        if best is None or r.cost < best.cost:
            best = r
    return best


def fit_common(df: pd.DataFrame, method: str, max_nfev: int = 4000):
    """Panel A: ln(P/y) = a_i [+ loadings] - Theta*gamma*t - Theta*ln(y + gbar0*exp(-gamma*t))."""
    y, t = df["y"].to_numpy(float), df["t"].to_numpy(float)
    obs, g = df["ln_py"].to_numpy(float), df["country_id"].to_numpy(int)
    if method == "fe":
        proj = lambda v: est.demean(v, g)
    else:
        proj = Projector(df, ["csa_ln_py", "csa_ln_y"])

    def fun(p):
        th, g0, ga = p
        return proj(obs + th * ga * t + th * np.log(y + g0 * np.exp(-ga * t)))

    res = _fit(fun, [[1.7, 95, 0.025], [1.2, 30, 0.01], [2.5, 150, 0.04]],
               [0.02, 1e-4, 0.0], [6.0, 5000.0, 0.25], max_nfev)
    cov = est.cluster_covariance(res.jac, res.fun, g)
    return res, cov, res.fun


def fit_activity(df: pd.DataFrame, method: str, max_nfev: int = 6000):
    """Panel C: joint ln EI and ln CI equations with activity-specific g_j0 and gamma_j."""
    y, t = df["y"].to_numpy(float), df["t"].to_numpy(float)
    oe, oc = df["ln_EI"].to_numpy(float), df["ln_CI"].to_numpy(float)
    g = df["country_id"].to_numpy(int)
    if method == "fe":
        proj = lambda v: est.demean(v, g)
    else:
        proj = Projector(df, ["csa_ln_EI", "csa_ln_CI", "csa_ln_y"])

    def fun(p):
        te, tc, ge, gc, ae, ac = p
        z = np.log(y + ge * np.exp(-ae * t) + gc * np.exp(-ac * t))
        return np.concatenate([proj(oe + te * ae * t + te * z), proj(oc + tc * ac * t + tc * z)])

    starts = [[1.0, 0.05, 12, 1.8, 0.005, 0.09], [1.0, 0.08, 65, 30, 0.01, 0.07],
              [0.6, 0.2, 5, 5, 0.0, 0.03], [1.5, 0.1, 20, 2, 0.02, 0.05]]
    res = _fit(fun, starts, [0.005, 0.001, 1e-4, 1e-4, 0.0, 0.0],
               [6.0, 6.0, 5000.0, 5000.0, 0.25, 0.25], max_nfev)
    cov = est.cluster_covariance(res.jac, res.fun, np.concatenate([g, g]))
    n = len(df)
    return res, cov, res.fun[:n], res.fun[n:]


# ---------------------------------------------------------------------------
# Pesaran (2015) CD statistic for an unbalanced panel
# ---------------------------------------------------------------------------
def cd_statistic(df: pd.DataFrame, resid: np.ndarray, min_overlap: int = 10):
    w = pd.DataFrame({"c": df["country_id"].to_numpy(), "yr": df["year"].to_numpy(), "e": resid})
    W = w.pivot(index="yr", columns="c", values="e")
    X = W.to_numpy(float)
    mask = ~np.isnan(X)
    N = X.shape[1]
    total, pairs, abs_sum = 0.0, 0, 0.0
    for i in range(N - 1):
        for j in range(i + 1, N):
            m = mask[:, i] & mask[:, j]
            T = int(m.sum())
            if T < min_overlap:
                continue
            a, b = X[m, i], X[m, j]
            a, b = a - a.mean(), b - b.mean()
            den = np.sqrt((a @ a) * (b @ b))
            if den <= 0:
                continue
            rho = (a @ b) / den
            total += np.sqrt(T) * rho
            abs_sum += abs(rho)
            pairs += 1
    cd = np.sqrt(2.0 / (N * (N - 1))) * total
    return float(cd), float(abs_sum / max(pairs, 1)), pairs


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarise(df: pd.DataFrame, label: str) -> dict:
    gy = est.mean_income_growth(df)
    out = {"sample": label, "observations": len(df), "countries": int(df.country_id.nunique()),
           "mean_income_growth": gy}
    for method in ("fe", "cce"):
        rA, covA, eA = fit_common(df, method)
        th, g0, ga = rA.x
        seA = np.sqrt(np.maximum(np.diag(covA), 0))
        mA, mAse = est.delta_se(lambda p: p[0] * (gy + p[2]) - gy, rA.x, covA)
        rC, covC, ee, ec = fit_activity(df, method)
        seC = np.sqrt(np.maximum(np.diag(covC), 0))
        D, Dse = est.delta_se(lambda z: z[0] * (gy + z[4]) + z[1] * (gy + z[5]) - gy, rC.x, covC)
        thr, thrse = est.delta_se(lambda z: est.activity_threshold(z, gy, 2022), rC.x, covC)
        cdA = cd_statistic(df, eA)
        cdE = cd_statistic(df, ee)
        cdC = cd_statistic(df, ec)
        te, tc = rC.x[0], rC.x[1]
        out.update({
            f"{method}_Theta": th, f"{method}_se_Theta": seA[0],
            f"{method}_gbar0": g0, f"{method}_se_gbar0": seA[1],
            f"{method}_gamma": ga, f"{method}_se_gamma": seA[2],
            f"{method}_margin_common": mA, f"{method}_se_margin_common": mAse,
            f"{method}_theta_E": te, f"{method}_se_theta_E": seC[0],
            f"{method}_theta_C": tc, f"{method}_se_theta_C": seC[1],
            f"{method}_gE0": rC.x[2], f"{method}_gC0": rC.x[3],
            f"{method}_gamma_E": rC.x[4], f"{method}_se_gamma_E": seC[4],
            f"{method}_gamma_C": rC.x[5], f"{method}_se_gamma_C": seC[5],
            f"{method}_theta_E_share": te / (te + tc),
            f"{method}_margin_D": D, f"{method}_se_margin_D": Dse,
            f"{method}_threshold_2022": thr, f"{method}_se_threshold_2022": thrse,
            f"{method}_CD_lnPy": cdA[0], f"{method}_mean_abs_rho_lnPy": cdA[1],
            f"{method}_CD_lnEI": cdE[0], f"{method}_mean_abs_rho_lnEI": cdE[1],
            f"{method}_CD_lnCI": cdC[0], f"{method}_mean_abs_rho_lnCI": cdC[1],
            f"{method}_fit_success": bool(rA.success and rC.success),
        })
    return out


def print_summary(r: dict) -> None:
    print(f"\n[{r['sample']}] N={r['observations']:,}; countries={r['countries']}; g_y={r['mean_income_growth']:.4f}")
    rows = [("Theta (Panel A)", "Theta"), ("gamma (Panel A)", "gamma"),
            ("Theta(g_y+gamma)-g_y", "margin_common"), ("theta_E", "theta_E"), ("theta_C", "theta_C"),
            ("gamma_E", "gamma_E"), ("gamma_C", "gamma_C"), ("sum theta_j(g_y+gamma_j)-g_y", "margin_D"),
            ("2022 threshold (activity-specific)", "threshold_2022")]
    print(f"  {'':38s} {'fixed effects':>20s} {'CCE':>20s}")
    for name, k in rows:
        f = lambda m: f"{r[f'{m}_{k}']:.4f} ({r.get(f'{m}_se_{k}', float('nan')):.4f})"
        print(f"  {name:38s} {f('fe'):>20s} {f('cce'):>20s}")
    print(f"  {'theta_E/Theta':38s} {r['fe_theta_E_share']:>20.3f} {r['cce_theta_E_share']:>20.3f}")
    for k in ("lnPy", "lnEI", "lnCI"):
        print(f"  {'CD statistic, ' + k:38s} {r[f'fe_CD_{k}']:>20.2f} {r[f'cce_CD_{k}']:>20.2f}")
        print(f"  {'mean |rho|, ' + k:38s} {r[f'fe_mean_abs_rho_{k}']:>20.3f} {r[f'cce_mean_abs_rho_{k}']:>20.3f}")


# ---------------------------------------------------------------------------
# Synthetic check: a random-walk common factor correlated with income
# ---------------------------------------------------------------------------
def synthetic_panel(seed: int = 11, countries: int = 80):
    rng = np.random.default_rng(seed)
    years = np.arange(1965, 2023)
    t_all = years - 1990
    f = np.cumsum(rng.normal(0, 0.03, len(years)))           # I(1) common factor
    truth = np.array([1.0, 0.12, 80.0, 15.0, 0.005, 0.09])
    te, tc, ge, gc, ae, ac = truth
    rows = []
    for i in range(countries):
        lam_y, lam_e, lam_c = rng.normal(1.0, 0.5, 3)
        y0 = np.exp(rng.uniform(np.log(2), np.log(25)))
        gy = rng.uniform(0.008, 0.035)
        ln_y = np.log(y0) + gy * (years - 1965) + lam_y * f
        y = np.exp(ln_y)
        z = np.log(y + ge * np.exp(-ae * t_all) + gc * np.exp(-ac * t_all))
        a_e, a_c = rng.normal(0, 0.2, 2)
        ln_ei = a_e - te * ae * t_all - te * z + lam_e * f + rng.normal(0, 0.01, len(years))
        ln_ci = a_c - tc * ac * t_all - tc * z + lam_c * f + rng.normal(0, 0.01, len(years))
        for k, yr in enumerate(years):
            rows.append({"iso_code": f"C{i:03d}", "country_id": i, "year": int(yr), "t": float(t_all[k]),
                         "y": y[k], "ln_y": ln_y[k], "ln_EI": ln_ei[k], "ln_CI": ln_ci[k],
                         "ln_py": ln_ei[k] + ln_ci[k]})
    return pd.DataFrame(rows), truth


def self_test() -> None:
    df, truth = synthetic_panel()
    df = add_cross_section_averages(df, ["ln_py", "ln_EI", "ln_CI", "ln_y"])
    print("Synthetic panel with an I(1) common factor that loads on income and both intensities")
    print(f"  truth (theta_E, theta_C): {truth[0]:.3f}, {truth[1]:.3f}")
    for m in ("fe", "cce"):
        r, cov, ee, ec = fit_activity(df, m)
        print(f"  {m:3s}: theta_E {r.x[0]:.3f}, theta_C {r.x[1]:.3f}; CD(lnEI) {cd_statistic(df, ee)[0]:7.2f}")
    r, _, _, _ = fit_activity(df, "cce")
    assert abs(r.x[0] - truth[0]) < 0.1 and abs(r.x[1] - truth[1]) < 0.05, r.x
    print("  CCE recovers theta_E and theta_C.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/owid-co2-data.csv"))
    ap.add_argument("--output", type=Path, default=Path("ekc_robustness_results"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    df = est.prepare_data(args.data)
    med = df.groupby("country_id")["y"].median()
    rich = df[df["country_id"].isin(med[med > 15.0].index)].copy()
    rich["country_id"] = pd.factorize(rich["iso_code"], sort=True)[0]
    results = []
    for label, d in (("All countries", df), ("High income", rich)):
        d = restrict_sample(d)
        d = add_cross_section_averages(d, ["ln_py", "ln_EI", "ln_CI", "ln_y"])
        r = summarise(d, label)
        print_summary(r)
        results.append(r)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output / "robustness_summary.csv", index=False)
    with (args.output / "run_metadata.json").open("w") as f:
        json.dump({"input_file": str(args.data), "sha256": est.sha256_file(args.data),
                   "min_years_per_country": MIN_YEARS}, f, indent=2)
    print(f"\nWrote {args.output / 'robustness_summary.csv'}")


if __name__ == "__main__":
    main()
