#!/usr/bin/env python3
"""Estimate the EKC intensity equations reported in KI_EKC_v10.tex.

Panels reproduced
-----------------
A. Common activation-cost trend, nonlinear within-country least squares:
       ln(CO2/GDP)_it = alpha_i - Theta*gamma*t
                        - Theta*ln(y_it + gbar0*exp(-gamma*t)) + e_it
   (the sum of manuscript equations est_EI_trend and est_CI_trend)
B. Cross-section/year effects and the within/between decomposition.
C. Joint activity-specific energy- and carbon-intensity equations:
       ln(EI)_it = alpha_iE - thetaE*gammaE*t
                   - thetaE*ln(y_it + gE0*exp(-gammaE*t)
                                   + gC0*exp(-gammaC*t)) + u_it
       ln(CI)_it = alpha_iC - thetaC*gammaC*t
                   - thetaC*ln(y_it + gE0*exp(-gammaE*t)
                                   + gC0*exp(-gammaC*t)) + v_it

The code uses country-demeaned residuals to absorb fixed effects and country-
clustered sandwich standard errors. A country-cluster bootstrap re-estimates
Panel A and the country-effect/mean-income slope in Panel B.

Input
-----
The legacy OWID CO2 CSV with columns:
    country, iso_code, year, co2, gdp, population,
    primary_energy_consumption
The CSV is the pre-November-2026 OWID release using the substitution-method
primary-energy series, consistent with the manuscript's variable definition.

Important
---------
The empirical results in the manuscript are not silently treated as reproduced
unless this script is run on the exact archived dataset used to produce them.
The --download option retrieves the public legacy OWID file; record its SHA256
in the run log to freeze the exact input version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OWID_LEGACY_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
REQUIRED = ["country", "iso_code", "year", "co2", "gdp", "population", "primary_energy_consumption"]
T0 = 1990
START_YEAR = 1965
END_YEAR = 2022


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_owid(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(OWID_LEGACY_URL, headers={"User-Agent": "KI-EKC-replication/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def prepare_data(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}. Found: {list(raw.columns)}")
    df = raw[REQUIRED].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in ["co2", "gdp", "population", "primary_energy_consumption"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["year"].between(START_YEAR, END_YEAR)].copy()
    # Keep country observations; drop OWID regional/aggregate rows.
    df = df[df["iso_code"].notna() & ~df["iso_code"].astype(str).str.startswith("OWID_")]
    df = df.dropna(subset=["country", "iso_code", "year", "co2", "gdp", "population", "primary_energy_consumption"])
    df = df[(df["co2"] > 0) & (df["gdp"] > 0) & (df["population"] > 0) & (df["primary_energy_consumption"] > 0)]
    df["year"] = df["year"].astype(int)
    # Income is expressed in thousands of 2011 international dollars.
    df["y"] = df["gdp"] / df["population"] / 1000.0
    # Absolute scaling of EI and CI is absorbed by country fixed effects.
    df["ln_y"] = np.log(df["y"])
    df["ln_py"] = np.log(df["co2"] / df["gdp"])
    df["ln_EI"] = np.log(df["primary_energy_consumption"] / df["gdp"])
    df["ln_CI"] = np.log(df["co2"] / df["primary_energy_consumption"])
    df["t"] = df["year"] - T0
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "ln_y", "ln_py", "ln_EI", "ln_CI"])
    df = df.sort_values(["iso_code", "year"]).reset_index(drop=True)
    # Remove singletons because country-demeaning leaves no identifying variation.
    counts = df.groupby("iso_code")["year"].transform("size")
    df = df[counts >= 2].copy().reset_index(drop=True)
    df["country_id"] = pd.factorize(df["iso_code"], sort=True)[0]
    return df


def demean(x: np.ndarray, groups: np.ndarray, n_groups: Optional[int] = None) -> np.ndarray:
    x = np.asarray(x, float)
    groups = np.asarray(groups, int)
    if n_groups is None:
        n_groups = int(groups.max()) + 1
    if x.ndim == 1:
        sums = np.bincount(groups, weights=x, minlength=n_groups)
        counts = np.bincount(groups, minlength=n_groups)
        means = sums / np.maximum(counts, 1)
        return x - means[groups]
    out = np.empty_like(x)
    counts = np.bincount(groups, minlength=n_groups).astype(float)
    for j in range(x.shape[1]):
        sums = np.bincount(groups, weights=x[:, j], minlength=n_groups)
        out[:, j] = x[:, j] - (sums / np.maximum(counts, 1))[groups]
    return out


def cluster_covariance(jac: np.ndarray, resid: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Country-clustered sandwich covariance for an NLS score/Jacobian."""
    jac = np.asarray(jac, float)
    resid = np.asarray(resid, float)
    groups = np.asarray(groups, int)
    bread = np.linalg.pinv(jac.T @ jac)
    scores = np.zeros((int(groups.max()) + 1, jac.shape[1]))
    np.add.at(scores, groups, jac * resid[:, None])
    meat = scores.T @ scores
    G = scores.shape[0]
    n, k = jac.shape
    correction = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    return correction * bread @ meat @ bread


def ols_cluster(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y - x @ b
    cov = cluster_covariance(x, u, groups)
    return b, cov


@dataclass
class CommonFit:
    theta: float
    gbar0: float
    gamma: float
    covariance: np.ndarray
    se: np.ndarray
    alpha: Dict[int, float]
    residual: np.ndarray
    model: np.ndarray
    result: object
    df: pd.DataFrame


def fit_common(df: pd.DataFrame, max_nfev: int = 3000) -> CommonFit:
    y = df["y"].to_numpy(float)
    t = df["t"].to_numpy(float)
    obs = df["ln_py"].to_numpy(float)
    group = df["country_id"].to_numpy(int)
    ng = int(group.max()) + 1

    def model(p):
        theta, gbar0, gamma = p
        gbar_t = gbar0 * np.exp(-gamma * t)
        # The trend term -Theta*gamma*t comes from theta_j*ln(g_jt) in the
        # intensity equations; omitting it misspecifies Panel A.
        return -theta * gamma * t - theta * np.log(y + gbar_t)

    def fun(p):
        return demean(obs - model(p), group, ng)

    x0 = np.array([1.5, 80.0, 0.02])
    lb = np.array([0.02, 1e-4, 0.0])
    ub = np.array([5.0, 5000.0, 0.25])
    res = least_squares(fun, x0, bounds=(lb, ub), x_scale="jac", max_nfev=max_nfev,
                        ftol=1e-11, xtol=1e-11, gtol=1e-9)
    m = model(res.x)
    resid = demean(obs - m, group, ng)
    cov = cluster_covariance(res.jac, resid, group)
    # Recover country effects in the original level equation.
    raw_resid = obs - m
    alpha = {}
    for cid, val in df.assign(_r=raw_resid).groupby("country_id")["_r"].mean().items():
        alpha[int(cid)] = float(val)
    return CommonFit(float(res.x[0]), float(res.x[1]), float(res.x[2]), cov,
                     np.sqrt(np.maximum(np.diag(cov), 0)), alpha, resid, m, res, df)


def mean_income_growth(df: pd.DataFrame) -> float:
    rates = []
    for _, g in df.groupby("country_id"):
        tt = g["year"].to_numpy(float)
        yy = g["ln_y"].to_numpy(float)
        if len(g) >= 3 and np.ptp(tt) > 0:
            slope = np.polyfit(tt, yy, 1)[0]
            rates.append(slope)
    if not rates:
        raise ValueError("Cannot calculate mean income growth: insufficient country time series")
    return float(np.mean(rates))


def turning_threshold_common(fit: CommonFit, gy: float, year: int = 2022) -> Tuple[float, float]:
    theta, g0, gamma = fit.theta, fit.gbar0, fit.gamma
    t = year - T0
    denom = theta * (gy + gamma) - gy
    if denom <= 0:
        return np.nan, np.nan
    gbar_t = g0 * np.exp(-gamma * t)
    value = gy * gbar_t / denom
    grad = np.array([
        -gy * gbar_t * (gy + gamma) / denom**2,
        gy * np.exp(-gamma * t) / denom,
        gy * gbar_t * (gy * t * denom - theta * gy * t) / denom**2
    ])
    # Use finite-difference gradient for robustness (the expression above is analytic except
    # for parameter interactions, so compute directly with a central difference).
    p = np.array([theta, g0, gamma], float)
    def f(z):
        th, gg, ga = z
        d = th * (gy + ga) - gy
        return gy * gg * np.exp(-ga * t) / d
    for j in range(3):
        h = 1e-6 * max(1.0, abs(p[j]))
        zp, zm = p.copy(), p.copy(); zp[j] += h; zm[j] -= h
        grad[j] = (f(zp) - f(zm)) / (2 * h)
    se = float(np.sqrt(max(grad @ fit.covariance @ grad, 0)))
    return float(value), se


def fit_activity_specific(df: pd.DataFrame, max_nfev: int = 6000, starts: int = 3):
    y = df["y"].to_numpy(float)
    t = df["t"].to_numpy(float)
    obs_e = df["ln_EI"].to_numpy(float)
    obs_c = df["ln_CI"].to_numpy(float)
    group = df["country_id"].to_numpy(int)
    ng = int(group.max()) + 1

    def models(p):
        th_e, th_c, ge0, gc0, ga_e, ga_c = p
        ge_t = ge0 * np.exp(-ga_e * t)
        gc_t = gc0 * np.exp(-ga_c * t)
        gsum = ge_t + gc_t
        me = -th_e * ga_e * t - th_e * np.log(y + gsum)
        mc = -th_c * ga_c * t - th_c * np.log(y + gsum)
        return me, mc

    def fun(p):
        me, mc = models(p)
        re = demean(obs_e - me, group, ng)
        rc = demean(obs_c - mc, group, ng)
        return np.concatenate([re, rc])

    lb = np.array([0.005, 0.001, 1e-4, 1e-4, 0.0, 0.0])
    ub = np.array([5.0, 5.0, 5000.0, 5000.0, 0.25, 0.25])
    guesses = [
        np.array([1.0, 0.05, 80.0, 15.0, 0.005, 0.09]),
        np.array([1.0, 0.08, 65.0, 30.0, 0.01, 0.07]),
        np.array([1.2, 0.10, 90.0, 5.0, 0.0, 0.10]),
    ][:max(1, starts)]
    best = None
    for x0 in guesses:
        res = least_squares(fun, x0, bounds=(lb, ub), x_scale="jac", max_nfev=max_nfev,
                            ftol=1e-10, xtol=1e-10, gtol=1e-8)
        if best is None or np.dot(res.fun, res.fun) < np.dot(best.fun, best.fun):
            best = res
    me, mc = models(best.x)
    re = demean(obs_e - me, group, ng)
    rc = demean(obs_c - mc, group, ng)
    resid = np.concatenate([re, rc])
    # Country clusters are stacked across the two equations.
    stacked_groups = np.concatenate([group, group])
    cov = cluster_covariance(best.jac, resid, stacked_groups)
    return best, cov, np.sqrt(np.maximum(np.diag(cov), 0)), resid


def delta_se(fun, p: np.ndarray, covariance: np.ndarray) -> Tuple[float, float]:
    value = float(fun(p))
    grad = np.zeros_like(p, dtype=float)
    for j in range(len(p)):
        h = 1e-5 * max(1.0, abs(p[j]))
        zp, zm = p.copy(), p.copy()
        zp[j] += h; zm[j] -= h
        grad[j] = (fun(zp) - fun(zm)) / (2 * h)
    return value, float(np.sqrt(max(grad @ covariance @ grad, 0)))


def activity_threshold(p: np.ndarray, gy: float, year: int = 2022) -> float:
    th_e, th_c, ge0, gc0, ga_e, ga_c = p
    t = year - T0
    ge_t = ge0 * np.exp(-ga_e * t)
    gc_t = gc0 * np.exp(-ga_c * t)
    gsum = ge_t + gc_t
    theta = th_e + th_c
    d = th_e * (gy + ga_e) + th_c * (gy + ga_c) - gy
    if d <= 0:
        return np.nan
    n = gy * gsum + theta * (ga_e * ge_t + ga_c * gc_t) - gsum * (th_e * ga_e + th_c * ga_c)
    return float(n / d)


def country_bootstrap_panel(df: pd.DataFrame, B: int, gy: float, seed: int = 20261120):
    """Country-cluster bootstrap for Panel B derived quantities.

    Each resampled country is assigned a fresh fixed-effect identifier. Every
    draw re-estimates the common-rate Panel A parameters, the year-FE
    cross-country slope, and the country-effect/mean-income gradient. This
    propagates uncertainty into the within elasticity and both comparisons.
    """
    rng = np.random.default_rng(seed)
    ids = np.sort(df["country_id"].unique())
    rows = []
    grouped = {int(cid): g.copy() for cid, g in df.groupby("country_id")}
    for b in range(B):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        chunks = []
        for new_id, old_id in enumerate(sampled):
            g = grouped[int(old_id)].copy()
            g["country_id"] = new_id
            chunks.append(g)
        boot = pd.concat(chunks, ignore_index=True)
        try:
            f = fit_common(boot, max_nfev=1200)
            cross_slope, _ = fit_panel_b(boot)
            within = -f.theta * boot["y"].to_numpy(float) / (
                boot["y"].to_numpy(float)
                + f.gbar0 * np.exp(-f.gamma * boot["t"].to_numpy(float))
            )
            alpha_tbl = pd.DataFrame({
                "country_id": list(f.alpha.keys()),
                "alpha": list(f.alpha.values()),
            })
            mean_y = boot.groupby("country_id")["ln_y"].mean().rename("mean_ln_y").reset_index()
            z = alpha_tbl.merge(mean_y, on="country_id", how="inner")
            x = np.column_stack([np.ones(len(z)), z["mean_ln_y"].to_numpy(float)])
            delta = float(np.linalg.lstsq(x, z["alpha"].to_numpy(float), rcond=None)[0][1])
            within_mean = float(np.mean(within))
            rows.append({
                "within_mean": within_mean,
                "delta": delta,
                "cross_slope": float(cross_slope),
                "within_plus_delta": within_mean + delta,
                "within_plus_delta_minus_cross": within_mean + delta - cross_slope,
            })
        except Exception:
            continue
        if (b + 1) % max(1, B // 10) == 0:
            print(f"  bootstrap {b+1}/{B}; successful={len(rows)}", flush=True)
    if len(rows) < max(20, int(0.8 * B)):
        raise RuntimeError(f"Only {len(rows)} of {B} bootstrap replications succeeded")
    boot_df = pd.DataFrame(rows)
    summary = {}
    for col in boot_df.columns:
        summary[f"{col}_bootstrap_mean"] = float(boot_df[col].mean())
        summary[f"{col}_bootstrap_se"] = float(boot_df[col].std(ddof=1))
        summary[f"{col}_bootstrap_p025"] = float(boot_df[col].quantile(0.025))
        summary[f"{col}_bootstrap_p975"] = float(boot_df[col].quantile(0.975))
    summary["bootstrap_successful_draws"] = int(len(boot_df))
    return summary, boot_df


def fit_panel_b(df: pd.DataFrame) -> Tuple[float, float]:
    y = demean(df["ln_y"].to_numpy(float), df["year"].astype("category").cat.codes.to_numpy())
    z = demean(df["ln_py"].to_numpy(float), df["year"].astype("category").cat.codes.to_numpy())
    groups = df["country_id"].to_numpy(int)
    b, cov = ols_cluster(z, np.column_stack([np.ones(len(y)), y]), groups)
    return float(b[1]), float(np.sqrt(max(cov[1, 1], 0)))


def between_intensity_slopes(df: pd.DataFrame) -> dict:
    """Between-country slopes of mean ln EI and mean ln CI on mean ln y (Section 8).

    Standard errors are heteroskedasticity-robust (HC1); with one observation
    per country this equals clustering by country.
    """
    m = df.groupby("country_id")[["ln_y", "ln_EI", "ln_CI"]].mean()
    x = np.column_stack([np.ones(len(m)), m["ln_y"].to_numpy(float)])
    ids = np.arange(len(m))
    out = {}
    for col, key in [("ln_EI", "between_slope_ln_EI"), ("ln_CI", "between_slope_ln_CI")]:
        b, cov = ols_cluster(m[col].to_numpy(float), x, ids)
        out[key] = float(b[1])
        out[f"se_{key}"] = float(np.sqrt(max(cov[1, 1], 0)))
    return out


def emissions_trend_table(df: pd.DataFrame, threshold_k: float,
                          start: int = 2010, end: int = 2022) -> pd.DataFrame:
    """Table 8: trends in log CO2 per person over start-end, grouped by mean income.

    The trend is the OLS slope of ln(CO2/population) on year, in per cent a year.
    Countries need at least three observations in the window.
    """
    w = df[df["year"].between(start, end)].copy()
    w["ln_pc"] = np.log(w["co2"] / w["population"])
    rows = []
    for iso, g in w.groupby("iso_code"):
        if len(g) < 3:
            continue
        slope = np.polyfit(g["year"].to_numpy(float), g["ln_pc"].to_numpy(float), 1)[0]
        rows.append({"iso_code": iso, "mean_income": float(g["y"].mean()), "trend_pct": 100 * slope})
    c = pd.DataFrame(rows)
    cut = round(threshold_k, 1)
    edges = [-np.inf, 5, 10, cut, 25, 40, np.inf]
    labels = ["Below 5", "5-10", f"10-{cut:g}", f"{cut:g}-25", "25-40", "Above 40"]
    c["group"] = pd.cut(c["mean_income"], edges, labels=labels, right=False)
    tab = c.groupby("group", observed=False).agg(
        countries=("trend_pct", "size"),
        falling_pct=("trend_pct", lambda s: 100 * float((s < 0).mean())),
        mean_trend_pct=("trend_pct", "mean")).reset_index()
    above = c["mean_income"] >= cut
    tab.attrs["summary"] = {
        "threshold_k": cut,
        "countries_above": int(above.sum()),
        "falling_pct_above": 100 * float((c.loc[above, "trend_pct"] < 0).mean()),
        "countries_below": int((~above).sum()),
        "falling_pct_below": 100 * float((c.loc[~above, "trend_pct"] < 0).mean()),
    }
    return tab


def report_sample(label: str, df: pd.DataFrame, bootstrap: int, seed: int, run_activity: bool = True, max_nfev: int = 6000) -> dict:
    fit = fit_common(df, max_nfev=max_nfev)
    gy = mean_income_growth(df)
    theta, g0, gamma = fit.theta, fit.gbar0, fit.gamma
    margin, margin_se = delta_se(lambda p: p[0] * (gy + p[2]) - gy,
                                 np.array([theta, g0, gamma]), fit.covariance)
    yturn, yturn_se = delta_se(lambda p: p[1] / (p[0] - 1) if p[0] > 1 else np.nan,
                               np.array([theta, g0, gamma]), fit.covariance)
    within_elast = -theta * df["y"].to_numpy() / (df["y"].to_numpy() + g0 * np.exp(-gamma * df["t"].to_numpy()))
    b_slope, b_se = fit_panel_b(df)
    alpha_tbl = pd.DataFrame({"country_id": list(fit.alpha.keys()), "alpha": list(fit.alpha.values())})
    mean_y = df.groupby("country_id")["ln_y"].mean().rename("mean_ln_y").reset_index()
    z = alpha_tbl.merge(mean_y, on="country_id")
    x = np.column_stack([np.ones(len(z)), z["mean_ln_y"].to_numpy()])
    delta_coef = np.linalg.lstsq(x, z["alpha"].to_numpy(), rcond=None)[0]
    delta = float(delta_coef[1])
    bootstrap_stats = {}
    if bootstrap > 0:
        print(f"{label}: country bootstrap ({bootstrap} draws)")
        bootstrap_stats, boot_draws = country_bootstrap_panel(df, bootstrap, gy, seed)
        bootstrap_output = df.attrs.get("bootstrap_output")
        if bootstrap_output is not None:
            bootstrap_output = Path(bootstrap_output)
            bootstrap_output.parent.mkdir(parents=True, exist_ok=True)
            boot_draws.to_csv(bootstrap_output, index=False)
    else:
        boot_draws = None
    cross_elast = 1.0 + b_slope
    ts_common, ts_common_se = turning_threshold_common(fit, gy, 2022)
    between = between_intensity_slopes(df)
    result = {
        "sample": label, "observations": int(len(df)), "countries": int(df["country_id"].nunique()),
        "theta_common": theta, "se_theta_common": float(fit.se[0]),
        "gbar0": g0, "se_gbar0": float(fit.se[1]), "gamma_common": gamma, "se_gamma_common": float(fit.se[2]),
        "mean_income_growth": gy,
        "common_fit_success": bool(fit.result.success),
        "common_fit_cost": float(fit.result.cost),
        "time_series_margin_common": margin, "se_time_series_margin_common": margin_se,
        "cross_section_turning_income_k": yturn, "se_cross_section_turning_income_k": yturn_se,
        "year_fe_slope_ln_py_on_ln_y": b_slope, "se_year_fe_slope": b_se,
        "cross_country_income_elasticity_emissions": cross_elast,
        "mean_within_elasticity_intensity": float(np.mean(within_elast)),
        "country_effect_income_slope_delta": delta,
        "within_plus_delta": float(np.mean(within_elast) + delta),
        "within_plus_delta_minus_cross_slope": float(np.mean(within_elast) + delta - b_slope),
        "common_2022_threshold_k": ts_common, "se_common_2022_threshold_k": ts_common_se,
        **between,
        **bootstrap_stats,
    }
    print(f"\n[{label}] N={len(df):,}; countries={df.country_id.nunique()}")
    for key in ["theta_common", "gbar0", "gamma_common", "mean_income_growth", "time_series_margin_common",
                "cross_section_turning_income_k", "common_2022_threshold_k",
                "year_fe_slope_ln_py_on_ln_y", "cross_country_income_elasticity_emissions",
                "mean_within_elasticity_intensity", "country_effect_income_slope_delta", "within_plus_delta",
                "between_slope_ln_EI", "between_slope_ln_CI"]:
        print(f"  {key:42s} {result[key]: .6f}")
    if bootstrap > 0:
        print(f"  bootstrap SE: within elasticity          {bootstrap_stats['within_mean_bootstrap_se']:.6f}")
        print(f"  bootstrap SE: country-effect slope        {bootstrap_stats['delta_bootstrap_se']:.6f}"
              f"  (95% percentile interval {bootstrap_stats['delta_bootstrap_p025']:.3f} to "
              f"{bootstrap_stats['delta_bootstrap_p975']:.3f})")
        print(f"  bootstrap SE: within + delta              {bootstrap_stats['within_plus_delta_bootstrap_se']:.6f}")
        print(f"  bootstrap SE: gap to cross-section       {bootstrap_stats['within_plus_delta_minus_cross_bootstrap_se']:.6f}")

    if run_activity:
        print(f"\n[{label}] fitting activity-specific joint system")
        res_c, cov_c, se_c, resid_c = fit_activity_specific(df, max_nfev=max_nfev)
        p = res_c.x
        th_e, th_c, ge0, gc0, ga_e, ga_c = p
        gy_as = gy
        d_value, d_se = delta_se(lambda z: z[0]*(gy_as+z[4]) + z[1]*(gy_as+z[5]) - gy_as,
                                 p, cov_c)
        ts_value, ts_se = delta_se(lambda z: activity_threshold(z, gy_as, 2022), p, cov_c)
        result.update({
            "activity_fit_success": bool(res_c.success),
            "activity_fit_cost": float(res_c.cost),
            "activity_fit_nfev": int(res_c.nfev),
            "activity_fit_message": str(res_c.message),
            "theta_E": float(th_e), "se_theta_E": float(se_c[0]),
            "theta_C": float(th_c), "se_theta_C": float(se_c[1]),
            "gE0": float(ge0), "se_gE0": float(se_c[2]),
            "gC0": float(gc0), "se_gC0": float(se_c[3]),
            "gamma_E": float(ga_e), "se_gamma_E": float(se_c[4]),
            "gamma_C": float(ga_c), "se_gamma_C": float(se_c[5]),
            "gamma_E_minus_gamma_C": float(ga_e-ga_c),
            "se_gamma_E_minus_gamma_C": float(np.sqrt(max(cov_c[4,4]+cov_c[5,5]-2*cov_c[4,5], 0))),
            "theta_E_share": float(th_e/(th_e+th_c)),
            "activity_specific_margin_D": d_value, "se_activity_specific_margin_D": d_se,
            "activity_specific_2022_threshold_k": ts_value,
            "se_activity_specific_2022_threshold_k": ts_se,
            "activity_specific_cost_share_E_1990": float(ge0/(ge0+gc0)),
        })
        print(f"  activity optimiser: success={res_c.success}; nfev={res_c.nfev}; cost={res_c.cost:.6g}")
        print("  activity-specific estimates:")
        for k in ["theta_E", "theta_C", "gE0", "gC0", "gamma_E", "gamma_C", "gamma_E_minus_gamma_C",
                  "theta_E_share", "activity_specific_margin_D", "activity_specific_2022_threshold_k"]:
            print(f"    {k:40s} {result[k]: .6f}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("owid-co2-data.csv"), help="legacy OWID CO2 CSV")
    ap.add_argument("--download", action="store_true", help="download the legacy OWID CSV if it is absent")
    ap.add_argument("--bootstrap", type=int, default=999, help="country bootstrap draws for Panel B delta (0 disables)")
    ap.add_argument("--max-nfev", type=int, default=6000)
    ap.add_argument("--output", type=Path, default=Path("ekc_estimation_results"))
    args = ap.parse_args()
    if not args.data.exists():
        if not args.download:
            ap.error(f"Data file not found: {args.data}. Supply --data or use --download.")
        print(f"Downloading {OWID_LEGACY_URL}")
        download_owid(args.data)
    digest = sha256_file(args.data)
    print(f"Input: {args.data}\nSHA256: {digest}")
    df = prepare_data(args.data)
    print(f"Prepared sample: {len(df):,} country-years, {df.country_id.nunique()} countries, "
          f"{df.year.min()}-{df.year.max()}")
    # Preserve the source's high-income definition: country median income > $15,000.
    med = df.groupby("country_id")["y"].median()
    rich_ids = med[med > 15.0].index
    df_rich = df[df["country_id"].isin(rich_ids)].copy()
    # Recode country IDs within the subsample.
    df_rich["country_id"] = pd.factorize(df_rich["iso_code"], sort=True)[0]
    print(f"High-income sample by median income > $15,000: {len(df_rich):,} rows, {df_rich.country_id.nunique()} countries")
    # Reduce bootstrap by using independent seeds for the two samples.
    args.output.mkdir(parents=True, exist_ok=True)
    df.attrs["bootstrap_output"] = args.output / "panel_b_bootstrap_all.csv"
    df_rich.attrs["bootstrap_output"] = args.output / "panel_b_bootstrap_high_income.csv"
    out = []
    out.append(report_sample("All countries", df, args.bootstrap, 20261120, True, args.max_nfev))
    out.append(report_sample("High income", df_rich, args.bootstrap, 20261121, True, args.max_nfev))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(args.output / "estimates_summary.csv", index=False)
    # Table 8 uses the full-sample common-rate 2022 threshold as the split.
    tab8 = emissions_trend_table(df, out[0]["common_2022_threshold_k"])
    tab8.to_csv(args.output / "table8_trends.csv", index=False)
    print("\nTable 8: trends in CO2 per person, 2010-2022, by mean income")
    print(tab8.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("  " + json.dumps(tab8.attrs["summary"]))
    with (args.output / "run_metadata.json").open("w") as f:
        json.dump({"input_file": str(args.data), "sha256": digest, "rows": len(df),
                   "countries": int(df.country_id.nunique()), "years": [int(df.year.min()), int(df.year.max())],
                   "bootstrap_draws": args.bootstrap, "owid_legacy_url": OWID_LEGACY_URL}, f, indent=2)
    print(f"\nWrote {args.output / 'estimates_summary.csv'} and run_metadata.json")

if __name__ == "__main__":
    main()
