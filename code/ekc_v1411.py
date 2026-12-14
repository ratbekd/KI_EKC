"""Two tests that separate the model's time effect from a uniform time trend (v14.11).

Test 1. Is the within-country decline faster where income is higher?
  The model: d ln(P/y)/dt = -Theta*gamma*F_t(ln y), with F the share of activities started,
  rising in income. A uniform time effect (Stern 2004): the same slope at every income.
  (a) Nested structural test: hinge(ln y, m - gamma*t) + delta*t, country effects, tau = 1.
      Model: gamma > 0, delta = 0. Uniform trend: gamma = 0, delta < 0.
  (b) Reduced form: ln(P/y) etc. on ln y, (ln y)^2, t and t x (ln y_i,1990 - mean),
      country effects. Model: interaction negative.
  (c) Separate year effects by tercile of 1990 income (country effects, ln y, (ln y)^2);
      average annual change of each tercile's year effects, 1990-2022.
Test 2. Long differences across countries (1990-94 to 2018-22 means; also 1970-74 start):
  d ln X_i = a + b d ln y_i (+ c ln y_i,0).  a = time effect at zero growth; b = income effect
  over the long run, identified from fast versus slow growers over the same years.
  Robustness: without oil exporters (oil rents > 10% of GDP proxy: oil_co2 share of co2
  above 60% in 1990-94 and income above the median) and without countries under one million.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge
from ekc_ivtools import _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
res = {}

# ------------------------------------------------------------------ Test 1a: nested structural
s = d.dropna(subset=["lnPy"]).copy()
lny, t = s.lny.values, s.t.values
W = Within(s.iso_code)
gy = mean_growth(s)
res["test1a"] = {}
for ycol in ["lnPy", "lnCI", "lnEI"]:
    out = {}
    f0 = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)
    f1 = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * t
    f2 = lambda p: hinge(lny, p[1], p[0], 1.0) + p[2] * t
    for lab, f, p0 in [("model", f0, [1.7, np.log(95), 0.025]), ("nested", f1, [1.7, np.log(95), 0.025, 0.0]),
                       ("uniform_trend", f2, [1.7, np.log(95), -0.01])]:
        r = fit(f, s[ycol].values, p0, W, s.iso_code)
        out[lab] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), ssr=r["ssr"], n=int(r["n"]))
    res["test1a"][ycol] = out

# ------------------------------------------------------------------ Test 1b: interaction
def fe_ols(s, y, xc, fe2=None):
    s = s.dropna(subset=[y] + xc)
    Wx = Within(s.iso_code) if fe2 is None else Within(s.iso_code, s[fe2])
    Y, X = Wx(s[y].values), Wx(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique())}


y90 = d[(d.year >= 1988) & (d.year <= 1992)].groupby("iso_code").lny.mean()
d["lny90"] = d.iso_code.map(y90)
d["lny90c"] = d.lny90 - y90.mean()
d["t_y90"] = d.t * d.lny90c
s = d[d.year >= 1990].dropna(subset=["lny90"])
res["test1b"] = {y: {"linear": fe_ols(s, y, ["lny", "lny2", "t", "t_y90"]),
                     "year_fe": fe_ols(s, y, ["lny", "lny2", "t_y90"], fe2="year")}
                 for y in ["lnPy", "lnCI", "lnEI", "lnP"]}
res["sd_lny90"] = float(y90.std())
# mean-reversion control: initial intensity x trend
for v in ["lnPy", "lnCI", "lnEI"]:
    m90 = d[(d.year >= 1988) & (d.year <= 1992)].groupby("iso_code")[v].mean()
    d[f"t_{v}90"] = d.t * (d.iso_code.map(m90) - m90.mean())
s = d[d.year >= 1990].dropna(subset=["lny90"])
for y in ["lnPy", "lnCI", "lnEI"]:
    res["test1b"][y]["year_fe_reversion"] = fe_ols(s, y, ["lny", "lny2", "t_y90", f"t_{y}90"], fe2="year")

# ------------------------------------------------------------------ Test 1c: tercile year effects
s = d[d.year >= 1990].dropna(subset=["lny90"]).copy()
s["terc"] = pd.qcut(s.lny90, 3, labels=["low", "mid", "high"])
yrs = sorted(s.year.unique())[1:]
res["test1c"] = {}
for ycol in ["lnPy", "lnCI", "lnEI"]:
    cols = []
    for g in ["low", "mid", "high"]:
        for yr in yrs:
            c = f"D_{g}_{yr}"
            s[c] = ((s.terc == g) & (s.year == yr)).astype(float)
            cols.append(c)
    r = fe_ols(s, ycol, cols + ["lny", "lny2"])
    out = {}
    for g in ["low", "mid", "high"]:
        ye = np.array([0.0] + [r[f"D_{g}_{yr}"][0] for yr in yrs])
        slope = np.polyfit(np.array([1990] + yrs), ye, 1)[0]
        out[g] = {"slope_per_year": float(slope), "change_1990_2022": float(ye[-1]),
                  "N": int(s[s.terc == g].iso_code.nunique())}
    # standard error of slope differences via a pooled linear version
    s["t_mid"], s["t_high"] = s.t * (s.terc == "mid"), s.t * (s.terc == "high")
    rr = fe_ols(s, ycol, ["lny", "lny2", "t", "t_mid", "t_high"])
    out["linear_low_t"], out["linear_mid_minus_low"], out["linear_high_minus_low"] = rr["t"], rr["t_mid"], rr["t_high"]
    res["test1c"][ycol] = out

# ------------------------------------------------------------------ Test 2: long differences
def means(a, b):
    g = d[(d.year >= a) & (d.year <= b)].groupby("iso_code")
    return g[["lny", "lnP", "lnPy", "lnCI", "lnEI"]].mean().join(g.population.mean().rename("pop")).join(
        (g.oil_co2.sum() / g.co2.sum()).rename("oilsh"))


def longdiff(a1, b1, a2, b2, drop=None):
    A, B = means(a1, b1), means(a2, b2)
    D = (B - A).join(A.add_suffix("0")).dropna(subset=["lny", "lnP", "lny0"])
    if drop == "oil":
        D = D[~((D.oilsh0 > 0.6) & (D.lny0 > D.lny0.median()))]
    if drop == "small":
        D = D[D.pop0 >= 1e6]
    yrs = (a2 + b2) / 2 - (a1 + b1) / 2
    out = {"N": int(len(D)), "years": yrs, "mean_growth": float(D.lny.mean() / yrs)}
    for ycol in ["lnP", "lnPy", "lnCI", "lnEI"]:
        r1 = sm.OLS(D[ycol] / yrs, sm.add_constant(D.lny / yrs)).fit(cov_type="HC1")
        X2 = sm.add_constant(np.column_stack([D.lny / yrs, D.lny0 - D.lny0.mean()]))
        r2 = sm.OLS(D[ycol].values / yrs, X2).fit(cov_type="HC1")
        out[ycol] = {"a": (float(r1.params.iloc[0]), float(r1.bse.iloc[0])), "b": (float(r1.params.iloc[1]), float(r1.bse.iloc[1])),
                     "with_y0": {"a": (float(r2.params[0]), float(r2.bse[0])), "b": (float(r2.params[1]), float(r2.bse[1])),
                                 "c": (float(r2.params[2]), float(r2.bse[2]))}}
        # model: d lnP/dt = g - Theta F(y0) (g + gamma); with Theta F ~ k0 + k1 y0 the
        # coefficients are b = 1 - k0, e (g x y0) = -k1, c (y0) = -k1 gamma -> gamma = c / e
        y0c = D.lny0 - D.lny0.mean()
        X3 = sm.add_constant(np.column_stack([D.lny / yrs, y0c, (D.lny / yrs) * y0c]))
        r3 = sm.OLS(D[ycol].values / yrs, X3).fit(cov_type="HC1")
        V3 = r3.cov_params()
        cc, ee = r3.params[2], r3.params[3]
        gse = float(np.sqrt((1 / ee) ** 2 * V3[2, 2] + (cc / ee ** 2) ** 2 * V3[3, 3] - 2 * (1 / ee) * (cc / ee ** 2) * V3[2, 3]))
        out[ycol]["interaction"] = {"a": (float(r3.params[0]), float(r3.bse[0])), "b": (float(r3.params[1]), float(r3.bse[1])),
                                    "c": (float(cc), float(r3.bse[2])), "e": (float(ee), float(r3.bse[3])),
                                    "gamma_implied": (float(cc / ee), gse)}
    return out


res["test2"] = {"1990_2022": longdiff(1990, 1994, 2018, 2022),
                "1970_2022": longdiff(1970, 1974, 2018, 2022),
                "1990_2022_no_oil": longdiff(1990, 1994, 2018, 2022, "oil"),
                "1990_2022_no_small": longdiff(1990, 1994, 2018, 2022, "small")}
with open(os.path.join(OUT, "v1411_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
