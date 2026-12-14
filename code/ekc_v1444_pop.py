"""v14.44: population growth as a control (empirical check only, no model change).

(a) Long differences, 1990-94 to 2018-22 (Table 4, Panel C, given the initial level): annual change
    in ln P, ln(P/y), ln CI and ln EI on income growth, centred initial ln y and the initial level of
    the outcome, without and with annual population growth n over the same years.
(b) Structural equation in long differences (Table 6, Panel C, without constant): the same NLS with
    a term delta * n * years added; time-series margin Theta(g_y + gamma) - g_y at the mean g_y.
(c) Panel, 1990-2022, country and year effects (Table 4, Panel B, given the 1990 level): ln y,
    (ln y)^2, trend x 1990 ln y and trend x 1990 level, without and with population growth over the
    previous five years.
Writes output/v1444_pop.json and a log on stdout.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within, delta
from ekc_models import hinge
from ekc_ivtools import _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
d["lnpop"] = np.log(d.population)
pair = lambda r, k: (float(r.params[k]), float(r.bse[k]))
res = {}


def pm(a, b, cols):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[cols].mean()


# (a) long differences
cols = ["lny", "lnP", "lnPy", "lnCI", "lnEI", "lnpop"]
A, B = pm(1990, 1994, cols), pm(2018, 2022, cols)
yrs = 28.0
D = ((B - A) / yrs).join(A.add_suffix("0")).dropna()
D["g"], D["n"] = D.lny, D.lnpop
D["y0c"] = D.lny0 - D.lny0.mean()
res["n_mean_sd"] = [float(D.n.mean()), float(D.n.std())]
res["corr_n_y0"] = float(np.corrcoef(D.n, D.lny0)[0, 1])
res["longdiff"] = {"N": int(len(D))}
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    D["l0"] = D[y + "0"] - D[y + "0"].mean()
    r0 = sm.OLS(D[y], sm.add_constant(D[["g", "y0c", "l0"]])).fit(cov_type="HC1")
    r1 = sm.OLS(D[y], sm.add_constant(D[["g", "y0c", "l0", "n"]])).fit(cov_type="HC1")
    res["longdiff"][y] = {"without": {k: pair(r0, k) for k in ["g", "y0c", "l0"]} | {"r2": float(r0.rsquared)},
                          "with": {k: pair(r1, k) for k in ["g", "y0c", "l0", "n"]} | {"r2": float(r1.rsquared)}}

# (b) structural long differences
t1, t2 = 2 - 0.0, 30.0   # mid-years 1992 and 2020 relative to 1990
y1, y2 = A.loc[D.index, "lny"].values, B.loc[D.index, "lny"].values
lhs = (B.loc[D.index, "lnPy"] - A.loc[D.index, "lnPy"]).values
n = D.n.values
gy = float(D.g.mean())
res["structural"] = {"N": int(len(D)), "gy": gy}
for lab, withn in [("without", False), ("with", True)]:
    def f(p):
        return (hinge(y2, p[1] - p[2] * t2, p[0], 1.0) - hinge(y1, p[1] - p[2] * t1, p[0], 1.0)
                + (p[3] * n * yrs if withn else 0.0))
    rf = lambda p: lhs - f(p)
    p0 = [1.5, np.log(40), 0.02] + ([0.0] if withn else [])
    p = least_squares(rf, p0, x_scale="jac", max_nfev=20000).x
    e = rf(p)
    h = 1e-6 * np.maximum(1, np.abs(p))
    J = np.column_stack([(rf(p + h[k] * np.eye(len(p))[k]) - rf(p - h[k] * np.eye(len(p))[k])) / (2 * h[k]) for k in range(len(p))])
    Ai = np.linalg.pinv(J.T @ J)
    V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(p))
    res["structural"][lab] = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), ssr=float(e @ e),
                                  margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))


# (c) panel
def fe_ols(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    Ai = np.linalg.pinv(X.T @ X)
    V = Ai @ (S.T @ S) @ Ai * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique())}


d = d.sort_values(["iso_code", "year"])
d["n5"] = d.groupby("iso_code").lnpop.diff(5) / 5
for v in ["lny", "lnP", "lnPy", "lnCI", "lnEI"]:
    m = pm(1988, 1992, [v])[v]
    d["t_" + v + "90"] = d.t * d.iso_code.map(m - m.mean())
s = d[d.year >= 1990].dropna(subset=["t_lny90", "n5"])
res["panel"] = {}
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    base = ["lny", "lny2", "t_lny90", f"t_{y}90"]
    res["panel"][y] = {"without": fe_ols(s, y, base), "with": fe_ols(s, y, base + ["n5"])}

with open(os.path.join(OUT, "v1444_pop.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

f4 = lambda v: "%.4f (%.4f)" % tuple(v)
print("population growth, mean and sd:", res["n_mean_sd"], "corr with initial ln y:", round(res["corr_n_y0"], 3))
print("\n(a) Long differences, N =", res["longdiff"]["N"])
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    o = res["longdiff"][y]
    print(y, "y0 without", f4(o["without"]["y0c"]), "| y0 with", f4(o["with"]["y0c"]), "| n", f4(o["with"]["n"]), "| g with", f4(o["with"]["g"]))
print("\n(b) Structural long differences, gy", round(gy, 4))
for lab in ["without", "with"]:
    o = res["structural"][lab]
    print(lab, "p", [round(x, 4) for x in o["p"]], "se", [round(x, 4) for x in o["se"]], "margin", [round(x, 4) for x in o["margin"]])
print("\n(c) Panel 1990-2022")
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    o = res["panel"][y]
    print(y, "t_y90 without", f4(o["without"]["t_lny90"]), "| with", f4(o["with"]["t_lny90"]), "| n5", f4(o["with"]["n5"]), "n", o["with"]["n"], "N", o["with"]["N"])
