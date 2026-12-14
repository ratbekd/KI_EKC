"""Territorial versus consumption-based CO2 (v14.4).

Consumption-based CO2 (Global Carbon Budget, via OWID) adds emissions embodied in
imports and removes those embodied in exports. It exists from 1990. All estimates
use the same country-years for both measures, 1990-2022.

  1. Structural emission-intensity equation (tau = 1, and tau free), country effects,
     trend in the activation location; time-series margin Theta (g_y + gamma) - g_y.
  2. Long differences between 1990-94 and 2018-22 means (tau = 1, with and without a
     common constant), as in ekc_unitroot.py.
  3. Cross-country slope of ln P on ln y in 1990-94 and 2018-22 (between estimator).
  4. Linear within-country slope of ln(P/y) on ln y with a trend.
Consumption-based emission intensity is consumption CO2 over GDP; carbon and energy
intensity are not defined for it because energy use is territorial.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
cc = pd.read_csv(os.path.join(DATA, "owid-co2-data.csv"), usecols=["iso_code", "year", "consumption_co2"])
d = d.drop(columns=[c for c in ["consumption_co2"] if c in d]).merge(cc, on=["iso_code", "year"], how="left")
d = d[(d.year >= 1990) & (d.consumption_co2 > 0)].copy()
d["lnPy_cons"] = np.log(d.consumption_co2 / d.gdp)
d["lnP_cons"] = np.log(d.consumption_co2 / d.population)
d["lnPy_terr"] = d.lnPy
d["lnP_terr"] = d.lnP
res = {"n": int(len(d)), "countries": int(d.iso_code.nunique()),
       "years": [int(d.year.min()), int(d.year.max())],
       "net_import_share_2022_highincome": None}
gy = mean_growth(d)
res["gy"] = gy
hi = d.groupby("iso_code").y.transform("median") > 15
x = d[hi & (d.year == 2022)]
res["net_import_share_2022_highincome"] = float((x.consumption_co2.sum() - x.co2.sum()) / x.co2.sum())


def structural(s, ycol, tau_free):
    lny, t = s.lny.values, s.t.values
    W = Within(s.iso_code)
    if tau_free:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], np.exp(p[3]))
        r = fit(f, s[ycol].values, [1.0, np.log(40), 0.025, 0.0], W, s.iso_code,
                bounds=([0, -5, -0.2, np.log(0.05)], [8, 9, 0.4, np.log(10)]))
    else:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)
        r = fit(f, s[ycol].values, [1.7, np.log(95), 0.025], W, s.iso_code)
    p, V = r["p"], r["V"]
    return dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(),
                margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))


def long_diff(ycol, a1=1990, b1=1994, a2=2018, b2=2022):
    m = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[[ycol, "lny"]].mean()
    D = m(a1, b1).join(m(a2, b2), lsuffix="1", rsuffix="2").dropna()
    t1, t2 = (a1 + b1) / 2 - 1990, (a2 + b2) / 2 - 1990
    yrs = t2 - t1
    g = float(((D.lny2 - D.lny1) / yrs).mean())
    lhs, y1, y2 = (D[ycol + "2"] - D[ycol + "1"]).values, D.lny1.values, D.lny2.values
    out = {"N": len(D), "gy": g}
    for const in [False, True]:
        def rf(p):
            c = p[3] * yrs if const else 0.0
            return lhs - (hinge(y2, p[1] - p[2] * t2, p[0], 1.0) - hinge(y1, p[1] - p[2] * t1, p[0], 1.0) + c)
        p0 = [1.5, np.log(40), 0.02] + ([0.0] if const else [])
        p = least_squares(rf, p0, x_scale="jac", max_nfev=20000).x
        e = rf(p)
        h = 1e-6 * np.maximum(1, np.abs(p))
        J = np.column_stack([(rf(p + h[k] * np.eye(len(p))[k]) - rf(p - h[k] * np.eye(len(p))[k])) / (2 * h[k])
                             for k in range(len(p))])
        A = np.linalg.pinv(J.T @ J)
        V = A @ (J.T * e ** 2) @ J @ A * len(e) / (len(e) - len(p))
        out["const" if const else "no_const"] = dict(
            p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(),
            margin=delta(lambda q: q[0] * (g + q[2]) - g, p, V))
    return out


def between(ycol, a, b):
    m = d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[[ycol, "lny"]].mean()
    r = sm.OLS(m[ycol], sm.add_constant(m.lny)).fit(cov_type="HC1")
    r2 = sm.OLS(m[ycol], sm.add_constant(np.column_stack([m.lny, m.lny ** 2]))).fit(cov_type="HC1")
    return dict(slope=(float(r.params["lny"]), float(r.bse["lny"])), N=int(len(m)),
                quad=[(float(r2.params.iloc[k]), float(r2.bse.iloc[k])) for k in [1, 2]])


def within_linear(ycol):
    W = Within(d.iso_code)
    Y, X = W(d[ycol].values), W(d[["lny", "t"]].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    _, ci = np.unique(d.iso_code.values, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, q] * e, G) for q in range(2)])
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return dict(lny=(float(b[0]), float(np.sqrt(V[0, 0]))), t=(float(b[1]), float(np.sqrt(V[1, 1]))))


for m in ["terr", "cons"]:
    res[m] = {"structural_tau1": structural(d, "lnPy_" + m, False),
              "structural_taufree": structural(d, "lnPy_" + m, True),
              "long_diff": long_diff("lnPy_" + m),
              "between_lnP_1990_94": between("lnP_" + m, 1990, 1994),
              "between_lnP_2018_22": between("lnP_" + m, 2018, 2022),
              "within_linear": within_linear("lnPy_" + m)}

with open(os.path.join(OUT, "consumption_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
