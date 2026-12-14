"""v14.49 check: other drivers as shifters of the threshold location (structural, not reduced form).

Structural equation in long differences (tau = 1), as Table 6, Panel C:
  d ln(P/y)_i = H(ln y_i2, m_i2) - H(ln y_i1, m_i1) [+ c * years],
  H(ln y, m) = Theta * softplus(ln y - m) (hinge in ekc_models),
  m_it = mu - gamma * t - psi' x_it.
Shifters x (centred on the common sample):
  ind   industry share of GDP, period mean (time-varying: 1990-94 and 2018-22)
  fc    V-Dem fiscal capacity, period mean (time-varying)
  pump  log gasoline price, 1998-2006 mean (fixed)
  fos   log(1 + fossil production per person, MWh), 1990-94 (fixed)
A positive psi lowers the threshold (more activities in use). Margin M = Theta(g_y + gamma) - g_y,
the same expression as in the paper; shifters that change over time add psi' dx/dt to the
effective rate, reported separately as M_total = Theta(g_y + gamma + psi' mean dx/dt) - g_y.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import delta
from ekc_models import hinge

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
ind = pd.read_csv(os.path.join(DATA, "gapminder_industry_percent_of_gdp.csv"))
ind["iso_code"] = ind.geo.str.upper()
d = d.merge(ind.rename(columns={"time": "year", "industry_percent_of_gdp": "ind"})[["iso_code", "year", "ind"]], on=["iso_code", "year"], how="left")
d["ind"] = d.ind / 100
v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
d = d.merge(v[["iso_code", "year", "v2stfisccap"]].rename(columns={"v2stfisccap": "fc"}), on=["iso_code", "year"], how="left")
pp = pd.read_csv(os.path.join(DATA, "gapminder_pump_price_gasoline.csv"))
pp["iso_code"] = pp.geo.str.upper()
pump = np.log(pp[(pp.time >= 1998) & (pp.time <= 2006)].groupby("iso_code").pump_price_for_gasoline_us_per_liter.mean())
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year", "coal_production", "gas_production", "oil_production", "population"]]
e = e[e.iso_code.notna()].copy()
e["fos"] = (e[["coal_production", "gas_production", "oil_production"]].fillna(0).sum(axis=1) * 1e6 / e.population).replace([np.inf, -np.inf], np.nan)
fos = np.log1p(e[(e.year >= 1990) & (e.year <= 1994)].groupby("iso_code").fos.mean())

pm = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnPy", "ind", "fc"]].mean()
A, B = pm(1990, 1994), pm(2018, 2022)
D = A.join(B, lsuffix="1", rsuffix="2")
D["pump"], D["fos"] = pump.reindex(D.index), fos.reindex(D.index)
D = D.replace([np.inf, -np.inf], np.nan).dropna()
yrs, t1, t2 = 28.0, 2.0, 30.0
for c in ["ind", "fc"]:
    mu_ = D[[c + "1", c + "2"]].values.mean()
    D[c + "1"] -= mu_; D[c + "2"] -= mu_
for c in ["pump", "fos"]:
    D[c] -= D[c].mean()
gy = float(((D.lny2 - D.lny1) / yrs).mean())
lhs, y1, y2 = (D.lnPy2 - D.lnPy1).values, D.lny1.values, D.lny2.values
res = {"N": int(len(D)), "gy": gy}

SPECS = {"none": [], "industry": ["ind"], "fiscal": ["fc"], "price": ["pump"], "fossil": ["fos"],
         "three": ["ind", "pump", "fos"], "all": ["ind", "fc", "pump", "fos"]}


def X12(names):
    X1 = np.column_stack([D[n + "1"] if n in ("ind", "fc") else D[n] for n in names]) if names else np.zeros((len(D), 0))
    X2 = np.column_stack([D[n + "2"] if n in ("ind", "fc") else D[n] for n in names]) if names else np.zeros((len(D), 0))
    return X1, X2


for const in [False, True]:
    for lab, names in SPECS.items():
        X1, X2 = X12(names)
        k = len(names)
        dx = (X2 - X1).mean(axis=0) / yrs if k else np.zeros(0)

        def f(p):
            psi = p[3:3 + k]
            m1 = p[1] - p[2] * t1 - (X1 @ psi if k else 0.0)
            m2 = p[1] - p[2] * t2 - (X2 @ psi if k else 0.0)
            return hinge(y2, m2, p[0], 1.0) - hinge(y1, m1, p[0], 1.0) + (p[3 + k] * yrs if const else 0.0)
        rf = lambda p: lhs - f(p)
        best = None
        for th0 in [0.8, 1.5, 2.5]:
            for mu0 in [np.log(10), np.log(40)]:
                p0 = [th0, mu0, 0.02] + [0.0] * k + ([0.0] if const else [])
                r = least_squares(rf, p0, x_scale="jac", max_nfev=40000)
                if best is None or r.cost < best.cost:
                    best = r
        p = best.x
        e_ = rf(p)
        h = 1e-6 * np.maximum(1, np.abs(p))
        J = np.column_stack([(rf(p + h[j] * np.eye(len(p))[j]) - rf(p - h[j] * np.eye(len(p))[j])) / (2 * h[j]) for j in range(len(p))])
        Ai = np.linalg.pinv(J.T @ J)
        V = Ai @ (J.T * e_ ** 2) @ J @ Ai * len(e_) / (len(e_) - len(p))
        se = np.sqrt(np.diag(V))
        out = dict(names=names, p=p.tolist(), se=se.tolist(), ssr=float(e_ @ e_),
                   theta=[float(p[0]), float(se[0])], gamma=[float(p[2]), float(se[2])],
                   psi={n: [float(p[3 + j]), float(se[3 + j])] for j, n in enumerate(names)},
                   margin=list(delta(lambda q: q[0] * (gy + q[2]) - gy, p, V)))
        if k and np.any(dx != 0):
            out["margin_total"] = list(delta(lambda q: q[0] * (gy + q[2] + q[3:3 + k] @ dx) - gy, p, V))
            out["mean_dx_per_year"] = dict(zip(names, dx.tolist()))
        res[lab + ("_const" if const else "")] = out

with open(os.path.join(OUT, "v1449_shifters.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print("N", res["N"], "gy", round(gy, 4))
for key, o in res.items():
    if not isinstance(o, dict):
        continue
    print(key.ljust(15), "Theta %.3f (%.3f)  gamma %.4f (%.4f)  M %.4f (%.4f)" % (*o["theta"], *o["gamma"], *o["margin"]),
          ("M_total %.4f (%.4f)" % tuple(o["margin_total"])) if "margin_total" in o else "",
          {n: "%.3f (%.3f)" % tuple(v) for n, v in o["psi"].items()}, "SSR %.3f" % o["ssr"])
