"""Direct clean-energy cost data (v14.1).

Sources (Our World in Data archive on GitHub, owid/owid-datasets):
  Solar PV module price, 2019 USD per W, 1976-2019 (Lafond et al. 2017 and IRENA)
  IRENA (2020) renewable power generation costs: world onshore wind LCOE, 1983-2019

Uses:
  1. Structural emission-intensity equation (tau = 1, country FE) with the activation
     location moving with the log module price instead of a trend, 1990-2019.
  2. Exposure design: pre-2000 fossil electricity share x log cost, with country and
     year fixed effects, an exposure-specific trend, ln y and (ln y)^2, 1965-2019
     (cost interaction set to its 1990 value before 1990, so it is identified after 1990).
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))

pv = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
pv = pv[pv.Entity == "World"][["Year", "Unit cost"]].rename(columns={"Year": "year", "Unit cost": "pv_price"})
ir = pd.read_csv(os.path.join(DATA, "owid_irena_renewable_costs_2020.csv"))
ir = ir[ir.Entity == "World"][["Year", "Onshore wind LCOE (2019 USD/kWh)"]]
ir = ir.rename(columns={"Year": "year", "Onshore wind LCOE (2019 USD/kWh)": "wind_lcoe"}).dropna()
d = d.merge(pv, on="year", how="left").merge(ir, on="year", how="left")
lp90 = np.log(pv.set_index("year").pv_price[1990])
lw90 = np.log(ir.set_index("year").wind_lcoe[1990])
d["dlnpv"] = np.log(d.pv_price) - lp90          # falls over time
d["dlnwind"] = np.log(d.wind_lcoe) - lw90
res = {"pv_price_1990": float(np.exp(lp90)), "pv_price_2019": float(pv.set_index("year").pv_price[2019]),
       "wind_lcoe_1990": float(np.exp(lw90)), "wind_lcoe_2019": float(ir.set_index("year").wind_lcoe[2019])}

# 1. structural equation with the module price
s = d[(d.year >= 1990) & (d.year <= 2019)].copy()
gy = mean_growth(s)
lny, t, k = s.lny.values, s.t.values, s.dlnpv.values
W = Within(s.iso_code)
gk = float(-(np.log(res["pv_price_2019"]) - lp90) / 29)   # yearly fall in log price
res["pv_yearly_decline"] = gk
for lab, f, p0 in [("trend", lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0), [1.5, np.log(30), 0.01]),
                   ("pv", lambda p: hinge(lny, p[1] + p[2] * k, p[0], 1.0), [1.5, np.log(30), 0.05]),
                   ("both", lambda p: hinge(lny, p[1] + p[2] * k - p[3] * t, p[0], 1.0), [1.5, np.log(30), 0.05, 0.0])]:
    r = fit(f, s.lnPy.values, p0, W, s.iso_code)
    p, V = r["p"], r["V"]
    out = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), ssr=r["ssr"], n=len(s))
    if lab == "pv":
        out["gamma_implied"] = delta(lambda q: q[2] * gk, p, V)
        out["margin"] = delta(lambda q: q[0] * (gy + q[2] * gk) - gy, p, V)
    res["structural_" + lab] = out


# 2. exposure design with cost data
def twfe_ols(s, ycol, xcols):
    W = Within(s.iso_code, s.year)
    Y = W(s[ycol].values)
    X = W(s[xcols].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    _, ci = np.unique(s.iso_code.values, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, q] * e, G) for q in range(X.shape[1])])
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return b, np.sqrt(np.diag(V))

e = d[d.x_fe.notna() & (d.year <= 2019)].copy()
e["xz"] = (e.x_fe - e.x_fe.mean()) / e.x_fe.std()
e["lny2"] = e.lny ** 2
e["xt"] = e.xz * e.t
for c in ["dlnpv", "dlnwind"]:
    e["x_" + c] = e.xz * e[c].where(e.year >= 1990, 0.0)
ex = {"n": len(e), "countries": int(e.iso_code.nunique())}
for c in ["dlnpv", "dlnwind"]:
    ex[c] = {}
    for ycol in ["lnCI", "lnEI", "lnPy"]:
        b, sb = twfe_ols(e, ycol, ["x_" + c, "xt", "lny", "lny2"])
        ex[c][ycol] = (b[0], sb[0])
res["exposure"] = ex

with open(os.path.join(OUT, "cost_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
