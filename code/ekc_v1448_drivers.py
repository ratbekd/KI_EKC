"""v14.48: other drivers of the intensities as controls (empirical check only, no model change).

Economic structure, energy prices and fossil-fuel endowments can shift the threshold
location m_k,it. Fixed differences are absorbed by country effects (panel) and by
differencing (long differences); this checks whether their changes and levels explain
the long-difference income gradients and the structural margin.

Controls (country level):
  ind0   industry value added, % of GDP, 1990-94 mean (World Bank WDI via Gapminder)
  dind   annual change in the industry share, 1990-94 to 2018-22
  lnpump log pump price of gasoline, US$/litre, 1998-2006 mean (WDI via Gapminder)
  fos0   log(1 + fossil production per person, MWh), 1990-94 (OWID energy data)
Long differences as Table 4, Panel C (given the initial level), and the structural
long-difference equation as Table 6, Panel C, with the controls entering as
delta' x * years. All on the common sample with every control.
Inputs: data/gapminder_industry_percent_of_gdp.csv, data/gapminder_pump_price_gasoline.csv
(open-numbers/ddf--gapminder--systema_globalis, countries-etc-datapoints).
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



def pm(a, b, cols):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[cols].mean()


ind = pd.read_csv(os.path.join(DATA, "gapminder_industry_percent_of_gdp.csv"))
ind["iso_code"] = ind.geo.str.upper()
d = d.merge(ind[["iso_code", "time", "industry_percent_of_gdp"]].rename(columns={"time": "year", "industry_percent_of_gdp": "ind"}),
            on=["iso_code", "year"], how="left")
d["ind"] = d.ind / 100
pp = pd.read_csv(os.path.join(DATA, "gapminder_pump_price_gasoline.csv"))
pp["iso_code"] = pp.geo.str.upper()
pump = pp[(pp.time >= 1998) & (pp.time <= 2006)].groupby("iso_code").pump_price_for_gasoline_us_per_liter.mean()
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year", "coal_production", "gas_production", "oil_production", "population"]]
e = e[e.iso_code.notna()].copy()
e["fos"] = (e[["coal_production", "gas_production", "oil_production"]].fillna(0).sum(axis=1) * 1e6 / e.population).replace([np.inf, -np.inf], np.nan)   # MWh per person
fos0 = e[(e.year >= 1990) & (e.year <= 1994)].groupby("iso_code").fos.mean()

cols = ["lny", "lnP", "lnPy", "lnCI", "lnEI", "ind"]
A, B = pm(1990, 1994, cols), pm(2018, 2022, cols)
yrs = 28.0
D = ((B - A) / yrs).join(A.add_suffix("0"))
D["g"] = D.lny
D["dind"] = D["ind"]
D["lnpump"] = np.log(pump.reindex(D.index))
D["fos0"] = np.log1p(fos0.reindex(D.index))
full = D.dropna(subset=["lnP", "lny0"]).copy()
D = D.replace([np.inf, -np.inf], np.nan)
D = D.dropna(subset=["lnP", "lnPy", "lnCI", "lnEI", "lny0", "ind0", "dind", "lnpump", "fos0"]).copy()
res["dind_mean"] = float(D.dind.mean())
for c in ["ind0", "dind", "lnpump", "fos0"]:
    D[c] = D[c] - D[c].mean()
D["y0c"] = D.lny0 - D.lny0.mean()
res["N_full"], res["N_common"] = int(len(full)), int(len(D))
res["corr_with_y0"] = {c: float(np.corrcoef(D[c], D.lny0)[0, 1]) for c in ["ind0", "dind", "lnpump", "fos0"]}
SPECS = {"none": [], "industry": ["ind0", "dind"], "price": ["lnpump"], "fossil": ["fos0"], "all": ["ind0", "dind", "lnpump", "fos0"]}
res["longdiff"] = {}
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    D["l0"] = D[y + "0"] - D[y + "0"].mean()
    res["longdiff"][y] = {}
    for lab, X in SPECS.items():
        r = sm.OLS(D[y], sm.add_constant(D[["g", "y0c", "l0"] + X])).fit(cov_type="HC1")
        res["longdiff"][y][lab] = {k: pair(r, k) for k in ["g", "y0c", "l0"] + X} | {"r2": float(r.rsquared)}

# (b) structural long differences
t1, t2 = 2 - 0.0, 30.0   # mid-years 1992 and 2020 relative to 1990
y1, y2 = A.loc[D.index, "lny"].values, B.loc[D.index, "lny"].values
lhs = (B.loc[D.index, "lnPy"] - A.loc[D.index, "lnPy"]).values
gy = float(D.g.mean())
res["structural"] = {"N": int(len(D)), "gy": gy}
for const in [False, True]:
  for lab, X in SPECS.items():
    Z = D[X].values if X else np.zeros((len(D), 0))
    kx = len(X)
    def f(p):
        return (hinge(y2, p[1] - p[2] * t2, p[0], 1.0) - hinge(y1, p[1] - p[2] * t1, p[0], 1.0)
                + (Z @ p[3:3 + kx] * yrs if X else 0.0) + (p[3 + kx] * yrs if const else 0.0))
    rf = lambda p: lhs - f(p)
    p0 = [1.5, np.log(40), 0.02] + [0.0] * kx + ([0.0] if const else [])
    p = least_squares(rf, p0, x_scale="jac", max_nfev=20000).x
    e = rf(p)
    h = 1e-6 * np.maximum(1, np.abs(p))
    J = np.column_stack([(rf(p + h[k] * np.eye(len(p))[k]) - rf(p - h[k] * np.eye(len(p))[k])) / (2 * h[k]) for k in range(len(p))])
    Ai = np.linalg.pinv(J.T @ J)
    V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(p))
    res["structural"][lab + ("_const" if const else "")] = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), ssr=float(e @ e),
                                  margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))



with open(os.path.join(OUT, "v1448_drivers.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
f4 = lambda v: "%.4f (%.4f)" % tuple(v)
print("N full", res["N_full"], "common", res["N_common"], "corr with initial ln y", {k: round(v, 2) for k, v in res["corr_with_y0"].items()})
for y in ["lnP", "lnPy", "lnCI", "lnEI"]:
    print("\n", y)
    for lab in SPECS:
        o = res["longdiff"][y][lab]
        print("  ", lab.ljust(9), "y0", f4(o["y0c"]), "| g", f4(o["g"]), "|", {k: f4(o[k]) for k in SPECS[lab]})
print("\nStructural long differences, gy", round(res["structural"]["gy"], 4))
for lab in list(SPECS) + [k + "_const" for k in SPECS]:
    o = res["structural"][lab]
    print("  ", lab.ljust(9), "Theta %.3f (%.3f) gamma %.4f (%.4f)" % (o["p"][0], o["se"][0], o["p"][2], o["se"][2]), "margin", [round(x, 4) for x in o["margin"]],
          "controls", [("%.4f (%.4f)" % (a, b)) for a, b in zip(o["p"][3:], o["se"][3:])])
