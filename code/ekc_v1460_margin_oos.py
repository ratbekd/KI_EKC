"""v14.60 follow-up: does the current margin predict which countries cut emissions?
Fit the levels model (tau free, country effects, m_t = mu - gamma t) to ln(P/y) for 1965-2009 only.
Compute each country's 2010 current margin M_i = Theta*Lambda(u_i,2010/tau)*(g_i + gamma) - g_i, with g_i
its own 2010-22 income growth (and the common 0.022). Compare with the actual 2010-22 change in ln P.
Writes output/v1460_margin_oos.json."""
import sys, os, json
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[d.year >= 1965].reset_index(drop=True)
tr = d[d.year <= 2009].reset_index(drop=True)
g = pd.factorize(tr.iso_code)[0]; cg = np.bincount(g)
dm = lambda v: v - (np.bincount(g, v) / cg)[g]
y = dm(tr.lnPy.values)
sp = lambda z: np.logaddexp(0, z)
lam = lambda z: 1 / (1 + np.exp(-z))
def f(p):
    tau = np.exp(p[2]); return -p[0] * tau * sp((tr.lny.values - p[1] + p[3] * tr.t.values) / tau)
rf = lambda p: y - dm(f(p))
best = None
for th0 in (0.5, 1.0):
    for mu0 in (np.log(10), np.log(30)):
        for lt in (np.log(0.5), 0.0):
            r = least_squares(rf, [th0, mu0, lt, 0.02], x_scale="jac", max_nfev=5000)
            if best is None or r.cost < best.cost: best = r
th, mu, tau, gam = best.x[0], best.x[1], np.exp(best.x[2]), best.x[3]
a = d[d.year == 2010].set_index("iso_code"); b = d[d.year == 2022].set_index("iso_code")
j = a.join(b, lsuffix="0", rsuffix="1", how="inner")
dP = (j.lnP1 - j.lnP0) / 12; gy = (j.lny1 - j.lny0) / 12
L = lam((j.lny0 - mu + gam * j.t0) / tau)
res = {"fit_1965_2009": {"theta": th, "tau": tau, "gamma": gam, "mu_k": float(np.exp(mu)), "n": int(len(tr))}, "N": int(len(j))}
for name, gg in [("own_growth", gy), ("common_0.022", pd.Series(0.022, index=j.index))]:
    M = th * L * (gg + gam) - gg
    pred, act = M > 0, dP < 0
    X = sm.add_constant(M.values); o = sm.OLS(-dP.values, X).fit(cov_type="HC1")
    res[name] = {"agree": float((pred == act).mean()), "pred_pos": int(pred.sum()), "fell_if_pred_pos": float(act[pred].mean()),
                 "pred_neg": int((~pred).sum()), "fell_if_pred_neg": float(act[~pred].mean()),
                 "slope": [float(o.params[1]), float(o.bse[1])], "const": [float(o.params[0]), float(o.bse[0])], "r2": float(o.rsquared)}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "v1460_margin_oos.json"), "w"), indent=1)
