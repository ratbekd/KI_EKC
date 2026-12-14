"""Fitted income elasticity of emissions at observed incomes, by fixed tau (option 1),
and a spline check with country and year effects (option 2).

Usage: python3 ekc_v1442_elasticity.py <owid-co2-data.csv> <output_dir>
Model (Table 1): ln(P/y)_it = a_i - Theta*tau*S((ln y_it - mu + gamma*t)/tau), t = year-1990,
S = softplus; elasticity of P w.r.t. y: e = 1 - Theta*Lambda, Lambda = logistic(.).
Country effects removed by within transformation; standard errors clustered by country.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares

d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
d = d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")]
d = d.dropna(subset=["population", "gdp", "primary_energy_consumption", "co2"])
d = d[(d.year >= 1965) & (d.year <= 2022) & (d.gdp > 0) & (d.population > 0)
      & (d.primary_energy_consumption > 0) & (d.co2 > 0)].copy()
d["y"] = d.gdp / d.population / 1000
d["lny"] = np.log(d.y); d["lnP"] = np.log(d.co2 * 1e6 / d.population)
d["lnPy"] = d.lnP - d.lny; d["t"] = d.year - 1990
d = d.reset_index(drop=True)
cid = pd.factorize(d.country)[0]; G = cid.max() + 1
cnt = np.bincount(cid)
def demean(v): return v - (np.bincount(cid, v) / cnt)[cid]
z = demean(d.lnPy.values); lny = d.lny.values; t = d.t.values
sp = lambda x: np.logaddexp(0, x); lg = lambda x: 1 / (1 + np.exp(-x))
gy = 0.022112505550356452

def fit(tau):
    def f(p):
        Th, mu, ga = p
        return Th * tau * sp((lny - mu + ga * t) / tau)
    def res(p): return z + demean(f(p))
    r = least_squares(res, x0=[1.0, 4.5, 0.02], method="lm", x_scale=[1, 1, 0.01])
    p = r.x; J = r.jac; e = r.fun
    A = np.linalg.inv(J.T @ J)
    S = np.zeros((3, 3))
    for g in range(G):
        m = cid == g; s = J[m].T @ e[m]; S += np.outer(s, s)
    k = len(p) + G; n = len(e)
    V = A @ S @ A * G / (G - 1) * (n - 1) / (n - k)
    return p, V, float(e @ e)

def elast(p, V, tau, y, year):
    Th, mu, ga = p; x = (np.log(y) - mu + ga * (year - 1990)) / tau
    L = lg(x); e = 1 - Th * L
    dL = L * (1 - L) / tau
    g = np.array([-L, Th * dL, -Th * dL * (year - 1990)])
    return e, float(np.sqrt(g @ V @ g))

y22 = d.loc[d.year == 2022, "y"]
pts = {"30k": 30.0, "50k": 50.0, "p90_2022": float(np.percentile(y22, 90)),
       "p95_2022": float(np.percentile(y22, 95)), "max_2022": float(y22.max())}
rows = []
for tau in [0.3, 0.4, 0.48, 0.6, 0.7, 0.8, 1.0, 1.2]:
    p, V, ssr = fit(tau)
    se = np.sqrt(np.diag(V))
    margin = p[0] * (gy + p[2]) - gy
    gm = np.array([gy + p[2], 0, p[0]]); mse = float(np.sqrt(gm @ V @ gm))
    row = dict(tau=tau, Theta=p[0], Theta_se=se[0], mu=p[1], gamma=p[2], gamma_se=se[2],
               SSR=ssr, margin=margin, margin_se=mse)
    for k, y in pts.items():
        e, es = elast(p, V, tau, y, 2022); row[f"e_{k}"] = e; row[f"e_{k}_se"] = es
    rows.append(row); print({k: round(v, 4) for k, v in row.items()}, flush=True)
tab = pd.DataFrame(rows); tab.to_csv(f"{out}/v1442_elasticity_by_tau.csv", index=False)

# Option 2: linear spline in ln y, country and year effects, ln P
yid = pd.factorize(d.year)[0]; ycnt = np.bincount(yid)
def twoway(v, it=200):
    v = v.copy()
    for _ in range(it):
        v = v - (np.bincount(cid, v) / cnt)[cid]
        v = v - (np.bincount(yid, v) / ycnt)[yid]
    return v
knots_y = [5, 10, 20, 30, 45]
X = [lny] + [np.maximum(lny - np.log(k), 0) for k in knots_y]
X = np.column_stack([twoway(x) for x in X]); Y = twoway(d.lnP.values)
b = np.linalg.lstsq(X, Y, rcond=None)[0]; e = Y - X @ b
A = np.linalg.inv(X.T @ X); S = np.zeros((X.shape[1],) * 2)
for g in range(G):
    m = cid == g; s = X[m].T @ e[m]; S += np.outer(s, s)
V = A @ S @ A * G / (G - 1)
segs = ["<5"] + [f">{k}" for k in knots_y]
spl = []
for j in range(len(b)):
    w = np.zeros(len(b)); w[: j + 1] = 1
    spl.append(dict(segment=segs[j] if j == 0 else f"{([0]+knots_y)[j]}-{(knots_y+['max'])[j]}",
                    slope=float(w @ b), se=float(np.sqrt(w @ V @ w)),
                    obs=int(((lny >= (np.log(([0.001]+knots_y)[j]))) & (lny < np.log((knots_y+[1e9])[j]))).sum())))
spl = pd.DataFrame(spl); print(spl.round(3).to_string())
spl.to_csv(f"{out}/v1442_spline_slopes.csv", index=False)
json.dump({"points": pts}, open(f"{out}/v1442_elasticity_points.json", "w"), indent=1)
