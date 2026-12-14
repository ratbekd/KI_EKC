"""v14.60: benchmarks for the out-of-sample current-margin test (Table 6).
Model: levels equation (tau free) fitted to 1965-2009, as ekc_v1460_margin_oos.py.
Rules fitted to the previous 12-year window, 1997-2009, and applied to 2010-22:
  (i) income cut-off c maximising sign accuracy of 'emissions fell' on y_1997 > c;
  (ii) linear rule: -dlnP on income growth and ln y_start.
Growth: realised 2010-22 growth, or projected (country's own 1997-2009 growth).
Also: encompassing regressions, within-income-band accuracy, RMSE of predicted changes,
and the long-difference threshold location (mu) with its standard error.
Writes output/v1460_benchmarks.json."""
import sys, os, json
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[d.year >= 1965].reset_index(drop=True)
sp = lambda z: np.logaddexp(0, z); lam = lambda z: 1 / (1 + np.exp(-z))
tr = d[d.year <= 2009].reset_index(drop=True)
g = pd.factorize(tr.iso_code)[0]; cg = np.bincount(g); dm = lambda v: v - (np.bincount(g, v) / cg)[g]
y = dm(tr.lnPy.values)
f = lambda p: -p[0] * np.exp(p[2]) * sp((tr.lny.values - p[1] + p[3] * tr.t.values) / np.exp(p[2]))
rf = lambda p: y - dm(f(p)); best = None
for th0 in (0.5, 1.0):
    for mu0 in (np.log(10), np.log(30)):
        for lt in (np.log(0.5), 0.0):
            r = least_squares(rf, [th0, mu0, lt, 0.02], x_scale="jac", max_nfev=5000)
            if best is None or r.cost < best.cost: best = r
th, mu, tau, gam = best.x[0], best.x[1], np.exp(best.x[2]), best.x[3]
def win(a, b):
    A = d[d.year == a].set_index("iso_code"); B = d[d.year == b].set_index("iso_code")
    j = A.join(B, lsuffix="0", rsuffix="1", how="inner")
    return pd.DataFrame({"dP": (j.lnP1 - j.lnP0) / (b - a), "gy": (j.lny1 - j.lny0) / (b - a), "lny0": j.lny0, "y0": j.y0, "t0": j.t0})
W1, W2 = win(1997, 2009), win(2010, 2022)
W2 = W2.join(W1[["gy"]].rename(columns={"gy": "gy_proj"}), how="left")
fell = W2.dP < 0
res = {"N": int(len(W2)), "share_fell": float(fell.mean()), "N_with_proj": int(W2.gy_proj.notna().sum())}
# (i) cut-off
cands = np.sort(W1.y0.values); acc = [((W1.y0 > c) == (W1.dP < 0)).mean() for c in cands]
c_star = float(cands[int(np.argmax(acc))])
res["cutoff"] = {"c": c_star, "agree": float(((W2.y0 > c_star) == fell).mean())}
# (ii) linear rule
lr = sm.OLS(-W1.dP, sm.add_constant(W1[["gy", "lny0"]])).fit()
def lin(gcol):
    X = sm.add_constant(pd.DataFrame({"gy": W2[gcol], "lny0": W2.lny0}), has_constant="add"); return lr.predict(X)
L = lam((W2.lny0 - mu + gam * W2.t0) / tau)
Mm = lambda gg: th * L * (gg + gam) - gg
out = {}
for name, gcol in [("realised", "gy"), ("projected", "gy_proj")]:
    s = W2[gcol].notna()
    M = Mm(W2[gcol]); pl = lin(gcol)
    out[name] = {"n": int(s.sum()),
                 "model_agree": float(((M > 0) == fell)[s].mean()), "linear_agree": float(((pl > 0) == fell)[s].mean()),
                 "cutoff_agree": float(((W2.y0 > c_star) == fell)[s].mean()),
                 "model_rmse": float(np.sqrt(((-W2.dP - M)[s] ** 2).mean())), "linear_rmse": float(np.sqrt(((-W2.dP - pl)[s] ** 2).mean()))}
res["oos"] = out
# encompassing (realised growth)
M = Mm(W2.gy); W2["M"] = M; W2["above"] = (W2.y0 > c_star).astype(float)
def ols(cols, data=W2):
    o = sm.OLS(-data.dP, sm.add_constant(data[cols])).fit(cov_type="HC1")
    return {k: [float(o.params[k]), float(o.bse[k])] for k in cols} | {"r2": float(o.rsquared)}
res["encompass"] = {"M": ols(["M"]), "growth_lny0": ols(["gy", "lny0"]), "M_growth_lny0": ols(["M", "gy", "lny0"]),
                    "M_cutoff": ols(["M", "above"]), "M_growth_lny0_cutoff": ols(["M", "gy", "lny0", "above"])}
W2p = W2[W2.gy_proj.notna()].copy(); W2p["Mp"] = Mm(W2p.gy_proj)
res["encompass"]["projected_M_growthproj_lny0"] = ols(["Mp", "gy_proj", "lny0"], W2p)
# within income bands
bands = {}
for a, b in [(0, 5), (5, 15), (15, 35), (35, 1e9)]:
    s = (W2.y0 >= a) & (W2.y0 < b)
    rho = spearmanr(W2.M[s], -W2.dP[s])
    bands[f"{a}-{b}"] = {"n": int(s.sum()), "share_fell": float(fell[s].mean()), "model_agree": float(((W2.M > 0) == fell)[s].mean()),
                         "cutoff_agree": float(((W2.y0 > c_star) == fell)[s].mean()),
                         "linear_agree": float(((lin("gy") > 0) == fell)[s].mean()), "spearman": [float(rho.correlation), float(rho.pvalue)]}
res["bands"] = bands
# long-difference threshold location (tau = 1)
pm = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnPy"]].mean()
D = pm(1990, 1994).join(pm(2018, 2022), lsuffix="1", rsuffix="2").dropna()
lhs, y1, y2 = (D.lnPy2 - D.lnPy1).values, D.lny1.values, D.lny2.values
ld = {}
for const in (False, True):
    fq = lambda q: -q[0] * sp(y2 - q[1] + q[2] * 30) + q[0] * sp(y1 - q[1] + q[2] * 2) + (q[3] * 28 if const else 0)
    rq = lambda q: lhs - fq(q); bb = None
    for th0 in (0.8, 1.5, 2.5):
        for mu0 in (np.log(10), np.log(40)):
            r = least_squares(rq, [th0, mu0, 0.02] + ([0.0] if const else []), x_scale="jac", max_nfev=40000)
            if bb is None or r.cost < bb.cost: bb = r
    q = bb.x; e = rq(q); h = 1e-6 * np.maximum(1, np.abs(q))
    J = np.column_stack([(rq(q + h[k] * np.eye(len(q))[k]) - rq(q - h[k] * np.eye(len(q))[k])) / (2 * h[k]) for k in range(len(q))])
    Ai = np.linalg.pinv(J.T @ J); V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(q))
    ld["const" if const else "noconst"] = {"theta": float(q[0]), "mu": [float(q[1]), float(np.sqrt(V[1, 1]))], "rbar0_k": float(np.exp(q[1])),
        "rbar0_se_k": float(np.exp(q[1]) * np.sqrt(V[1, 1])), "rbar2022_k": float(np.exp(q[1] - q[2] * 32)), "gamma": float(q[2])}
res["ld_location"] = ld
res["fit"] = {"theta": th, "tau": tau, "gamma": gam}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "v1460_benchmarks.json"), "w"), indent=1)
