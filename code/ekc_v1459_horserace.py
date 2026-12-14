"""v14.59: does the model's income gradient survive rival explanations, and is it S-shaped?

1. Horse race (panel, 1990-2022, country and year effects, as Table 5 Panel B "given the
   1990 level"). Outcome ln(P/y) or ln CI on ln y, (ln y)^2, t x 1990 level of the outcome,
   t x 1990 log income, plus in turn:
     t x 1990 industry share of GDP (structural change; WDI via Gapminder, 1988-92 mean),
     t x 1990 fiscal capacity (V-Dem v2stfisccap, 1988-92 mean),
     both, and both with the model's activation share in place of log income.
   Controls are standardised. Common sample: countries with all three 1990 characteristics.
2. Same horse race in long differences, 1990-94 to 2018-22 (as Table 5 Panel C, given the
   initial level and income growth), robust standard errors.
3. Shape of the gradient. The model says the decline at a given income scales with the
   share in use, which is S-shaped in log income: the gradient is steepest at the median
   threshold and flatter on both sides. Test: piecewise-linear t x 1990 log income with a
   kink at the fitted 1990 median threshold (tau free, $21,000; Table 3). A positive kink
   coefficient means the gradient flattens above the median threshold.
Writes output/v1459_horserace.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
z = lambda x: (x - x.mean()) / x.std()

ind = pd.read_csv(os.path.join(DATA, "gapminder_industry_percent_of_gdp.csv"))
ind["iso_code"] = ind.geo.str.upper()
ind = ind.rename(columns={"time": "year", "industry_percent_of_gdp": "ind"})
v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})


def cmean(df, col, a, b):
    s = df[(df.year >= a) & (df.year <= b)]
    return s.groupby("iso_code")[col].mean()


ind90 = cmean(ind, "ind", 1988, 1992)
fc90 = cmean(v, "v2stfisccap", 1988, 1992)
lny90 = cmean(d, "lny", 1988, 1992)
MU_FREE, TAU_FREE = np.log(21.0), 0.48          # Table 3, tau free, 1990 median threshold
MU_ONE = 4.555                                   # Table 3, tau = 1
keep = sorted(set(ind90.dropna().index) & set(fc90.dropna().index) & set(lny90.dropna().index))
res = {"countries_common": len(keep)}


def fe_ols(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {
        "n": int(len(s)), "N": int(s.iso_code.nunique()), "ssr": float(e @ e)}


# ------------------------------------------------------------------ 1. panel horse race
p = d[(d.year >= 1990) & d.iso_code.isin(keep)].copy()
y90 = lny90[keep]
p["t_y90"] = p.t * p.iso_code.map(y90 - y90.mean())
p["t_ind"] = p.t * p.iso_code.map(z(ind90[keep]))
p["t_fc"] = p.t * p.iso_code.map(z(fc90[keep]))
p["t_sig"] = p.t * p.iso_code.map(z(1 / (1 + np.exp(-(y90 - MU_ONE)))))
res["panel"] = {}
for y in ["lnPy", "lnCI"]:
    lv = cmean(d, y, 1988, 1992)[keep]
    p["t_lv"] = p.t * p.iso_code.map(lv - lv.mean())
    base = ["lny", "lny2", "t_lv"]
    res["panel"][y] = {
        "income": fe_ols(p, y, base + ["t_y90"]),
        "income_industry": fe_ols(p, y, base + ["t_y90", "t_ind"]),
        "income_fiscal": fe_ols(p, y, base + ["t_y90", "t_fc"]),
        "income_both": fe_ols(p, y, base + ["t_y90", "t_ind", "t_fc"]),
        "share_both": fe_ols(p, y, base + ["t_sig", "t_ind", "t_fc"]),
        "both_only": fe_ols(p, y, base + ["t_ind", "t_fc"]),
    }

# ------------------------------------------------------------------ 2. long differences
cols = ["lny", "lnPy", "lnCI"]
A = d[(d.year >= 1990) & (d.year <= 1994)].groupby("iso_code")[cols].mean()
B = d[(d.year >= 2018) & (d.year <= 2022)].groupby("iso_code")[cols].mean()
D = (B - A).join(A.add_suffix("0")).dropna()
D = D[D.index.isin(keep)]
yrs = 28.0
D["g"] = D.lny / yrs
D["y0c"] = D.lny0 - D.lny0.mean()
D["ind"] = z(ind90.reindex(D.index))
D["fc"] = z(fc90.reindex(D.index))
D["sig0"] = z(1 / (1 + np.exp(-(D.lny0 - MU_ONE))))
pair = lambda r, k: (float(r.params[k]), float(r.bse[k]))
res["longdiff"] = {"N": int(len(D))}
for y in ["lnPy", "lnCI"]:
    D["l0"] = D[y + "0"] - D[y + "0"].mean()
    dy = D[y] / yrs
    out = {}
    for name, xs in [("income", ["g", "y0c", "l0"]), ("income_industry", ["g", "y0c", "l0", "ind"]),
                     ("income_fiscal", ["g", "y0c", "l0", "fc"]), ("income_both", ["g", "y0c", "l0", "ind", "fc"]),
                     ("share_both", ["g", "sig0", "l0", "ind", "fc"])]:
        r = sm.OLS(dy, sm.add_constant(D[xs])).fit(cov_type="HC1")
        out[name] = {k: pair(r, k) for k in xs} | {"r2": float(r.rsquared), "N": int(r.nobs)}
    res["longdiff"][y] = out

# ------------------------------------------------------------------ 3. kink at the median threshold
# Full sample of Table 5 Panel B (no characteristics needed).
q = d[d.year >= 1990].copy()
y90a = lny90.dropna()
q = q[q.iso_code.isin(y90a.index)]
q["t_y90"] = q.t * q.iso_code.map(y90a - y90a.mean())
q["t_kink"] = q.t * q.iso_code.map(np.maximum(0, y90a - MU_FREE))
res["kink"] = {"knot_thousand_usd": 21.0, "countries_above": int((y90a > MU_FREE).sum()),
               "countries": int(len(y90a))}
for y in ["lnPy", "lnCI"]:
    lv = cmean(d, y, 1988, 1992)
    q["t_lv"] = q.t * q.iso_code.map(lv - lv.mean())
    r = fe_ols(q, y, ["lny", "lny2", "t_lv", "t_y90", "t_kink"])
    below, kink = r["t_y90"], r["t_kink"]
    # slope above the knot = below + kink, with covariance from a reparametrised fit
    q["t_above"] = q.t * q.iso_code.map(np.minimum(0, y90a - MU_FREE))   # slope below
    q["t_up"] = q.t * q.iso_code.map(np.maximum(0, y90a - MU_FREE))      # slope above
    r2 = fe_ols(q, y, ["lny", "lny2", "t_lv", "t_above", "t_up"])
    res["kink"][y] = {"slope_below": r2["t_above"], "slope_above": r2["t_up"], "kink": kink, "ssr": r["ssr"],
                      "n": r["n"], "N": r["N"]}

json.dump(res, open(os.path.join(OUT, "v1459_horserace.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
