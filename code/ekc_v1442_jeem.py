"""JEEM revision checks for v14.42 (December 2026).

1. Shape test. The model says the decline in intensity at a given income is
   -theta*gamma*Lambda_i, with Lambda_i the return-weighted share of activities in use.
   With tau below one, Lambda is S-shaped in log income: the decline gradient should be
   steep at middle incomes and level off at high incomes. A linear trend x income or
   trend x fiscal-capacity term cannot produce that.
   (a) Panel, 1990-2022, country and year effects, ln y and (ln y)^2, trend x 1990 level
       of the outcome (as Table 3, Panel B), and trend x quintile of 1990 ln y
       (poorest quintile omitted). With and without trend x 1990 fiscal capacity.
   (b) Same, with trend x 1990 ln y and trend x (1990 ln y)^2: a positive squared term
       means the gradient levels off at high incomes.
   (c) Same, with trend x Lambda((ln y90 - m)/tau), (m, tau) profiled on a grid;
       SSR against the linear term.
   (d) Long differences, 1990-94 to 2018-22 (as Table 3, Panel C): quintiles of initial
       income, with and without fiscal capacity.
2. Fiscal capacity as a lower activation cost. In the model the threshold of activity j is
   g_j/(nu theta_j); if state capacity lowers effective costs g_j, it lowers the location
   m. Structural carbon-intensity and emission-intensity equations with country effects,
   location m_it = mu - gamma t - psi z_it, where z_it is standardised V-Dem fiscal capacity
   (v2stfisccap) of the same year, so psi is identified from changes within countries;
   tau = 1 and tau free; 1965-2022, 1965-89 and 1990-2022. Also the fixed 1990 level
   version for comparison (as v14.16).
Outputs: output/v1442_jeem.json and a readable log on stdout.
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
z = lambda x: (x - x.mean()) / x.std()
res = {}


def fe_ols(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    out = {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)}
    out.update(n=int(len(s)), N=int(s.iso_code.nunique()), ssr=float(e @ e))
    return out, b, V, xc


def wald(b, V, xc, names):
    k = [xc.index(n) for n in names]
    bb, VV = b[k], V[np.ix_(k, k)]
    W_ = float(bb @ np.linalg.solve(VV, bb))
    from scipy import stats
    return W_, float(stats.chi2.sf(W_, len(k)))


def pmean(col, a, b):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[col].mean()


# V-Dem fiscal capacity
v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
v = v[["iso_code", "year", "v2stfisccap"]]
d = d.merge(v, on=["iso_code", "year"], how="left")
fc90 = pmean("v2stfisccap", 1988, 1992)

# ================================================================ 1. shape test
y90 = pmean("lny", 1988, 1992)
C = pd.DataFrame({"y90": y90, "fc90": fc90}).dropna(subset=["y90"])
C["y90c"] = C.y90 - C.y90.mean()
C["q"] = pd.qcut(C.y90, 5, labels=False)
C["fc90z"] = (C.fc90 - C.fc90.mean()) / C.fc90.std()
res["quintile_bounds_thousand_usd"] = [float(np.exp(x)) for x in C.groupby("q").y90.agg(["min", "max"]).values.ravel()]
for c in ["y90c", "q", "fc90z"]:
    d[c] = d.iso_code.map(C[c])
d["t_y"] = d.t * d.y90c
d["t_y2"] = d.t * d.y90c ** 2
d["t_fc"] = d.t * d.fc90z
for k in range(1, 5):
    d[f"t_q{k}"] = d.t * (d.q == k).astype(float)
Q = [f"t_q{k}" for k in range(1, 5)]
s = d[(d.year >= 1990) & d.y90c.notna()].copy()
log = []
res["shape_panel"] = {}
for ycol in ["lnCI", "lnPy"]:
    lv = pmean(ycol, 1988, 1992)
    s["t_lv"] = s.t * s.iso_code.map(lv - lv.mean())
    base = ["lny", "lny2", "t_lv"]
    ss = s.dropna(subset=["fc90z"])        # same countries with and without capacity
    out = {}
    for lab, xc, smp in [("quint", base + Q, ss), ("quint_fc", base + Q + ["t_fc"], ss),
                         ("quad", base + ["t_y", "t_y2"], ss), ("quad_fc", base + ["t_y", "t_y2", "t_fc"], ss),
                         ("lin", base + ["t_y"], ss), ("lin_fc", base + ["t_y", "t_fc"], ss)]:
        r, b, V, xc_ = fe_ols(smp, ycol, xc)
        if lab.startswith("quint"):
            r["wald_equal_steps"] = None
            # linear in quintile rank: q2-q1 = q3-q2 = ... (3 restrictions)
            R = np.zeros((3, len(xc_)))
            ix = [xc_.index(q) for q in Q]
            # coefficients c1..c4 relative to c0 = 0: steps c1, c2-c1, c3-c2, c4-c3 all equal
            R[0, ix[0]], R[0, ix[1]] = 2, -1          # c1 - (c2 - c1) = 0
            R[1, ix[0]], R[1, ix[1]], R[1, ix[2]] = 1, -2, 1   # (c2-c1) - (c3-c2) = 0
            R[2, ix[1]], R[2, ix[2]], R[2, ix[3]] = 1, -2, 1   # (c3-c2) - (c4-c3) = 0
            rb, RV = R @ b, R @ V @ R.T
            from scipy import stats
            Wq = float(rb @ np.linalg.solve(RV, rb))
            r["wald_equal_steps"] = (Wq, float(stats.chi2.sf(Wq, 3)))
            r["wald_all_zero"] = wald(b, V, xc_, Q)
        out[lab] = r
    # profiled logistic share in place of the linear term
    grid = []
    for m in np.linspace(1.5, 5.5, 41):
        for tau in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]:
            lam = 1 / (1 + np.exp(-(ss.iso_code.map(y90) - m) / tau))
            ss = ss.assign(t_lam=ss.t * (lam - lam.mean()) / lam.std())
            r, *_ = fe_ols(ss, ycol, base + ["t_lam"])
            grid.append((r["ssr"], m, tau, r["t_lam"]))
    grid.sort()
    lin_ssr = out["lin"]["ssr"]
    out["logistic_profile"] = {"best": {"ssr": grid[0][0], "m": grid[0][1], "y_median": float(np.exp(grid[0][1])),
                                        "tau": grid[0][2], "coef": grid[0][3]},
                               "lin_ssr": lin_ssr,
                               "best_by_tau": {str(tau): min([g for g in grid if g[2] == tau])[:2] for tau in
                                               [0.2, 0.3, 0.5, 1.0, 2.0, 3.0]}}
    res["shape_panel"][ycol] = out

# long differences
A, B = (d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnCI", "lnPy"]].mean() for a, b in [(1990, 1994), (2018, 2022)])
D = (B - A).join(A.add_suffix("0")).join(C[["q", "fc90z"]]).dropna(subset=["lny", "lny0", "q"])
D["g"] = D.lny / 28
D["y0c"] = D.lny0 - D.lny0.mean()
res["shape_longdiff"] = {}
for ycol in ["lnCI", "lnPy"]:
    D["l0"] = D[ycol + "0"] - D[ycol + "0"].mean()
    dy = D[ycol] / 28
    out = {}
    DD = D.dropna(subset=["fc90z"])
    dyy = dy.loc[DD.index]
    for k in range(1, 5):
        DD[f"q{k}"] = (DD.q == k).astype(float)
    for lab, xc in [("quint", ["g", "l0", "q1", "q2", "q3", "q4"]), ("quint_fc", ["g", "l0", "q1", "q2", "q3", "q4", "fc90z"]),
                    ("lin", ["g", "l0", "y0c"]), ("lin_fc", ["g", "l0", "y0c", "fc90z"])]:
        r = sm.OLS(dyy, sm.add_constant(DD[xc])).fit(cov_type="HC1")
        out[lab] = {c: (float(r.params[c]), float(r.bse[c])) for c in xc} | {"N": int(len(DD)), "r2": float(r.rsquared)}
    res["shape_longdiff"][ycol] = out

# ================================================================ 2. fiscal capacity in the model
d["fcz"] = (d.v2stfisccap - d.v2stfisccap.mean()) / d.v2stfisccap.std()
d["fc90l"] = d.iso_code.map(C.fc90z)
res["fiscal_model"] = {}
for ycol in ["lnCI", "lnPy"]:
    for (a, b) in [(1965, 2022), (1965, 1989), (1990, 2022)]:
        s = d[(d.year >= a) & (d.year <= b)].dropna(subset=[ycol, "fcz"]).copy()
        lny, t, zz = s.lny.values, s.t.values, s.fcz.values
        W = Within(s.iso_code)
        gy = mean_growth(s)
        out = {}
        specs = [("model_tau1", lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0), [1.0, 4.5, 0.03]),
                 ("fc_tau1", lambda p: hinge(lny, p[1] - p[2] * t - p[3] * zz, p[0], 1.0), [1.0, 4.5, 0.03, 0.0]),
                 ("model_taufree", lambda p: hinge(lny, p[1] - p[2] * t, p[0], np.exp(p[3])), [0.8, 3.0, 0.03, np.log(0.5)]),
                 ("fc_taufree", lambda p: hinge(lny, p[1] - p[2] * t - p[4] * zz, p[0], np.exp(p[3])), [0.8, 3.0, 0.03, np.log(0.5), 0.0])]
        for lab, f, p0 in specs:
            try:
                r = fit(f, s[ycol].values, p0, W, s.iso_code)
                se = np.sqrt(np.diag(r["V"]))
                o = dict(p=r["p"].tolist(), se=se.tolist(), ssr=r["ssr"], n=int(r["n"]), N=int(s.iso_code.nunique()), gy=gy)
                if b == 2022:
                    o["margin"] = delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"])
                out[lab] = o
            except Exception as ex:
                out[lab] = {"error": str(ex)}
        res["fiscal_model"][f"{ycol}_{a}_{b}"] = out

with open(os.path.join(OUT, "v1442_jeem.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)


# ---------------------------------------------------------------- readable log
def f(x):
    return f"{x[0]:.4f} ({x[1]:.4f})"


print("Quintile bounds of 1990 income (thousand 2011 $, min/max):", [round(x, 1) for x in res["quintile_bounds_thousand_usd"]])
for ycol in ["lnCI", "lnPy"]:
    o = res["shape_panel"][ycol]
    print(f"\n=== Panel shape test, {ycol}, 1990-2022, country and year effects, N={o['quint']['N']}, n={o['quint']['n']}")
    for lab in ["quint", "quint_fc"]:
        r = o[lab]
        print(lab, " ".join(f"{q}:{f(r[q])}" for q in Q), "| fc:" + (f(r["t_fc"]) if "t_fc" in r else "-"),
              "| equal steps chi2 p=%.3f" % r["wald_equal_steps"][1], "| all zero p=%.4f" % r["wald_all_zero"][1], "SSR %.2f" % r["ssr"])
    for lab in ["lin", "lin_fc", "quad", "quad_fc"]:
        r = o[lab]
        print(lab, "t_y", f(r["t_y"]), "t_y2", f(r["t_y2"]) if "t_y2" in r else "-", "fc", f(r["t_fc"]) if "t_fc" in r else "-", "SSR %.2f" % r["ssr"])
    lp = o["logistic_profile"]
    print("logistic profile best:", lp["best"], "linear SSR", round(lp["lin_ssr"], 3))
    print("best by tau:", lp["best_by_tau"])
for ycol in ["lnCI", "lnPy"]:
    o = res["shape_longdiff"][ycol]
    print(f"\n=== Long differences, {ycol}, N={o['quint']['N']}")
    for lab, r in o.items():
        print(lab, {k: (round(v[0], 4), round(v[1], 4)) for k, v in r.items() if isinstance(v, tuple)}, "R2 %.3f" % r["r2"])
for k, o in res["fiscal_model"].items():
    print(f"\n=== Structural with time-varying fiscal capacity in the location: {k}")
    for lab, r in o.items():
        if "error" in r:
            print(lab, r["error"]); continue
        print(lab, "p", [round(x, 4) for x in r["p"]], "se", [round(x, 4) for x in r["se"]], "SSR %.2f" % r["ssr"],
              "n", r["n"], "N", r["N"], "margin", [round(x, 4) for x in r["margin"]] if "margin" in r else "")
