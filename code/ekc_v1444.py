"""v14.44 additions.

1. Do the thresholds move over time? In the model the location of the thresholds falls at
   rate gamma, so the income at which the decline in intensity is steepest (the midpoint of
   the logistic share) should fall by about gamma x 10 = 0.25-0.27 log points a decade.
   For starting years B = 1990, 2000, 2010:
   - long differences: annual change in ln X between the B..B+4 mean and the B+8..B+12 mean
     (2010: 2010-14 to 2018-22) on income growth, the initial level of the outcome and the
     logistic share Lambda((ln y_B - m)/tau) of initial income (B-2..B+2 mean), tau = 0.48
     (Table 2, tau free); m profiled on a grid; 499 country bootstrap draws for m_B and the
     changes m_2000 - m_1990 and m_2010 - m_1990 (same draws across years);
   - panel check: years B..B+12, country and year effects, ln y, (ln y)^2, trend x initial
     level, trend x Lambda, m profiled;
   - fixed income bands of initial income (<5k, 5-10k, 10-20k, 20-30k, >30k, 2011 $) in the
     long differences, to look for the flat top of the S.
2. Policy numbers from Table 2: years until emissions per person start to fall for a country
   growing at g_y, from y^TS_t = exp(mu - gamma t) [g_y/(Theta(g_y+gamma)-g_y)]^tau, and the
   rate gamma that would halve the wait.
3. Coordinates for the main-text figure: model elasticity in 2022, e(y) = 1 - Theta Lambda,
   for tau = 0.48 and tau = 1 (Table 2 estimates), from output/v1442_elasticity_by_tau.csv
   and output/revision_estimates.json values recorded below.
Writes output/v1444_estimates.json and a log on stdout.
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
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 499
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
TAU = 0.48
GRID = np.round(np.arange(0.5, 5.51, 0.05), 3)
res = {"tau": TAU}
lam = lambda x: 1 / (1 + np.exp(-x))


def pmean(col, a, b):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[col].mean()


# ---------------------------------------------------------------- 1. long differences by start year
def ld_frame(B):
    end = min(B + 12, 2022)
    A0 = d[(d.year >= B) & (d.year <= B + 4)].groupby("iso_code")[["lny", "lnCI", "lnPy"]].mean()
    A1 = d[(d.year >= end - 4) & (d.year <= end)].groupby("iso_code")[["lny", "lnCI", "lnPy"]].mean()
    yrs = (end - 2) - (B + 2)
    F = ((A1 - A0) / yrs).join(A0.add_suffix("0"))
    F["y0"] = pmean("lny", B - 2, B + 2)
    F = F.dropna()
    F["g"] = F.lny
    return F


def ssr_profile(F, ycol, idx=None):
    X0 = F[["g"]].assign(l0=F[ycol + "0"] - F[ycol + "0"].mean())
    y = F[ycol].values
    if idx is not None:
        X0, y, y0 = X0.iloc[idx], y[idx], F.y0.values[idx]
    else:
        y0 = F.y0.values
    base = np.column_stack([np.ones(len(y)), X0.values])
    out = []
    for m in GRID:
        X = np.column_stack([base, lam((y0 - m) / TAU)])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        out.append((float(e @ e), float(b[-1])))
    return out


def best_m(prof):
    k = int(np.argmin([p[0] for p in prof]))
    return float(GRID[k]), prof[k][1], k


bases = [1990, 2000, 2010]
frames = {B: ld_frame(B) for B in bases}
res["longdiff"] = {}
rng = np.random.default_rng(20261208)
for ycol in ["lnCI", "lnPy"]:
    out = {}
    for B in bases:
        F = frames[B]
        prof = ssr_profile(F, ycol)
        m, coef, k = best_m(prof)
        out[str(B)] = {"N": int(len(F)), "m": m, "y_mid_thousand": float(np.exp(m)), "coef_on_share": coef,
                       "ssr": prof[k][0], "ssr_flat": float(prof[-1][0]), "ssr_profile": [p[0] for p in prof],
                       "income_p10_p50_p90": [float(np.exp(q)) for q in np.percentile(F.y0, [10, 50, 90])],
                       "share_above_mid": float((F.y0 > m).mean())}
    # bootstrap over countries (same countries resampled in each start year)
    common = sorted(set.intersection(*[set(frames[B].index) for B in bases]))
    draws = {str(B): [] for B in bases}
    for _ in range(NB):
        pick = rng.choice(common, len(common), replace=True)
        for B in bases:
            F = frames[B]
            pos = F.index.get_indexer(pick)
            draws[str(B)].append(best_m(ssr_profile(F, ycol, pos))[0])
    dr = {B: np.array(v) for B, v in draws.items()}
    out["bootstrap"] = {"draws": NB, "countries": len(common)}
    for B in ["1990", "2000", "2010"]:
        out["bootstrap"]["m_" + B] = [float(np.percentile(dr[B], q)) for q in (2.5, 50, 97.5)] + [float(dr[B].std())]
    for B in ["2000", "2010"]:
        diff = dr[B] - dr["1990"]
        out["bootstrap"][f"diff_{B}_1990"] = [float(np.percentile(diff, q)) for q in (2.5, 50, 97.5)] + [float(diff.std()), float((diff < 0).mean())]
    res["longdiff"][ycol] = out

# fixed income bands of initial income, long differences
bands = [(-np.inf, np.log(5)), (np.log(5), np.log(10)), (np.log(10), np.log(20)), (np.log(20), np.log(30)), (np.log(30), np.inf)]
labs = ["<5k", "5-10k", "10-20k", "20-30k", ">30k"]
res["bands"] = {}
for ycol in ["lnCI", "lnPy"]:
    out = {}
    for B in bases:
        F = frames[B].copy()
        F["l0"] = F[ycol + "0"] - F[ycol + "0"].mean()
        cols = []
        for (lo, hi), lb in list(zip(bands, labs))[1:]:
            F[lb] = ((F.y0 > lo) & (F.y0 <= hi)).astype(float)
            cols.append(lb)
        r = sm.OLS(F[ycol], sm.add_constant(F[["g", "l0"] + cols])).fit(cov_type="HC1")
        counts = {lb: int(((F.y0 > lo) & (F.y0 <= hi)).sum()) for (lo, hi), lb in zip(bands, labs)}
        out[str(B)] = {lb: (float(r.params[lb]), float(r.bse[lb])) for lb in cols} | {"counts": counts}
        # test: >30k equal to 20-30k (flat top)
        out[str(B)]["top_minus_2030"] = (float(r.params[">30k"] - r.params["20-30k"]),
                                         float(np.sqrt(r.cov_params().loc[">30k", ">30k"] + r.cov_params().loc["20-30k", "20-30k"]
                                                       - 2 * r.cov_params().loc[">30k", "20-30k"])))
    res["bands"][ycol] = out


# panel check
def fe_ssr(s, ycol, xc):
    W = Within(s.iso_code, s.year)
    Y, X = W(s[ycol].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    return float(e @ e), b


res["panel"] = {}
for ycol in ["lnCI", "lnPy"]:
    out = {}
    for B in bases:
        end = min(B + 12, 2022)
        s = d[(d.year >= B) & (d.year <= end)].copy()
        s["y0"] = s.iso_code.map(pmean("lny", B - 2, B + 2))
        lv = pmean(ycol, B - 2, B + 2)
        s["t_lv"] = (s.year - B) * s.iso_code.map(lv - lv.mean())
        s = s.dropna(subset=["y0", "t_lv", ycol])
        prof = []
        for m in GRID:
            s["t_lam"] = (s.year - B) * lam((s.y0 - m) / TAU)
            prof.append(fe_ssr(s, ycol, ["lny", "lny2", "t_lv", "t_lam"]))
        k = int(np.argmin([p[0] for p in prof]))
        out[str(B)] = {"m": float(GRID[k]), "y_mid_thousand": float(np.exp(GRID[k])), "coef": float(prof[k][1][-1]),
                       "n": int(len(s)), "N": int(s.iso_code.nunique())}
    res["panel"][ycol] = out

# ---------------------------------------------------------------- 2. policy numbers
# Table 2 estimates (revision_estimates.json, ekc_v1417.py tau profile for tau free)
_A = json.load(open(os.path.join(OUT, "revision_estimates.json")))["all"]["A_tau1"]
P = {"tau1": dict(Theta=_A["Theta"][0], mu=_A["mu"][0], gamma=_A["gamma"][0], gamma_se=_A["gamma"][1], tau=1.0),
     "taufree": dict(Theta=0.7126092245221729, mu=3.046552949032386, gamma=0.027083808423121396,
                     gamma_se=0.007263050880130254, tau=0.48)}
gy = 0.022
t22 = 2022 - 1990


def yTS(p, gamma, t):
    M = p["Theta"] * (gy + gamma) - gy
    return np.exp(p["mu"] - gamma * t) * (gy / M) ** p["tau"] if M > 0 else np.inf


def wait(p, gamma, y0):
    """Years from 2022 until a country at income y0 (growing at gy) passes y^TS."""
    # ln y0 + gy s = ln yTS(t22 + s) = ln yTS(t22) - gamma s
    return max(0.0, (np.log(yTS(p, gamma, t22)) - np.log(y0)) / (gy + gamma))


inc22 = d[d.year == 2022].set_index("iso_code").y
res["policy"] = {"median_income_2022": float(inc22.median()), "gy": gy}
for lab, p in P.items():
    o = {"yTS_2022": float(yTS(p, p["gamma"], t22))}
    for y0 in [3.0, 5.0, 10.0, float(inc22.median())]:
        w = wait(p, p["gamma"], y0)
        w_hi = wait(p, p["gamma"] + p["gamma_se"], y0)
        w_lo = wait(p, max(p["gamma"] - p["gamma_se"], 1e-4), y0)
        # gamma that halves the wait
        gs = np.linspace(p["gamma"], 0.3, 20001)
        half = next((float(g) for g in gs if wait(p, g, y0) <= w / 2), None)
        o[f"{y0:.1f}k"] = {"wait": w, "wait_gamma_plus_se": w_hi, "wait_gamma_minus_se": w_lo, "gamma_halving": half}
    o["share_countries_below_yTS_2022"] = float((inc22 < yTS(p, p["gamma"], t22)).mean())
    res["policy"][lab] = o

# ---------------------------------------------------------------- 3. figure coordinates
fig = {}
for lab, p in P.items():
    m22 = p["mu"] - p["gamma"] * t22
    ys = np.exp(np.linspace(np.log(1), np.log(130), 40))
    fig[lab] = [(float(y), float(1 - p["Theta"] * lam((np.log(y) - m22) / p["tau"]))) for y in ys]
res["figure_model_elasticity_2022"] = fig

with open(os.path.join(OUT, "v1444_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

# ---------------------------------------------------------------- log
for ycol in ["lnCI", "lnPy"]:
    print(f"\n=== Moving thresholds, long differences, {ycol}, tau = {TAU}")
    for B in bases:
        o = res["longdiff"][ycol][str(B)]
        print(B, "N", o["N"], "m %.2f ($%.1fk)" % (o["m"], o["y_mid_thousand"]), "coef %.4f" % o["coef_on_share"],
              "SSR %.4f flat-limit %.4f" % (o["ssr"], o["ssr_flat"]), "income p10/50/90", [round(x, 1) for x in o["income_p10_p50_p90"]],
              "share above mid %.2f" % o["share_above_mid"])
    print("bootstrap", json.dumps(res["longdiff"][ycol]["bootstrap"]))
    print(f"--- bands, {ycol}")
    for B in bases:
        print(B, {k: (round(v[0], 4), round(v[1], 4)) if isinstance(v, tuple) else v for k, v in res["bands"][ycol][str(B)].items()})
    print(f"--- panel, {ycol}", res["panel"][ycol])
print("\n=== Policy", json.dumps(res["policy"], indent=1))
