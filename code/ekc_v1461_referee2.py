"""v14.61 referee round (technical points 1, 3, 4, 5): new estimates for the current margin.

Part A  Inference that allows for common shocks. The headline levels fits (tau free, tau = 1) identify gamma from
        the time path that all countries share, so country clustering can overstate precision. Driscoll-Kraay
        covariance (Newey-West with 4 lags on yearly sums of the scores) and two-way clustering (country and
        year); the 1,000 parameter draws of Tables 4-5 are redrawn from the Driscoll-Kraay covariance.
Part B  Gamma by sample end year (levels, tau free and tau = 1, country effects, sample from 1965).
Part C  Thresholds that move with the measured world cost index instead of a linear trend:
        m_t = mu + eta * dlnC_t, 1990-2022 (cost index as in ekc_v1460_cost_policy.py). Current margin uses
        the rate eta * (fall in ln cost); projections use the 1990-2022 and 2010-22 average rates of cost decline.
Part D  Current margins at each country's own income growth (2010-22 mean), headline and tau = 1.
Part E  The group-specific logistic system (Kaya split, common tau, gamma_E >= 0) as a current-margin estimator.
Part F  Profile over tau: refit with tau fixed on a grid; 2022 crossing income, $5,000 wait, Theta, SSR.
Part G  Draw intervals for Table 3 (1990 median threshold, 2022 crossing income), the four levels columns, and the
        high-income sample at cut-offs of $10,000, $15,000 and $20,000 of median income.
Part H  Long differences with other endpoints (1985-89 to 2013-17; 1995-99 to 2018-22; headline 1990-94 to 2018-22).
Writes output/v1461_referee2.json.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, openpyxl
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_v1461_common import fit_levels, current_margin, wait_years, crossing_income, sp, lam, Demean, model_fn, gamma_of

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
ND = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
GY = 0.022
rng = np.random.default_rng(146122)
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[d.year >= 1965].reset_index(drop=True)
s22 = d[d.year == 2022].reset_index(drop=True); x22, pop22 = s22.lny.values, s22.population.values
res = {}
q90 = lambda a: [float(np.nanpercentile(np.array(a, float), 5)), float(np.nanpercentile(np.array(a, float), 95))]


def jac_resid(s, spec, p, year_fe=False, yv="lnPy"):
    s = s.reset_index(drop=True); D = Demean(s, year_fe); y = D(s[yv].values.astype(float))
    f, _ = model_fn(spec); x = s.lny.values; t = s.t.values.astype(float)
    rf = lambda q: y - D(f(q, x, t)); e = rf(p); h = 1e-6 * np.maximum(1, np.abs(p))
    J = np.column_stack([(rf(p + h[j] * np.eye(len(p))[j]) - rf(p - h[j] * np.eye(len(p))[j])) / (2 * h[j]) for j in range(len(p))])
    return J, e, s


def covs(s, spec, p, lags=4):
    """Country-clustered, year-clustered, two-way and Driscoll-Kraay covariances."""
    J, e, s = jac_resid(s, spec, p); A = np.linalg.pinv(J.T @ J); k = len(p)
    gi = pd.factorize(s.iso_code)[0]; yi = s.year.values; yrs = np.sort(np.unique(yi)); hi = np.searchsorted(yrs, yi)
    Sg = np.column_stack([np.bincount(gi, J[:, j] * e) for j in range(k)])
    St = np.column_stack([np.bincount(hi, J[:, j] * e, len(yrs)) for j in range(k)])
    G, T = Sg.shape[0], St.shape[0]
    Vc = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    Vt = A @ (St.T @ St) @ A * T / (T - 1)
    Vh = A @ ((J * e[:, None]).T @ (J * e[:, None])) @ A
    Om = St.T @ St
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1); C = St[l:].T @ St[:-l]; Om = Om + w * (C + C.T)
    Vdk = A @ Om @ A * T / (T - 1)
    return {"country": Vc, "year": Vt, "twoway": Vc + Vt - Vh, "dk": Vdk}


def draws(p, V, n=ND):
    return rng.multivariate_normal(p, (V + V.T) / 2, n, check_valid="ignore")


def margin_stats(spec, p, g=GY):
    M = current_margin(spec, p, x22, 32.0, g)
    return M, crossing_income(spec, p, 2022, g), wait_years(spec, p, 5.0, 2022, g)


def summary(spec, p, V, label):
    M, yc, w = margin_stats(spec, p)
    Y, S, W, P = [], [], [], []
    for pp in draws(p, V):
        Mi, yi, wi = margin_stats(spec, pp); Y.append(yi); S.append((Mi > 0).mean()); W.append(wi); P.append(pop22[Mi <= 0].sum() / pop22.sum())
    o = {"y_cross": yc, "share_pos": float((M > 0).mean()), "pop_nonpos": float(pop22[M <= 0].sum() / pop22.sum()), "wait": w,
         "ci90": {"y_cross": q90(Y), "share_pos": q90(S), "wait": q90(W), "pop_nonpos": q90(P)}}
    print(label, json.dumps(o), flush=True); return o


# ---------------- Part A
F = {k: fit_levels(d, k) for k in ("logit_free", "logit_tau1")}
res["A"] = {}
for spec in ("logit_free", "logit_tau1"):
    p = F[spec]["p"]; C = covs(d, spec, p)
    res["A"][spec] = {"p": list(map(float, p)), "names": F[spec]["names"],
                      "se": {k: list(map(float, np.sqrt(np.diag(v)))) for k, v in C.items()},
                      "country": summary(spec, p, C["country"], spec + " country"),
                      "dk": summary(spec, p, C["dk"], spec + " dk"),
                      "twoway": summary(spec, p, C["twoway"], spec + " twoway")}
    print("A", spec, json.dumps(res["A"][spec]["se"]), flush=True)

# ---------------- Part B: gamma by sample end
res["B"] = {}
for end in (1995, 2000, 2005, 2009, 2013, 2016, 2019, 2022):
    s = d[d.year <= end].reset_index(drop=True); o = {}
    for spec in ("logit_free", "logit_tau1"):
        f = fit_levels(s, spec); C = covs(s, spec, f["p"])
        gi = 3 if spec == "logit_free" else 2
        o[spec] = {"gamma": float(f["p"][gi]), "se_country": float(np.sqrt(C["country"][gi, gi])), "se_dk": float(np.sqrt(C["dk"][gi, gi])),
                   "theta": float(f["p"][0]), "tau": float(np.exp(f["p"][2])) if spec == "logit_free" else 1.0, "n": f["n"]}
    res["B"][end] = o; print("B", end, json.dumps(o), flush=True)

# ---------------- Part C: thresholds move with the world cost index
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [c for c in r if c is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float):
        wind[int(r[0])] = float(r[1])
rows = [[c for c in r if c is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
pv = [r for r in rows if r and r[0] == "Solar photovoltaic"][2][1:]
solar = {2010 + i: float(v) for i, v in enumerate(pv)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv")); mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010):
    solar[yr] = solar[2010] * mod[yr] / mod[2010]
yrs_c = sorted(set(wind) & set(solar))
lnC = pd.Series({y: 0.5 * (np.log(wind[y]) + np.log(solar[y])) for y in yrs_c}); dlnC = lnC - lnC[1990]
sc = d[(d.year >= 1990) & (d.year <= 2022)].copy(); sc["c"] = sc.year.map(dlnC); sc = sc.dropna(subset=["c"]).reset_index(drop=True)
Dc = Demean(sc); yc_ = Dc(sc.lnPy.values); xc, cc = sc.lny.values, sc.c.values


def fcost(q, x, c):  # Theta, mu, ln tau, eta: m_t = mu + eta * dlnC_t
    tau = np.exp(q[2]); return -q[0] * tau * sp((x - q[1] - q[3] * c) / tau)


rc = lambda q: yc_ - Dc(fcost(q, xc, cc)); best = None
for th0 in (0.5, 1.2):
    for mu0 in (np.log(10), np.log(30)):
        for lt0 in (np.log(0.5), 0.0):
            r = least_squares(rc, [th0, mu0, lt0, 0.1], x_scale="jac", max_nfev=6000)
            if best is None or r.cost < best.cost: best = r
qc = best.x; e = rc(qc); h = 1e-6 * np.maximum(1, np.abs(qc))
J = np.column_stack([(rc(qc + h[j] * np.eye(4)[j]) - rc(qc - h[j] * np.eye(4)[j])) / (2 * h[j]) for j in range(4)])
A_ = np.linalg.pinv(J.T @ J); gi_ = pd.factorize(sc.iso_code)[0]; G_ = gi_.max() + 1
Sg = np.column_stack([np.bincount(gi_, J[:, j] * e) for j in range(4)]); Vcc = A_ @ (Sg.T @ Sg) @ A_ * G_ / (G_ - 1)
hy = np.searchsorted(np.sort(sc.year.unique()), sc.year.values); St = np.column_stack([np.bincount(hy, J[:, j] * e) for j in range(4)])
Om = St.T @ St
for l in range(1, 5):
    w = 1 - l / 5; Cm = St[l:].T @ St[:-l]; Om = Om + w * (Cm + Cm.T)
Vcdk = A_ @ Om @ A_ * St.shape[0] / (St.shape[0] - 1)
rate_9022 = float(-(dlnC[2022] - dlnC[1990]) / 32); rate_1022 = float(-(dlnC[2022] - dlnC[2010]) / 12)


def cost_margin(q, x, g=GY, rate=rate_9022, year=2022):
    tau = np.exp(q[2]); gam = q[3] * rate  # thresholds fall at eta * (rate of cost decline)
    u = x - q[1] - q[3] * dlnC[year]
    return q[0] * lam(u / tau) * (g + gam) - g


def cost_stats(q, rate):
    M = cost_margin(q, x22, rate=rate)
    yy = np.exp(np.linspace(np.log(0.2), np.log(500), 4000)); Mg = cost_margin(q, np.log(yy), rate=rate)
    pos = np.nonzero(Mg > 0)[0]; ycr = float(yy[pos[0]]) if len(pos) else np.inf
    tau = np.exp(q[2]); gam = q[3] * rate; s_ = np.arange(0, 300, 0.05)
    u = np.log(5.0) - q[1] - q[3] * dlnC[2022] + (GY + gam) * s_
    Mw = q[0] * lam(u / tau) * (GY + gam) - GY; pw = np.nonzero(Mw > 0)[0]
    return M, ycr, (float(s_[pw[0]]) if len(pw) else np.inf)


res["C"] = {"p": list(map(float, qc)), "se_country": list(map(float, np.sqrt(np.diag(Vcc)))), "se_dk": list(map(float, np.sqrt(np.diag(Vcdk)))),
            "ssr": float(e @ e), "n": int(len(sc)), "rate_cost_decline_1990_2022": rate_9022, "rate_cost_decline_2010_2022": rate_1022}
for lab, rate in (("rate9022", rate_9022), ("rate1022", rate_1022)):
    M, ycr, w = cost_stats(qc, rate); Y, S, W, P = [], [], [], []
    for pp in draws(qc, Vcdk):
        Mi, yi, wi = cost_stats(pp, rate); Y.append(yi); S.append((Mi > 0).mean()); W.append(wi); P.append(pop22[Mi <= 0].sum() / pop22.sum())
    res["C"][lab] = {"implied_gamma": float(qc[3] * rate), "y_cross": ycr, "share_pos": float((M > 0).mean()), "pop_nonpos": float(pop22[M <= 0].sum() / pop22.sum()),
                     "wait": w, "ci90_dk": {"y_cross": q90(Y), "share_pos": q90(S), "wait": q90(W), "pop_nonpos": q90(P)}}
# same sample and period with the linear trend, for comparison
ftr = fit_levels(sc, "logit_free"); res["C"]["trend_same_sample"] = {"p": list(map(float, ftr["p"])), "ssr": ftr["ssr"]}
print("C", json.dumps(res["C"]), flush=True)

# ---------------- Part D: own growth
s10 = d[d.year == 2010].set_index("iso_code").lny; s22i = s22.set_index("iso_code")
g_own = ((s22i.lny - s10.reindex(s22i.index)) / 12).values
res["D"] = {"growth_quantiles": list(map(float, np.nanpercentile(g_own, [10, 25, 50, 75, 90])))}
for spec in ("logit_free", "logit_tau1"):
    p = F[spec]["p"]; ok = np.isfinite(g_own)
    M_c = current_margin(spec, p, x22, 32.0, GY); M_o = current_margin(spec, p, x22, 32.0, np.where(ok, g_own, GY))
    th = p[0]; gam = gamma_of(spec, p)
    o = {"share_pos_common": float((M_c > 0).mean()), "share_pos_own": float((M_o > 0).mean()),
         "pop_nonpos_common": float(pop22[M_c <= 0].sum() / pop22.sum()), "pop_nonpos_own": float(pop22[M_o <= 0].sum() / pop22.sum()),
         "agree": float(((M_c > 0) == (M_o > 0)).mean()), "n_switch_to_pos": int(((M_c <= 0) & (M_o > 0)).sum()), "n_switch_to_neg": int(((M_c > 0) & (M_o <= 0)).sum()),
         "growth_ceiling": float(th * gam / (1 - th)) if th < 1 else np.inf,
         "n_above_ceiling": int((g_own > th * gam / (1 - th)).sum()) if th < 1 else 0}
    big = {}
    for c in ("CHN", "IND", "USA", "IDN", "BRA", "NGA", "PAK", "BGD", "VNM", "TUR"):
        i = np.nonzero(s22.iso_code.values == c)[0]
        if len(i): i = i[0]; big[c] = {"y": float(np.exp(x22[i])), "g": float(g_own[i]), "M_common": float(M_c[i]), "M_own": float(M_o[i])}
    o["countries"] = big
    # world-emissions condition with own growth
    n_i = (np.log(s22i.population) - np.log(d[d.year == 2010].set_index("iso_code").population.reindex(s22i.index))) / 12
    okk = n_i.notna().values & ok
    o["emissions_weighted_n_minus_M_own"] = float(np.average((n_i.values - M_o)[okk], weights=s22i.co2.values[okk]))
    res["D"][spec] = o; print("D", spec, json.dumps(o), flush=True)

# ---------------- Part E: Kaya split (common tau, gamma_E >= 0)
Dk = Demean(d); YE = Dk(d.lnEI.values); YC = Dk(d.lnCI.values); xk, tk = d.lny.values, d.t.values.astype(float)


def kres(q):  # thE, muE, gE, thC, muC, gC, ltau
    tau = np.exp(q[6])
    fE = -q[0] * tau * sp((xk - q[1] + q[2] * tk) / tau); fC = -q[3] * tau * sp((xk - q[4] + q[5] * tk) / tau)
    return np.r_[YE - Dk(fE), YC - Dk(fC)]


lb = [0.001, -5, 0.0, 0.001, -5, 0.0, np.log(0.12)]; ub = [4, 10, 0.2, 4, 10, 0.2, np.log(3)]
best = None
for p0 in ([1.0, 3.0, 0.005, 0.3, 4.0, 0.04, np.log(0.67)], [1.6, 3.8, 0.01, 0.66, 5.4, 0.045, 0.0], [0.8, 4.4, 0.0, 0.1, 4.4, 0.09, np.log(0.5)]):
    r = least_squares(kres, p0, bounds=(lb, ub), x_scale="jac", max_nfev=8000)
    if best is None or r.cost < best.cost: best = r
qk = best.x; ek = kres(qk); h = 1e-6 * np.maximum(1, np.abs(qk))
Jk = np.column_stack([(kres(qk + h[j] * np.eye(7)[j]) - kres(qk - h[j] * np.eye(7)[j])) / (2 * h[j]) for j in range(7)])
free = [j for j in range(7) if not (j in (2, 5) and qk[j] < 1e-6)]   # gamma at its bound is held fixed
Jf = Jk[:, free]; Af = np.linalg.pinv(Jf.T @ Jf); gk = np.r_[pd.factorize(d.iso_code)[0]] ; gk2 = np.r_[gk, gk]; Gk = gk.max() + 1
Sk = np.column_stack([np.bincount(gk2, Jf[:, j] * ek) for j in range(len(free))]); Vf = Af @ (Sk.T @ Sk) @ Af * Gk / (Gk - 1)
Vk = np.zeros((7, 7)); Vk[np.ix_(free, free)] = Vf


def kaya_margin(q, x, g=GY, t=32.0, gfut=None):
    tau = np.exp(q[6]); gE, gC = max(q[2], 0), max(q[5], 0)
    LE = lam((x - q[1] + gE * t) / tau); LC = lam((x - q[4] + gC * t) / tau)
    return q[0] * LE * (g + gE) + q[3] * LC * (g + gC) - g


def kaya_stats(q):
    M = kaya_margin(q, x22); yy = np.exp(np.linspace(np.log(0.2), np.log(500), 4000)); Mg = kaya_margin(q, np.log(yy))
    pos = np.nonzero(Mg > 0)[0]; ycr = float(yy[pos[0]]) if len(pos) else np.inf
    s_ = np.arange(0, 300, 0.05); tau = np.exp(q[6]); gE, gC = max(q[2], 0), max(q[5], 0)
    xE = np.log(5.0) - q[1] + gE * 32 + (GY + gE) * s_; xC = np.log(5.0) - q[4] + gC * 32 + (GY + gC) * s_
    Mw = q[0] * lam(xE / tau) * (GY + gE) + q[3] * lam(xC / tau) * (GY + gC) - GY; pw = np.nonzero(Mw > 0)[0]
    return M, ycr, (float(s_[pw[0]]) if len(pw) else np.inf)


M, ycr, w = kaya_stats(qk); Y, S, W, P, A_ = [], [], [], [], []
for pp in draws(qk, Vk):
    Mi, yi, wi = kaya_stats(pp); Y.append(yi); S.append((Mi > 0).mean()); W.append(wi); P.append(pop22[Mi <= 0].sum() / pop22.sum())
    A_.append((((Mi > 0) == (current_margin("logit_free", F["logit_free"]["p"], x22, 32.0, GY) > 0))).mean())
Mh = current_margin("logit_free", F["logit_free"]["p"], x22, 32.0, GY)
res["E"] = {"p": list(map(float, qk)), "se": list(map(float, np.sqrt(np.diag(Vk)))), "ssr": float(ek @ ek),
            "y_cross": ycr, "share_pos": float((M > 0).mean()), "pop_nonpos": float(pop22[M <= 0].sum() / pop22.sum()), "wait": w,
            "agree_with_headline": float(((M > 0) == (Mh > 0)).mean()),
            "ci90": {"y_cross": q90(Y), "share_pos": q90(S), "wait": q90(W), "pop_nonpos": q90(P)}}
print("E", json.dumps(res["E"]), flush=True)

# ---------------- Part F: profile over tau
res["F"] = {}
Dd = Demean(d); yd = Dd(d.lnPy.values); xd, td = d.lny.values, d.t.values.astype(float)
for tau in (0.3, 0.4, 0.48, 0.6, 0.72, 0.85, 1.0, 1.2):
    rf = lambda q: yd - Dd(-q[0] * tau * sp((xd - q[1] + q[2] * td) / tau)); best = None
    for th0 in (0.5, 1.2):
        for mu0 in (np.log(10), np.log(40)):
            r = least_squares(rf, [th0, mu0, 0.02], x_scale="jac", max_nfev=6000)
            if best is None or r.cost < best.cost: best = r
    q = best.x; pp = np.array([q[0], q[1], np.log(tau), q[2]])
    M, yc_t, w = margin_stats("logit_free", pp)
    res["F"][str(tau)] = {"theta": float(q[0]), "gamma": float(q[2]), "ssr": float(2 * best.cost), "y_cross": yc_t, "wait": w,
                          "share_pos": float((M > 0).mean()), "pop_nonpos": float(pop22[M <= 0].sum() / pop22.sum())}
    print("F", tau, json.dumps(res["F"][str(tau)]), flush=True)

# ---------------- Part G: draw intervals for Table 3, high-income cut-offs
med = d.groupby("iso_code").y.median()
res["G"] = {}
for lab, cut in (("all", None), ("hi10", 10.0), ("hi15", 15.0), ("hi20", 20.0)):
    s = d if cut is None else d[d.iso_code.isin(med[med > cut].index)].reset_index(drop=True)
    gy = 0.022 if cut is None else None
    if gy is None:
        from ekc_data import mean_growth
        gy = mean_growth(s)
    o = {"N": int(s.iso_code.nunique()), "g": gy}
    for spec in ("logit_tau1", "logit_free"):
        f = fit_levels(s, spec); p = f["p"]; C = covs(s, spec, p)
        thr90 = lambda pp: float(np.exp(pp[1]))
        Y, T90 = [], []
        for pp in draws(p, C["country"]):
            Y.append(crossing_income(spec, pp, 2022, gy)); T90.append(thr90(pp))
        Ydk = [crossing_income(spec, pp, 2022, gy) for pp in draws(p, C["dk"])]
        o[spec] = {"theta": float(p[0]), "gamma": float(gamma_of(spec, p)), "tau": float(np.exp(p[2])) if spec == "logit_free" else 1.0,
                   "thr1990": float(np.exp(p[1])), "thr1990_ci90": q90(T90), "y_cross": crossing_income(spec, p, 2022, gy),
                   "y_cross_ci90": q90(Y), "y_cross_ci90_dk": q90(Ydk)}
    res["G"][lab] = o; print("G", lab, json.dumps(o), flush=True)

# ---------------- Part H: long-difference endpoints
res["H"] = {}
pm = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnPy"]].mean()
for (a1, b1, a2, b2) in ((1990, 1994, 2018, 2022), (1985, 1989, 2013, 2017), (1995, 1999, 2018, 2022), (1980, 1984, 2018, 2022)):
    LD = pm(a1, b1).join(pm(a2, b2), lsuffix="1", rsuffix="2").dropna()
    lhs, ly1, ly2 = (LD.lnPy2 - LD.lnPy1).values, LD.lny1.values, LD.lny2.values
    t1, t2 = (a1 + b1) / 2 - 1990, (a2 + b2) / 2 - 1990; gap = t2 - t1
    gld = float(np.mean((ly2 - ly1) / gap))
    o = {"N": int(len(LD)), "g": gld}
    for const in (False, True):
        fq = lambda q: -q[0] * sp(ly2 - q[1] + q[2] * t2) + q[0] * sp(ly1 - q[1] + q[2] * t1) + (q[3] * gap if const else 0)
        rq = lambda q: lhs - fq(q); bb = None
        for th0 in (0.8, 1.5, 2.5):
            for mu0 in (np.log(10), np.log(40)):
                r = least_squares(rq, [th0, mu0, 0.02] + ([0.0] if const else []), x_scale="jac", max_nfev=40000)
                if bb is None or r.cost < bb.cost: bb = r
        q = bb.x; e = rq(q); h = 1e-6 * np.maximum(1, np.abs(q))
        J = np.column_stack([(rq(q + h[k] * np.eye(len(q))[k]) - rq(q - h[k] * np.eye(len(q))[k])) / (2 * h[k]) for k in range(len(q))])
        Ai = np.linalg.pinv(J.T @ J); V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(q))
        Mlr = q[0] * (gld + q[2]) - gld; gr = np.array([gld + q[2], 0, q[0]] + ([0] if const else []))
        o["const" if const else "noconst"] = {"theta": [float(q[0]), float(np.sqrt(V[0, 0]))], "gamma": [float(q[2]), float(np.sqrt(V[2, 2]))],
                                              "M": [float(Mlr), float(np.sqrt(gr @ V @ gr))]} | ({"delta": [float(q[3]), float(np.sqrt(V[3, 3]))]} if const else {})
    res["H"][f"{a1}-{b1}_{a2}-{b2}"] = o; print("H", a1, a2, json.dumps(o), flush=True)

json.dump(res, open(os.path.join(OUT, "v1461_referee2.json"), "w"), indent=1, default=float)
