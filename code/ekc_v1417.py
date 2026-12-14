"""Remaining points of the v14.15 referee review (v14.17).

1. Profile of the emission-intensity equation over the dispersion tau (Table 1 specification,
   country effects, all countries): Theta, its standard error, gamma, the time-series margin and
   the SSR at each tau on a grid; the profile-likelihood interval for tau.
2. Exposure design (Table 3): (a) adding trend x initial log carbon intensity (mean of the first
   five years with data up to 2000, centred) to the main row; (b) without ln y and (ln y)^2;
   (c) a post-1990 slope break relative to the country's exposure pre-trend; (d) the event study
   after removing the exposure-specific linear trend estimated on 1965-89.
3. Income instrument (Table 6): (a) joint Wald test of the five-year lead across ln y and the
   four outcomes (stacked, clustered by country) and the minimum detectable lead effect (80 per
   cent power, 5 per cent test: 2.8 standard errors); (b) control function with the
   year-effects first stage and a country-cluster bootstrap (199 draws); (c) how stable main
   export partners are: 1965-74 versus 2010-19.
4. Driscoll-Kraay standard errors (Newey-West over years, 3 lags) for the key year-effects
   coefficients of Tables 3, 4 and 5; and Table 4, Panel B, without the income controls.
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge
from ekc_ivtools import partners, shift_share, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
NBOOT = int(sys.argv[3]) if len(sys.argv) > 3 else 199
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
z = lambda x: (x - x.mean()) / x.std()
res = {}


def ols(s, y, xc, fe2="year", dk_lags=3):
    """Two-way (or one-way) FE OLS; country-clustered and Driscoll-Kraay standard errors."""
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s[fe2]) if fe2 else Within(s.iso_code)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    A = np.linalg.pinv(X.T @ X)
    S, G = _clustered(X, e, s.iso_code.values)
    Vc = A @ (S.T @ S) @ A * G / (G - 1)
    # Driscoll-Kraay: cross-sectional sums of scores by year, Bartlett kernel
    _, ti = np.unique(s.year.values, return_inverse=True)
    T = ti.max() + 1
    H = np.column_stack([np.bincount(ti, X[:, k] * e, T) for k in range(X.shape[1])])
    Om = H.T @ H
    for l in range(1, dk_lags + 1):
        w = 1 - l / (dk_lags + 1)
        Gm = H[l:].T @ H[:-l]
        Om += w * (Gm + Gm.T)
    Vd = A @ Om @ A
    return {c: (float(b[k]), float(np.sqrt(Vc[k, k])), float(np.sqrt(Vd[k, k]))) for k, c in enumerate(xc)} | {
        "n": int(len(s)), "N": int(s.iso_code.nunique())}


# ================================================================== 1. tau profile
s = d.dropna(subset=["lnPy"])
lny, t = s.lny.values, s.t.values
W1 = Within(s.iso_code)
gy = mean_growth(s)
prof = []
p0 = [1.7, np.log(95), 0.025]
for tau in [0.3, 0.4, 0.48, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]:
    r = fit(lambda p: hinge(lny, p[1] - p[2] * t, p[0], tau), s.lnPy.values, [1.0 if tau < 0.8 else 1.7, np.log(40) if tau < 0.8 else np.log(95), 0.025], W1, s.iso_code)
    sd = np.sqrt(np.diag(r["V"]))
    mg = delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"])
    prof.append(dict(tau=tau, Theta=(float(r["p"][0]), float(sd[0])), gamma=(float(r["p"][2]), float(sd[2])),
                     margin=mg, ssr=r["ssr"], p_theta_gt1=float(stats.norm.sf((r["p"][0] - 1) / sd[0]))))
ssr_min = min(q["ssr"] for q in prof)
n = len(s)
for q in prof:
    q["LR"] = float(n * np.log(q["ssr"] / ssr_min))         # likelihood-ratio statistic, Gaussian errors
res["tau_profile"] = {"n": n, "gy": gy, "grid": prof}

# ================================================================== 2. exposure design
lnK90 = np.log(d.loc[d.year == 1990, "Kws_world"].iloc[0])
d["dlnK"] = np.log(d.Kws_world.where(d.Kws_world > 0)) - lnK90
e = d[d.x_fe.notna()].copy()
e["xz"] = z(e.x_fe)
e["xK"] = e.xz * e.dlnK.fillna(e.dlnK.min()).where(e.year >= 1990, 0.0)
e.loc[e.year < 1990, "xK"] = 0.0
e["xt"] = e.xz * e.t
first = e[e.year <= 2000].sort_values("year").groupby("iso_code").head(5).groupby("iso_code")[["lnCI", "lnEI"]].mean()
for v in ["lnCI", "lnEI"]:
    e[v + "0"] = e.iso_code.map(first[v] - first[v].mean())
    e["t_" + v + "0"] = e.t * e[v + "0"]
e["post"] = (e.year >= 1990).astype(float)
e["xbreak"] = e.xz * (e.year - 1990) * e.post
ex = {}
for ycol in ["lnCI", "lnEI"]:
    ex[ycol] = {"main": ols(e, ycol, ["xK", "xt", "lny", "lny2"]),
                "initial_level": ols(e, ycol, ["xK", "xt", "lny", "lny2", "t_" + ycol + "0"]),
                "no_income": ols(e, ycol, ["xK", "xt"]),
                "break": ols(e, ycol, ["xbreak", "xt", "lny", "lny2"]),
                "break_initial_level": ols(e, ycol, ["xbreak", "xt", "lny", "lny2", "t_" + ycol + "0"])}
# event study relative to the pre-1990 exposure trend: estimate x * t on 1965-89 (with the
# period dummies only after 1990), so post-1990 coefficients are deviations from the pre-trend
e["per"] = (np.minimum(e.year, 2019) // 5) * 5
post_pers = [p for p in sorted(e.per.unique()) if p >= 1990]
for pp in post_pers:
    e[f"xp{pp}"] = e.xz * (e.per == pp)
for ycol in ["lnCI", "lnEI"]:
    r = ols(e, ycol, ["xt"] + [f"xp{pp}" for pp in post_pers] + ["lny", "lny2"])
    ex[ycol]["event_detrended"] = {int(pp): r[f"xp{pp}"][:2] for pp in post_pers} | {"pretrend": r["xt"][:2]}
ex["n"], ex["N"] = int(len(e)), int(e.iso_code.nunique())
res["exposure"] = ex

# ================================================================== 4. time-effect table: DK errors, no income controls
for v in ["lny", "lnP", "lnPy", "lnCI"]:
    m = d[(d.year >= 1988) & (d.year <= 1992)].groupby("iso_code")[v].mean()
    d["t_" + v + "90"] = d.t * d.iso_code.map(m - m.mean())
sig = 1 / (1 + np.exp(-(d[(d.year >= 1988) & (d.year <= 1992)].groupby("iso_code").lny.mean() - 4.555)))
d["t_sig"] = d.t * d.iso_code.map(z(sig))
vd = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
fc = vd[(vd.year >= 1988) & (vd.year <= 1992)].groupby("iso_code").v2stfisccap.mean()
fc = fc.reindex(d.iso_code.unique()).dropna()
d["t_fc"] = d.t * d.iso_code.map(z(fc))
s = d[d.year >= 1990].dropna(subset=["t_lny90"])
te = {}
for y in ["lnP", "lnPy", "lnCI"]:
    te[y] = {"base": ols(s, y, ["lny", "lny2", "t_lny90"]),
             "level": ols(s, y, ["lny", "lny2", "t_lny90", f"t_{y}90"]),
             "sig_level": ols(s, y, ["lny", "lny2", "t_sig", f"t_{y}90"]),
             "base_no_income": ols(s, y, ["t_lny90"]),
             "level_no_income": ols(s, y, ["t_lny90", f"t_{y}90"])}
    if y != "lnP":
        te[y]["fiscal"] = ols(s, y, ["lny", "lny2", "t_lny90", f"t_{y}90", "t_fc"])
res["timeeffect"] = te

# ================================================================== 3. income instrument
d["lnP_"] = d.lnP
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
tw2, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"), 2010, 2019)
Jc = list(P["Jc"])


def main_partner(f):
    out = {}
    for i in d.iso_code.unique():
        w = f(i, Jc)
        if w is None:
            continue
        w = np.where(np.array(Jc) == i, 0.0, w)
        if w.sum() > 0:
            out[i] = Jc[int(np.argmax(w))]
    return pd.Series(out)


main = main_partner(tw)
main2 = main_partner(tw2)
cnt = main.value_counts()
grp = main.where(main.map(cnt) >= 3, "other")
both = pd.concat([main.rename("m70"), main2.rename("m10")], axis=1).dropna()
both["g70"] = both.m70.map(lambda j: j if cnt.get(j, 0) >= 3 else "other")
res["main_partner_stability"] = {"countries": int(len(both)), "same_main_partner": float((both.m70 == both.m10).mean()),
                                 "same_group": float((both.g70 == both.m10.where(both.m10.isin(both.g70.unique()), "other")).mean()),
                                 "main_partner_2010s": {str(k): int(v) for k, v in both.m10.value_counts().head(8).items()}}
d["mp"] = d.iso_code.map(grp)


def w_lmo(i, J):
    b = tw(i, J)
    if b is None or i not in main.index:
        return None
    return b * (np.array(J) != main[i])


d = d.merge(shift_share(d, P, w_lmo, "z_lmo"), on=["iso_code", "year"], how="left")
d["zu"] = d.z_lmo / d.iso_code.map(P["xsh"])
d = d.sort_values(["iso_code", "year"])
d["zu_lead5"] = d.groupby("iso_code").zu.shift(-5)
d["mpy"] = d.mp.astype(str) + "_" + d.year.astype(str)
Y = ["lny", "lnP_", "lnPy", "lnEI", "lnCI"]
lead = {}
for fe2 in ["year", "mpy"]:
    sl = d.dropna(subset=["zu", "zu_lead5", "mp"] + Y)
    W = Within(sl.iso_code, sl[fe2])
    Z = W(sl[["zu", "zu_lead5"]].values.astype(float))
    A = np.linalg.pinv(Z.T @ Z)
    _, ci = np.unique(sl.iso_code.values, return_inverse=True)
    G = ci.max() + 1
    bl, scores = [], []
    for y in Y:
        yy = W(sl[y].values)
        b = A @ Z.T @ yy
        ee = yy - Z @ b
        bl.append(b[1])
        sc = np.column_stack([np.bincount(ci, Z[:, k] * ee, G) for k in range(2)]) @ A.T
        scores.append(sc[:, 1])
    Sc = np.column_stack(scores)
    V = Sc.T @ Sc * G / (G - 1)
    bl = np.array(bl)
    wald = float(bl @ np.linalg.solve(V, bl))
    sev = np.sqrt(np.diag(V))
    lead[fe2] = {"coef": {y: (float(b), float(se)) for y, b, se in zip(Y, bl, sev)},
                 "joint_wald": wald, "df": len(Y), "p": float(stats.chi2.sf(wald, len(Y))),
                 "joint_outcomes_only_p": float(stats.chi2.sf(float(bl[1:] @ np.linalg.solve(V[1:, 1:], bl[1:])), len(Y) - 1)),
                 "mde": {y: float(2.8 * se) for y, se in zip(Y, sev)}}
res["lead_test"] = lead

# control function with the year-effects first stage, cluster bootstrap
s = d.dropna(subset=["zu", "lnPy"]).copy().reset_index(drop=True)
gy = mean_growth(s)


def cf(s, p0=(1.7, np.log(95), 0.025, 0.0)):
    Wtw = Within(s.iso_code, s.year)
    Xf = Wtw(s[["zu"]].values.astype(float))
    ly = Wtw(s.lny.values)
    v = ly - Xf @ np.linalg.lstsq(Xf, ly, rcond=None)[0]
    lny, t = s.lny.values, s.t.values
    W = Within(s.iso_code)
    r = fit(lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * v, s.lnPy.values, list(p0), W, s.iso_code)
    return r


r = cf(s)
mg = delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"])
rng = np.random.default_rng(20261128)
isos = s.iso_code.unique()
idx = {i: np.flatnonzero(s.iso_code.values == i) for i in isos}
draws = []
for b in range(NBOOT):
    pick = rng.choice(isos, len(isos), replace=True)
    parts = []
    for k, i in enumerate(pick):
        g = s.iloc[idx[i]].copy()
        g["iso_code"] = f"{i}_{k}"
        parts.append(g)
    sb = pd.concat(parts, ignore_index=True)
    try:
        rb = cf(sb, r["p"])
        pb = rb["p"]
        draws.append([pb[0], pb[2], pb[3], pb[0] * (gy + pb[2]) - gy])
    except Exception:
        continue
D = np.array(draws)
res["cf_yearfe"] = {"p": r["p"].tolist(), "se_analytic": np.sqrt(np.diag(r["V"])).tolist(), "margin": mg, "n": int(r["n"]),
                    "boot": {"draws": int(len(D)), "se": D.std(0, ddof=1).tolist(),
                             "ci95": np.percentile(D, [2.5, 97.5], axis=0).tolist(),
                             "names": ["Theta", "gamma", "cf_coef", "margin"]}}

with open(os.path.join(OUT, "v1417_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
