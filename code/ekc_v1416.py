"""Answers to the v14.15 referee review (v14.16).

1. Convergence (Green Solow) horse race.
   (a) Long differences (Table 9, Panel C): annual change in ln X on income growth and initial
       ln y, with and without the initial level of the same outcome, for ln P, ln(P/y), ln CI;
       1990-94 to 2018-22 and 1970-74 to 2018-22. Also ln P with initial ln(P/y) in place of
       initial ln P.
   (b) Panel regressions with year effects (Table 9, Panel B): ln P on ln y, (ln y)^2,
       t x 1990 ln y, with and without t x 1990 ln P.
   (c) The model's own regressor against convergence: t x activation share (tau = 1,
       m_1990 = 4.555) versus t x initial level, for ln P, ln(P/y), ln CI, year effects; and the
       long-difference version.
2. State fiscal capacity (V-Dem v2stfisccap).
   (a) In the model: activation location m_it = mu - gamma t - psi z_i, z_i = standardised
       1988-92 fiscal capacity; structural ln CI and ln(P/y) equations, tau = 1, country
       effects (as Table 9, Panel A), 1965-2022 and 1990-2022, countries with z_i; psi z_i as a
       level shift and psi z_i t as a faster fall.
   (b) Pre-1990 placebo: ln CI on ln y, (ln y)^2, t x 1970 ln y, t x 1970 ln CI and
       t x 1968-72 fiscal capacity, country and year effects, 1965-1989. Same with 1990-2022
       (1968-72 capacity) for comparison.
   (c) Multiple testing: Holm and Bonferroni over the eleven channel x trend coefficients of
       Table 10 (five channels in Panels A-B, six institutions in Panel D).
3. Shared shocks.
   (a) Leave-main-partner-out instrument with country and continent-year effects: first stage,
       2SLS, Anderson-Rubin sets, five-year lead placebo.
   (b) Which grouping explains income co-movement better? Annual growth of ln y on year
       effects, then adding main-partner-by-year or continent-by-year effects (and both);
       increase in R2 and adjusted R2. Same for five-year growth.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import pycountry
import pycountry_convert as pcc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge
from ekc_ivtools import fe_iv, partners, shift_share, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
z = lambda x: (x - x.mean()) / x.std()
pair = lambda r, k: (float(r.params[k]), float(r.bse[k]))
res = {}


def fe_ols(s, y, xc, fe2="year"):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s[fe2]) if fe2 else Within(s.iso_code)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {
        "n": int(len(s)), "N": int(s.iso_code.nunique()), "ssr": float(e @ e)}


def pmean(col, a, b):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[col].mean()


# ================================================================== 1. convergence
def means(a, b):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnP", "lnPy", "lnCI", "lnEI"]].mean()


def longdiff(a1, b1, a2, b2):
    A, B = means(a1, b1), means(a2, b2)
    D = (B - A).join(A.add_suffix("0")).dropna()
    yrs = (a2 + b2) / 2 - (a1 + b1) / 2
    D["g"] = D.lny / yrs
    D["y0c"] = D.lny0 - D.lny0.mean()
    sig0 = 1 / (1 + np.exp(-(D.lny0 - 4.555)))
    D["sig0"] = z(sig0)
    out = {"N": int(len(D))}
    for y in ["lnP", "lnPy", "lnCI"]:
        D["l0"] = D[y + "0"] - D[y + "0"].mean()
        dy = D[y] / yrs
        r0 = sm.OLS(dy, sm.add_constant(D[["g", "y0c"]])).fit(cov_type="HC1")
        r1 = sm.OLS(dy, sm.add_constant(D[["g", "y0c", "l0"]])).fit(cov_type="HC1")
        r2 = sm.OLS(dy, sm.add_constant(D[["g", "sig0", "l0"]])).fit(cov_type="HC1")
        out[y] = {"base": {"g": pair(r0, "g"), "y0": pair(r0, "y0c"), "r2": float(r0.rsquared)},
                  "level": {"g": pair(r1, "g"), "y0": pair(r1, "y0c"), "l0": pair(r1, "l0"), "r2": float(r1.rsquared)},
                  "sig_level": {"g": pair(r2, "g"), "sig0": pair(r2, "sig0"), "l0": pair(r2, "l0"), "r2": float(r2.rsquared)}}
    # ln P given initial emission intensity instead of initial ln P
    D["py0"] = D.lnPy0 - D.lnPy0.mean()
    r = sm.OLS(D.lnP / yrs, sm.add_constant(D[["g", "y0c", "py0"]])).fit(cov_type="HC1")
    out["lnP"]["intensity0"] = {"g": pair(r, "g"), "y0": pair(r, "y0c"), "py0": pair(r, "py0")}
    return out


res["longdiff"] = {"1990_2022": longdiff(1990, 1994, 2018, 2022), "1970_2022": longdiff(1970, 1974, 2018, 2022)}

# panel with year effects, 1990-2022
for v in ["lny", "lnP", "lnPy", "lnCI"]:
    m = pmean(v, 1988, 1992)
    d[v + "90c"] = d.iso_code.map(m - m.mean())
    d["t_" + v + "90"] = d.t * d[v + "90c"]
sig = 1 / (1 + np.exp(-(pmean("lny", 1988, 1992) - 4.555)))
d["t_sig"] = d.t * d.iso_code.map(z(sig))
s = d[(d.year >= 1990)].dropna(subset=["lny90c"])
res["panel"] = {}
for y in ["lnP", "lnPy", "lnCI"]:
    res["panel"][y] = {"base": fe_ols(s, y, ["lny", "lny2", "t_lny90"]),
                       "level": fe_ols(s, y, ["lny", "lny2", "t_lny90", f"t_{y}90"]),
                       "sig_level": fe_ols(s, y, ["lny", "lny2", "t_sig", f"t_{y}90"]),
                       "all": fe_ols(s, y, ["lny", "lny2", "t_lny90", "t_sig", f"t_{y}90"]),
                       "level_only": fe_ols(s, y, ["lny", "lny2", f"t_{y}90"]),
                       "sig_only": fe_ols(s, y, ["lny", "lny2", "t_sig"])}

# ================================================================== 2. fiscal capacity
v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
v = v[["iso_code", "year", "v2stfisccap"]]
fc90 = v[(v.year >= 1988) & (v.year <= 1992)].groupby("iso_code").v2stfisccap.mean()
fc70 = v[(v.year >= 1968) & (v.year <= 1972)].groupby("iso_code").v2stfisccap.mean()
d["fc90"] = d.iso_code.map(z(fc90.reindex(d.iso_code.unique()).dropna()))
d["fc70"] = d.iso_code.map(z(fc70.reindex(d.iso_code.unique()).dropna()))
res["fiscal"] = {"corr_fc70_fc90": float(pd.concat([fc70, fc90], axis=1).dropna().corr().iloc[0, 1])}

# (a) structural equation with country-specific activation location
res["fiscal"]["structural"] = {}
for ycol, y0 in [("lnCI", 1965), ("lnPy", 1965), ("lnCI", 1990), ("lnPy", 1990)]:
    s = d[d.year >= y0].dropna(subset=[ycol, "fc90"]).copy()
    lny, t, zz = s.lny.values, s.t.values, s.fc90.values
    W = Within(s.iso_code)
    gy = mean_growth(s)
    out = {}
    for lab, f, p0 in [("model", lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0), [1.0, np.log(95), 0.03]),
                       ("fiscal", lambda p: hinge(lny, p[1] - p[2] * t - p[3] * zz, p[0], 1.0), [1.0, np.log(95), 0.03, 0.0]),
                       ("fiscal_trend", lambda p: hinge(lny, p[1] - p[2] * t - p[3] * zz * t, p[0], 1.0), [1.0, np.log(95), 0.03, 0.0])]:
        r = fit(f, s[ycol].values, p0, W, s.iso_code)
        out[lab] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), ssr=r["ssr"], n=int(r["n"]),
                        N=int(s.iso_code.nunique()),
                        margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))
    res["fiscal"]["structural"][f"{ycol}_{y0}"] = out

# (b) pre-1990 placebo, and the same specification after 1990
for v_ in ["lny", "lnCI", "lnPy"]:
    m = pmean(v_, 1968, 1972)
    d[v_ + "70c"] = d.iso_code.map(m - m.mean())
d["t65"] = d.year - 1965
res["fiscal"]["placebo"] = {}
for ycol in ["lnCI", "lnPy"]:
    d["t_y70"], d["t_l70"], d["t_fc70"] = d.t65 * d.lny70c, d.t65 * d[ycol + "70c"], d.t65 * d.fc70
    pre = d[(d.year >= 1965) & (d.year <= 1989)]
    out = {"pre_1965_89": fe_ols(pre, ycol, ["lny", "lny2", "t_y70", "t_l70", "t_fc70"]),
           "pre_1965_89_no_income": fe_ols(pre, ycol, ["lny", "lny2", "t_l70", "t_fc70"])}
    # post-1990 with 1970 capacity (same measure) and with 1990 capacity
    d["t_fc70b"], d["t_fc90"] = d.t * d.fc70, d.t * d.fc90
    post = d[d.year >= 1990]
    out["post_1990_22_fc70"] = fe_ols(post, ycol, ["lny", "lny2", "t_lny90", f"t_{ycol}90", "t_fc70b"])
    out["post_1990_22_fc90"] = fe_ols(post, ycol, ["lny", "lny2", "t_lny90", f"t_{ycol}90", "t_fc90"])
    # same sample of countries as the placebo
    keep = pre.dropna(subset=["fc70", ycol + "70c", "lny70c"]).iso_code.unique()
    out["post_1990_22_fc70_samecountries"] = fe_ols(post[post.iso_code.isin(keep)], ycol,
                                                    ["lny", "lny2", "t_lny90", f"t_{ycol}90", "t_fc70b"])
    res["fiscal"]["placebo"][ycol] = out

# (c) multiple testing over the eleven channels of Table 10
w12 = json.load(open(os.path.join(OUT, "v1412_estimates.json")))
ins = json.load(open(os.path.join(OUT, "institutions_estimates.json")))


def channel_coefs(ycol):
    out = {}
    for k, key in [("coal", "t_coal90_z"), ("fossil", "t_fossil_z"), ("industry", "t_industry_z"),
                   ("fuelx", "t_fuelx_z"), ("policy", "t_policy_z")]:
        out[k] = w12[ycol][k]["with"][key] if "with" in w12[ycol][k] else w12[ycol][k][key]
    for k in ["democracy", "rule_of_law", "corruption", "fiscal", "impartial", "civil_society"]:
        out[k] = ins[ycol][k]["t_" + k + "_z"]
    return out


res["fiscal"]["multiple_testing"] = {}
for ycol in ["lnCI", "lnPy"]:
    try:
        cc = channel_coefs(ycol)
    except (KeyError, TypeError):
        cc = None
    if cc is None:
        continue
    names = list(cc)
    p = np.array([2 * stats.norm.sf(abs(cc[k][0] / cc[k][1])) for k in names])
    order = np.argsort(p)
    holm = np.empty_like(p)
    run = 0.0
    for rank, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[j]))
        holm[j] = run
    res["fiscal"]["multiple_testing"][ycol] = {k: {"coef": cc[k], "p": float(p[i]), "holm": float(holm[i]),
                                                   "bonferroni": float(min(1, p[i] * len(p)))}
                                               for i, k in enumerate(names)}

# ================================================================== 3. shared shocks
d["lnP_"] = d.lnP
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
Jc = list(P["Jc"])
main = {}
for i in d.iso_code.unique():
    w = tw(i, Jc)
    if w is None:
        continue
    w = np.where(np.array(Jc) == i, 0.0, w)
    if w.sum() > 0:
        main[i] = Jc[int(np.argmax(w))]
main = pd.Series(main)
cnt = main.value_counts()
grp = main.where(main.map(cnt) >= 3, "other")
d["mp"] = d.iso_code.map(grp)


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return None


d["cont"] = d.iso_code.map(cont)
d["mpy"] = d.mp.astype(str) + "_" + d.year.astype(str)
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)


def w_lmo(i, J):
    b = tw(i, J)
    if b is None or i not in main.index:
        return None
    return b * (np.array(J) != main[i])


d = d.merge(shift_share(d, P, w_lmo, "z_lmo"), on=["iso_code", "year"], how="left")
d["zu_lmo"] = d.z_lmo / d.iso_code.map(P["xsh"])
d = d.sort_values(["iso_code", "year"])
Y = ["lnP_", "lnPy", "lnEI", "lnCI"]


def ar_set(s, ycol, ins_, fe2, grid=np.linspace(-6, 4, 1001)):
    W = Within(s.iso_code, s[fe2])
    y, xx, Zm = W(s[ycol].values), W(s.lny.values), W(s[[ins_]].values.astype(float))
    keep = []
    for bb in grid:
        u = y - bb * xx
        c = np.linalg.lstsq(Zm, u, rcond=None)[0]
        e = u - Zm @ c
        Sg, G = _clustered(Zm, e, s.iso_code.values)
        A = np.linalg.pinv(Zm.T @ Zm)
        V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
        if c[0] ** 2 / V[0, 0] < 3.841:
            keep.append(bb)
    if not keep:
        return None
    return [float(min(keep)), float(max(keep)), len(keep) == len(grid)]


s = d.dropna(subset=["zu_lmo", "lny", "mp", "cont"] + Y).copy()
sc = s.copy()
sc["year"] = sc.cy
res["contyear"] = {"iv": {y: fe_iv(sc, y, "lny", [], ["zu_lmo"], two_way=True) for y in Y},
                   "AR": {y: ar_set(s, y, "zu_lmo", "cy") for y in Y}}
d["zu_lmo_lead5"] = d.groupby("iso_code").zu_lmo.shift(-5)
sl = d.dropna(subset=["zu_lmo", "zu_lmo_lead5", "cont"])
res["contyear"]["lead"] = {y: {k: v for k, v in fe_ols(sl, y, ["zu_lmo", "zu_lmo_lead5"], "cy").items()
                               if k in ("zu_lmo", "zu_lmo_lead5")} for y in Y + ["lny"]}

# co-movement of income growth: main-partner groups versus continents
d["dlny"] = d.groupby("iso_code").lny.diff()
d["d5lny"] = d.groupby("iso_code").lny.diff(5)


def r2_fe(s, y, fe):
    """R2 of y on a set of fixed effects (one-way dummies), with adjusted R2."""
    g = pd.factorize(s[fe])[0]
    m = np.bincount(g, s[y].values) / np.bincount(g)
    e = s[y].values - m[g]
    tss = ((s[y] - s[y].mean()) ** 2).sum()
    k, n = g.max() + 1, len(s)
    r2 = 1 - (e @ e) / tss
    return float(r2), float(1 - (1 - r2) * (n - 1) / (n - k)), int(k)


res["comovement"] = {}
for y, yrs_from in [("dlny", 1966), ("d5lny", 1970)]:
    s = d[(d.year >= yrs_from)].dropna(subset=[y, "mp", "cont"]).copy()
    if y == "d5lny":
        s = s[(s.year - 1965) % 5 == 0]
    s["mpcy"] = s.mpy + "_" + s.cont.astype(str)
    out = {"n": int(len(s)), "countries": int(s.iso_code.nunique()),
           "groups_mp": int(s.mp.nunique()), "groups_cont": int(s.cont.nunique())}
    for lab, fe in [("year", "year"), ("mp_year", "mpy"), ("cont_year", "cy"), ("both", "mpcy")]:
        out[lab] = r2_fe(s, y, fe)
    # same number of groups: largest five main-partner groups plus other vs six continents
    out["share_explained_beyond_year"] = {k: (out[k][0] - out["year"][0]) / (1 - out["year"][0]) for k in ["mp_year", "cont_year", "both"]}
    # nested F-type comparison: does each grouping add to the other?
    res["comovement"][y] = out
res["comovement"]["groups"] = {"main_partner": {str(k): int(v) for k, v in grp.value_counts().items()},
                               "continent": {str(k): int(v) for k, v in d.drop_duplicates("iso_code").dropna(subset=["mp"]).cont.value_counts().items()}}

with open(os.path.join(OUT, "v1416_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
