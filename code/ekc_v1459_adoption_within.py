"""v14.59 follow-up, within-country version of the adoption S-curve test.

Cross-country levels of low-carbon and coal shares are dominated by geography (hydro,
coal endowments), so this version uses country effects. For each outcome s_it:
  s_it = a_i + A * Lambda((ln y_it - mu + gamma t)/tau) + e_it,   t = year - 1990,
with the country effects concentrated out (for given mu, gamma, tau the model is linear in
a_i and A). A ceiling shows up as a finite inflection inside the data with many
country-years above it, and a flatter within-country slope above the inflection than below.
Outcomes (1985-2022): low-carbon share of electricity, the same without hydro (nuclear,
wind, solar, biofuel and other renewables), coal share of electricity, and breadth without
hydro (number of those four technologies supplying at least 1% of electricity).
Country-cluster bootstrap (100 draws) for the inflection income in 2022 and tau.
Writes output/v1459_adoption_within.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 100
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
cols = ["low_carbon_share_elec", "coal_share_elec", "nuclear_share_elec", "hydro_share_elec", "wind_share_elec",
        "solar_share_elec", "biofuel_share_elec", "other_renewables_share_elec"]
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year"] + cols]
d = d.merge(e, on=["iso_code", "year"], how="left")
d = d[(d.year >= 1985) & d.low_carbon_share_elec.notna() & d.coal_share_elec.notna()].copy()
d["bio_other"] = d.biofuel_share_elec.fillna(0) + d.other_renewables_share_elec.fillna(0)
d["lc"] = d.low_carbon_share_elec
d["lc_nohydro"] = d.nuclear_share_elec.fillna(0) + d.wind_share_elec.fillna(0) + d.solar_share_elec.fillna(0) + d.bio_other
d["coal"] = d.coal_share_elec
d["breadth4"] = sum((d[c].fillna(0) >= 1).astype(int) for c in ["nuclear_share_elec", "wind_share_elec", "solar_share_elec", "bio_other"])
d = d.reset_index(drop=True)
res = {"n": int(len(d)), "N": int(d.iso_code.nunique())}


def demean(v, g):
    return v - pd.Series(v).groupby(g).transform("mean").values


def ssr_of(p, s, yv):
    mu, gam, lt = p
    lam = 1 / (1 + np.exp(-(s.lny.values - mu + gam * s.t.values) / np.exp(lt)))
    g = s.iso_code.values
    yy, ll = demean(s[yv].values, g), demean(lam, g)
    A = (ll @ yy) / (ll @ ll) if ll @ ll > 0 else 0.0
    r = yy - A * ll
    return float(r @ r), A, lam


def fit(s, yv, starts):
    best = None
    for p0 in starts:
        r = minimize(lambda p: ssr_of(p, s, yv)[0], p0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


starts = [[np.log(m), g, np.log(t)] for m in (5, 20, 60) for g in (0.0, 0.03, 0.08) for t in (0.3, 1.0)]
rng = np.random.default_rng(20261211)
isos = d.iso_code.unique()
res["outcomes"] = {}
for yv in ["lc", "lc_nohydro", "coal", "breadth4"]:
    p, ssr = fit(d, yv, starts)
    _, A, lam = ssr_of(p, d, yv)
    u = (d.lny - p[0] + p[1] * d.t) / np.exp(p[2])
    lin = smf.ols(f"{yv} ~ lny + t + C(iso_code)", d).fit()
    o = {"A": float(A), "inflection_2022_k": float(np.exp(p[0] - 32 * p[1])), "inflection_1990_k": float(np.exp(p[0])),
         "gamma": float(p[1]), "tau": float(np.exp(p[2])), "ssr": ssr, "ssr_linear_fe": float(lin.ssr),
         "share_above_inflection": float((u > 0).mean()), "share_above_u1": float((u > 1).mean()),
         "mean_lambda": float(lam.mean())}
    q = d.copy()
    q["xb"] = np.minimum(u, 0) * np.exp(p[2])
    q["xa"] = np.maximum(u, 0) * np.exp(p[2])
    for fe, form in [("country", f"{yv} ~ xb + xa + t + C(iso_code)"), ("country_year", f"{yv} ~ xb + xa + C(year) + C(iso_code)")]:
        r = smf.ols(form, q).fit(cov_type="cluster", cov_kwds={"groups": q.iso_code})
        V = r.cov_params().loc[["xb", "xa"], ["xb", "xa"]].values
        o["piecewise_" + fe] = {"below": (float(r.params.xb), float(r.bse.xb)), "above": (float(r.params.xa), float(r.bse.xa)),
                                "diff": (float(r.params.xa - r.params.xb), float(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])))}
    draws = []
    for b in range(B):
        pick = rng.choice(isos, len(isos), replace=True)
        parts = []
        for k, i in enumerate(pick):
            s_ = d[d.iso_code == i].copy(); s_["iso_code"] = f"{i}_{k}"; parts.append(s_)
        sb = pd.concat(parts, ignore_index=True)
        pb, _ = fit(sb, yv, [list(p)])
        draws.append([np.exp(pb[0] - 32 * pb[1]), np.exp(pb[2]), pb[1]])
    D = np.array(draws)
    o["boot"] = {"infl2022_p05_p50_p95": [float(x) for x in np.percentile(D[:, 0], [5, 50, 95])],
                 "tau_p05_p50_p95": [float(x) for x in np.percentile(D[:, 1], [5, 50, 95])],
                 "gamma_p05_p50_p95": [float(x) for x in np.percentile(D[:, 2], [5, 50, 95])]}
    res["outcomes"][yv] = o
    print(yv, json.dumps(o), flush=True)
json.dump(res, open(os.path.join(OUT, "v1459_adoption_within.json"), "w"), indent=1)
