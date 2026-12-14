"""v14.59 follow-up: does adoption itself follow an S in income and top out?

In the model the S governs how many activities are in use (the share in use), not the rate
of intensity decline. Observed counterparts, in levels, 1985-2022 (OWID energy data):
  lc     low-carbon share of electricity (%)
  coal   coal share of electricity (%), expected to fall and level off
  breadth number of low-carbon technologies each supplying at least 1% of electricity
          (nuclear, hydro, wind, solar, biofuel plus other renewables; 0-5)
For each outcome:
  (a) binned means by income band;
  (b) a four-parameter logistic in income, s = L + (U-L) Lambda((ln y - m)/tau), with a fixed
      threshold (m constant) and a moving threshold (m_t = mu - gamma t, t = year - 1990),
      by nonlinear least squares, compared with a linear fit in ln y (and t); 200-draw
      country-cluster bootstrap for U, the 2022 inflection income and gamma;
  (c) a piecewise-linear test: slope in ln y below and above the fitted inflection
      (moving threshold), with year effects, and with country and year effects; a ceiling
      means a flatter slope above (the concave part of the S). Clustered by country.
Writes output/v1459_adoption_levels.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
cols = ["low_carbon_share_elec", "coal_share_elec", "nuclear_share_elec", "hydro_share_elec", "wind_share_elec",
        "solar_share_elec", "biofuel_share_elec", "other_renewables_share_elec"]
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year"] + cols]
d = d.merge(e, on=["iso_code", "year"], how="left")
d = d[(d.year >= 1985) & d.low_carbon_share_elec.notna() & d.coal_share_elec.notna()].copy()
d["lc"] = d.low_carbon_share_elec
d["coal"] = d.coal_share_elec
d["bio_other"] = d.biofuel_share_elec.fillna(0) + d.other_renewables_share_elec.fillna(0)
techs = ["nuclear_share_elec", "hydro_share_elec", "wind_share_elec", "solar_share_elec", "bio_other"]
d["breadth"] = sum((d[c].fillna(0) >= 1).astype(int) for c in techs)
d["x"] = d.lny
res = {"n": int(len(d)), "N": int(d.iso_code.nunique()), "years": [int(d.year.min()), int(d.year.max())]}

bands = [0, 2, 5, 10, 20, 35, 50, 1e9]
blab = ["<2k", "2-5k", "5-10k", "10-20k", "20-35k", "35-50k", ">50k"]
d["band"] = pd.cut(d.y, bands, labels=blab)


def logistic_fit(s, yv, moving, p0=None):
    x, t, z = s.x.values, s.t.values, s[yv].values
    def f(p):
        L, U, m, lt = p[:4]
        g = p[4] if moving else 0.0
        return L + (U - L) / (1 + np.exp(-(x - m + g * t) / np.exp(lt)))
    if p0 is None:
        lo, hi = np.percentile(z, [5, 95])
        if yv == "coal":
            lo, hi = hi, lo
        p0 = [lo, hi, np.log(15), np.log(0.8)] + ([0.02] if moving else [])
    r = least_squares(lambda p: f(p) - z, p0, max_nfev=20000)
    return r.x, float((r.fun ** 2).sum())


res["outcomes"] = {}
rng = np.random.default_rng(20261211)
isos = d.iso_code.unique()
for yv in ["lc", "coal", "breadth"]:
    out = {"band_means": {k: float(v) for k, v in d.groupby("band", observed=False)[yv].mean().items()},
           "band_n": {k: int(v) for k, v in d.groupby("band", observed=False)[yv].size().items()}}
    lin = smf.ols(f"{yv} ~ x + t", d).fit()
    quad = smf.ols(f"{yv} ~ x + I(x**2) + t", d).fit()
    out["ssr_linear"] = float(lin.ssr)
    out["ssr_quadratic"] = float(quad.ssr)
    for moving in [False, True]:
        p, ssr = logistic_fit(d, yv, moving)
        key = "moving" if moving else "fixed"
        m22 = p[2] - (p[4] * 32 if moving else 0)
        u = (d.x - p[2] + (p[4] if moving else 0) * d.t) / np.exp(p[3])
        o = {"L": float(p[0]), "U": float(p[1]), "inflection_income_2022_k": float(np.exp(m22)),
             "tau": float(np.exp(p[3])), "gamma": float(p[4]) if moving else 0.0, "ssr": ssr,
             "share_obs_above_inflection": float((u > 0).mean()),
             "share_obs_u_above_2": float((u > 2).mean())}
        if moving:
            # bootstrap
            draws = []
            for b in range(B):
                pick = rng.choice(isos, len(isos), replace=True)
                sb = pd.concat([d[d.iso_code == i] for i in pick], ignore_index=True)
                try:
                    pb, _ = logistic_fit(sb, yv, True, p0=list(p))
                    draws.append([pb[1], np.exp(pb[2] - pb[4] * 32), pb[4], np.exp(pb[3])])
                except Exception:
                    pass
            D = np.array(draws)
            o["boot"] = {"n": len(D), "U_se": float(D[:, 0].std()), "U_p05_p95": [float(np.percentile(D[:, 0], 5)), float(np.percentile(D[:, 0], 95))],
                         "infl2022_p05_p95": [float(np.percentile(D[:, 1], 5)), float(np.percentile(D[:, 1], 95))],
                         "gamma_se": float(D[:, 2].std()), "tau_p05_p95": [float(np.percentile(D[:, 3], 5)), float(np.percentile(D[:, 3], 95))]}
            # piecewise slopes around the inflection
            q = d.copy()
            q["u"] = u.values
            q["x_below"] = np.minimum(q.u, 0) * np.exp(p[3])
            q["x_above"] = np.maximum(q.u, 0) * np.exp(p[3])
            for fe, form in [("year", f"{yv} ~ x_below + x_above + C(year)"),
                             ("country_year", f"{yv} ~ x_below + x_above + C(year) + C(iso_code)")]:
                r = smf.ols(form, q).fit(cov_type="cluster", cov_kwds={"groups": q.iso_code})
                V = r.cov_params().loc[["x_below", "x_above"], ["x_below", "x_above"]].values
                o["piecewise_" + fe] = {"below": (float(r.params.x_below), float(r.bse.x_below)),
                                        "above": (float(r.params.x_above), float(r.bse.x_above)),
                                        "diff": (float(r.params.x_above - r.params.x_below), float(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])))}
        out[key] = o
    res["outcomes"][yv] = out
    print(yv, json.dumps(out, indent=0)[:3000], flush=True)

json.dump(res, open(os.path.join(OUT, "v1459_adoption_levels.json"), "w"), indent=1)
