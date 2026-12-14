"""v14.59 follow-up: does the intensity decline flatten once most activities are in use?

Test 1 (distance to the moving threshold). The model says the decline in intensity at a
given income is Theta*gamma*Lambda(u/tau), with u_it = ln y_it - m_t and m_t = mu - gamma t.
Because m_t falls over time, many country-years pass the median threshold (u > 0) even
though few countries did in 1990. The S-shape implies that the decline steepens with u
below zero and flattens above it. Non-overlapping five-year changes 1965-2020: change in
ln(P/y) or ln CI (per year) on bins of u at the start of the period, income growth, the
starting level of the outcome and period effects; standard errors clustered by country.
Thresholds from Table 2: tau free (mu = ln 21.0, gamma = 0.027, tau = 0.48) and tau = 1
(mu = 4.555, gamma = 0.025). Also a piecewise-linear version with a kink at u = 0.

Test 2 (saturation in an observed share). Low-carbon share of primary energy (OWID energy
data) as an observed counterpart of the share in use. Five-year change in ln CI on bins of
the starting low-carbon share, with the same controls. Saturation implies the fastest
carbon-intensity declines at middle shares and slower declines at high shares. Plus the
paths of France, Sweden and Switzerland.
Writes output/v1459_saturation.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year", "low_carbon_share_energy", "low_carbon_share_elec"]]
d = d.merge(e, on=["iso_code", "year"], how="left")
res = {}

# five-year blocks: starts 1965, 1970, ..., 2015 (end = start + 5)
starts = list(range(1965, 2020, 5))
rows = []
for s0 in starts:
    a = d[d.year == s0].set_index("iso_code")
    b = d[d.year == s0 + 5].set_index("iso_code")
    j = a.join(b, lsuffix="0", rsuffix="1", how="inner")
    j["start"] = s0
    rows.append(j.reset_index())
P = pd.concat(rows, ignore_index=True)
for v in ["lnPy", "lnCI", "lnEI", "lny"]:
    P["d_" + v] = (P[v + "1"] - P[v + "0"]) / 5
P["t0"] = P.start - 1990
res["n_periods"] = int(len(P))


def fit(formula, data):
    r = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data["iso_code"]})
    return r


def coefs(r, keys):
    return {k: (float(r.params[k]), float(r.bse[k])) for k in keys if k in r.params}


specs = {"tau_free": (np.log(21.0), 0.027, 0.48), "tau_one": (4.555, 0.025, 1.0)}
res["test1"] = {}
for name, (mu, gam, tau) in specs.items():
    Q = P.copy()
    Q["u"] = (Q.lny0 - (mu - gam * Q.t0)) / tau          # standardised distance to median threshold
    Q["lam"] = 1 / (1 + np.exp(-Q.u))
    bins = [-np.inf, -2, -1, 0, 1, np.inf]
    labels = ["u<-2", "-2<u<-1", "-1<u<0", "0<u<1", "u>1"]
    Q["ubin"] = pd.cut(Q.u, bins=bins, labels=labels)
    Q["u_below"] = np.minimum(Q.u, 0)
    Q["u_above"] = np.maximum(Q.u, 0)
    out = {"share_obs_above_median": float((Q.u > 0).mean()),
           "counts": {k: int(v) for k, v in Q.ubin.value_counts().reindex(labels).items()},
           "countries_ever_above": int(Q[Q.u > 0].iso_code.nunique())}
    for y in ["lnPy", "lnCI"]:
        Q["lv0"] = Q[y + "0"]
        rb = fit(f"d_{y} ~ C(ubin, Treatment('u<-2')) + d_lny + lv0 + C(start)", Q.dropna(subset=[f"d_{y}", "ubin"]))
        rk = fit(f"d_{y} ~ u_below + u_above + d_lny + lv0 + C(start)", Q.dropna(subset=[f"d_{y}"]))
        rl = fit(f"d_{y} ~ lam + d_lny + lv0 + C(start)", Q.dropna(subset=[f"d_{y}"]))
        ru = fit(f"d_{y} ~ u + d_lny + lv0 + C(start)", Q.dropna(subset=[f"d_{y}"]))
        bk = {k: v for k, v in coefs(rb, rb.params.index).items() if k.startswith("C(ubin")}
        diff = rk.params["u_above"] - rk.params["u_below"]
        V = rk.cov_params().loc[["u_below", "u_above"], ["u_below", "u_above"]].values
        se = float(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
        out[y] = {"bins": {k.split("[T.")[1].rstrip("]"): v for k, v in bk.items()},
                  "slope_below": coefs(rk, ["u_below"])["u_below"], "slope_above": coefs(rk, ["u_above"])["u_above"],
                  "change_at_kink": (float(diff), se),
                  "logistic_share_ssr": float(rl.ssr), "linear_u_ssr": float(ru.ssr), "lam": coefs(rl, ["lam"])["lam"],
                  "n": int(rk.nobs)}
        # with country effects
        rkc = fit(f"d_{y} ~ u_below + u_above + d_lny + lv0 + C(start) + C(iso_code)", Q.dropna(subset=[f"d_{y}"]))
        out[y]["country_fe"] = {"slope_below": coefs(rkc, ["u_below"])["u_below"], "slope_above": coefs(rkc, ["u_above"])["u_above"]}
    res["test1"][name] = out

# ------------------------------------------------------------------ test 2
Q = P.dropna(subset=["low_carbon_share_energy0", "d_lnCI"]).copy()
Q["lc"] = Q.low_carbon_share_energy0
bins = [-0.01, 5, 15, 30, 50, 101]
labels = ["0-5", "5-15", "15-30", "30-50", "50+"]
Q["lcbin"] = pd.cut(Q.lc, bins=bins, labels=labels)
Q["lv0"] = Q.lnCI0
r = fit("d_lnCI ~ C(lcbin, Treatment('0-5')) + d_lny + lv0 + C(start)", Q)
res["test2"] = {"counts": {k: int(v) for k, v in Q.lcbin.value_counts().reindex(labels).items()},
                "bins": {k.split("[T.")[1].rstrip("]"): v for k, v in coefs(r, r.params.index).items() if k.startswith("C(lcbin")},
                "n": int(r.nobs), "N": int(Q.iso_code.nunique()),
                "mean_dlnCI_by_bin": {k: float(v) for k, v in Q.groupby("lcbin", observed=False).d_lnCI.mean().items()}}
# also: change in the low-carbon share itself by starting share (does adoption slow near saturation?)
Q["d_lc"] = (Q.low_carbon_share_energy1 - Q.low_carbon_share_energy0) / 5
r2 = fit("d_lc ~ C(lcbin, Treatment('0-5')) + d_lny + C(start)", Q.dropna(subset=["d_lc"]))
res["test2"]["d_share_bins"] = {k.split("[T.")[1].rstrip("]"): v for k, v in coefs(r2, r2.params.index).items() if k.startswith("C(lcbin")}
res["test2"]["mean_d_share_by_bin"] = {k: float(v) for k, v in Q.groupby("lcbin", observed=False).d_lc.mean().items()}

# early adopters
ea = {}
for iso in ["FRA", "SWE", "CHE"]:
    s = d[d.iso_code == iso].set_index("year")
    ea[iso] = {str(y): {"lc_energy": float(s.low_carbon_share_energy.get(y, np.nan)),
                        "lc_elec": float(s.low_carbon_share_elec.get(y, np.nan)),
                        "lnCI": float(s.lnCI.get(y, np.nan))} for y in [1965, 1975, 1985, 1990, 2000, 2010, 2022]}
    for a, b in [(1965, 1990), (1990, 2022)]:
        ea[iso][f"dlnCI_{a}_{b}_per_year"] = float((s.lnCI[b] - s.lnCI[a]) / (b - a))
res["early_adopters"] = ea
json.dump(res, open(os.path.join(OUT, "v1459_saturation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
