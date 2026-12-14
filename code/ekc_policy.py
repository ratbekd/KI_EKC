"""National energy and climate policies and the decline in carbon intensity (v14.9).

Policy data: IEA Policies and Measures database, full export (13,200 measures).
We keep national measures that are not merely announced and build, for each
country and year, the stock of measures in force: start year <= t and (no end year
or end year >= t). Measures are classified by keywords in title and description:
  RE      renewables (renewable, solar, wind, photovoltaic, feed-in, geothermal)
  CP      carbon pricing (carbon tax, emissions trading, cap-and-trade, carbon price)
  COAL    coal exit (coal within 40 characters of phase/exit/closure/retire/ban)
  AIR     air pollution (air quality, air pollution, sulphur/sulfur, SO2, NOx, particulate)
  ALL     all national measures
Policy intensity = ln(1 + stock). Carbon pricing and coal exit also as 0/1 indicators.

Specifications (country and year effects, ln y, (ln y)^2, clustered by country):
  1. outcomes on policy stocks, 1990-2022;
  2. the exposure design of Table 4 (fossil-electricity exposure x world deployment,
     with exposure trend) with and without policy stocks: does policy absorb it?
  3. structural emission-intensity equation (tau = 1, country effects, trend in the
     activation location), with ln(1+ALL) and ln(1+RE) shifting the location:
     does the rate of cost decline gamma shrink?
Caveat: the database is thin before 2000 and richer for IEA members, so the stocks
measure recorded policy activity, which rises with income and time.
"""
import sys, os, json, re
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge
from ekc_ivtools import _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
sh = ["coal_share_energy", "gas_share_energy", "nuclear_share_energy", "hydro_share_energy",
      "solar_share_energy", "wind_share_energy"]
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"), usecols=["iso_code", "year"] + sh)
d = d.merge(en, on=["iso_code", "year"], how="left")

# ------------------------------------------------------------------ policy stocks
p = pd.read_csv(os.path.join(DATA, "iea_pams_derived.csv.gz"))   # national, not announced; flags from ekc_pams_prep.py
CLS = {
    "RE": r"renewable|solar|wind|photovoltaic|feed-in|geothermal",
    "CP": r"carbon tax|emissions? trading|cap-and-trade|carbon pric|carbon levy",
    "COAL": r"coal.{0,40}(?:phase|exit|closure|retire|ban)|(?:phase|exit|closure|retire|ban).{0,40}coal",
    "AIR": r"air quality|air pollution|sulphur|sulfur|\bso2\b|\bnox\b|particulate",
}
for k in CLS:                                    # patterns applied in ekc_pams_prep.py
    p[k] = p[k].astype(bool)
p["ALL"] = True
p["iso"] = p.countries.map(lambda v: [c["iso3"] for c in json.loads(v)] if isinstance(v, str) else [])
p = p.explode("iso").dropna(subset=["iso"])
p["end"] = p.yearEnded.fillna(9999)
years = np.arange(1965, 2023)
rows = []
for iso, g in p.groupby("iso"):
    st, en_, M = g.year.values[:, None], g.end.values[:, None], g[list(CLS) + ["ALL"]].values
    act = (st <= years) & (en_ >= years)            # measures x years
    cnt = M.T.astype(int) @ act.astype(int)          # classes x years
    for j, yr in enumerate(years):
        rows.append([iso, yr] + cnt[:, j].tolist())
S = pd.DataFrame(rows, columns=["iso_code", "year"] + [f"n_{k}" for k in list(CLS) + ["ALL"]])
d = d.merge(S, on=["iso_code", "year"], how="left")
for k in list(CLS) + ["ALL"]:
    d[f"n_{k}"] = d[f"n_{k}"].fillna(0)
    d[f"pol_{k}"] = np.log1p(d[f"n_{k}"])
d["d_CP"], d["d_COAL"] = (d.n_CP > 0).astype(float), (d.n_COAL > 0).astype(float)
res = {"measures_national": int(len(p)), "countries_with_any": int(S[S.n_ALL > 0].iso_code.nunique()),
       "class_counts": {k: int(p.drop_duplicates("title_id")[k].sum()) for k in list(CLS) + ["ALL"]},
       "mean_stock_by_year": d[d.iso_code.isin(d.iso_code.unique())].groupby("year").n_ALL.mean().loc[[1990, 2000, 2010, 2022]].round(2).to_dict()}


def twfe(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    Sg, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique())}


OUTC = ["lnCI", "lnEI", "lnPy"] + sh
s90 = d[d.year >= 1990].copy()
POL = ["pol_RE", "pol_CP", "pol_COAL", "pol_AIR"]
res["policy_on_outcomes"] = {
    "all": {y: twfe(s90, y, ["pol_ALL", "lny", "lny2"]) for y in OUTC},
    "classes": {y: twfe(s90, y, POL + ["lny", "lny2"]) for y in OUTC},
    "indicators": {y: twfe(s90, y, ["d_CP", "d_COAL", "lny", "lny2"]) for y in OUTC},
}
# lead test: future policy stock (t+3) given current; reverse causality check
s90 = s90.sort_values(["iso_code", "year"])
s90["pol_ALL_lead3"] = s90.groupby("iso_code").pol_ALL.shift(-3)
res["policy_lead_test"] = {y: twfe(s90, y, ["pol_ALL", "pol_ALL_lead3", "lny", "lny2"]) for y in ["lnCI", "coal_share_energy"]}

# ------------------------------------------------------------------ exposure design with policy
lnK90 = np.log(d.loc[d.year == 1990, "Kws_world"].iloc[0])
d["dlnK"] = np.log(d.Kws_world.where(d.Kws_world > 0)) - lnK90
e = d[d.x_fe.notna()].copy()
e["xz"] = (e.x_fe - e.x_fe.mean()) / e.x_fe.std()
e["xK"] = np.where(e.year >= 1990, e.xz * e.dlnK, 0.0)
e["xt"] = e.xz * e.t
base = ["xK", "xt", "lny", "lny2"]
res["exposure_with_policy"] = {}
for y in ["lnCI", "lnEI", "coal_share_energy", "nuclear_share_energy", "hydro_share_energy"]:
    res["exposure_with_policy"][y] = {
        "base": twfe(e, y, base),
        "plus_all": twfe(e, y, base + ["pol_ALL"]),
        "plus_classes": twfe(e, y, base + POL),
    }
# does exposure predict policy adoption?
res["exposure_on_policy"] = {k: twfe(e, f"pol_{k}", base) for k in ["ALL", "RE", "CP", "COAL", "AIR"]}

# ------------------------------------------------------------------ structural equation with policy
s = d.dropna(subset=["lnPy"]).copy()
lny, t = s.lny.values, s.t.values
W = Within(s.iso_code)
gy = mean_growth(s)
res["structural"] = {}
for lab, cols in [("none", []), ("all", ["pol_ALL"]), ("re", ["pol_RE"]), ("classes", POL)]:
    Z = s[cols].values if cols else np.zeros((len(s), 0))
    k = Z.shape[1]
    f = lambda q, Z=Z, k=k: hinge(lny, q[1] - q[2] * t - (Z @ q[3:3 + k] if k else 0.0), q[0], 1.0)
    r = fit(f, s.lnPy.values, [1.7, np.log(95), 0.025] + [0.0] * k, W, s.iso_code)
    res["structural"][lab] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), n=int(r["n"]),
                                  ssr=r["ssr"], margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))

with open(os.path.join(OUT, "policy_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

# ------------------------------------------------------------------ separating policy from common time
# (a) policy demeaned by year: only cross-country differences in policy timing shift the
#     activation location, so gamma keeps the common decline.
s["pol_ALL_dm"] = s.pol_ALL - s.groupby("year").pol_ALL.transform("mean")
s["pol_RE_dm"] = s.pol_RE - s.groupby("year").pol_RE.transform("mean")
for lab, col in [("all_dm", "pol_ALL_dm"), ("re_dm", "pol_RE_dm")]:
    Z = s[col].values
    f = lambda q, Z=Z: hinge(lny, q[1] - q[2] * t - q[3] * Z, q[0], 1.0)
    r = fit(f, s.lnPy.values, [1.7, np.log(95), 0.025, 0.0], W, s.iso_code)
    res["structural"][lab] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), n=int(r["n"]),
                                  ssr=r["ssr"], margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))
# (b) correlation of the cross-country mean policy stock with the trend
res["corr_mean_pol_ALL_trend"] = float(np.corrcoef(d.groupby("year").pol_ALL.mean().loc[1965:2022].values,
                                                   np.arange(1965, 2023))[0, 1])
# (c) event study around the first coal-exit measure: coal share and ln CI, relative years -8..+8
d = d.sort_values(["iso_code", "year"])
first = d[d.n_COAL > 0].groupby("iso_code").year.min()
d["rel"] = d.year - d.iso_code.map(first)
ev = d[d.year >= 1990].copy()
bins = list(range(-8, 9, 2))
cols = []
for b in bins:
    if b == -2:
        continue                                     # omitted: two to one years before
    c = f"ev_{b}"
    ev[c] = ((ev.rel >= b) & (ev.rel < b + 2)).astype(float)
    cols.append(c)
ev["ev_pre"] = (ev.rel < -8).astype(float)
ev["ev_post"] = (ev.rel >= 10).astype(float)
res["coal_exit_event"] = {"countries": int(first.size),
                          **{y: twfe(ev, y, cols + ["ev_pre", "ev_post", "lny", "lny2"]) for y in ["coal_share_energy", "lnCI"]}}
with open(os.path.join(OUT, "policy_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
