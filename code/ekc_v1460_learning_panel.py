"""v14.60: separating learning from a time trend (results only).
Part 1. Technology panel of learning curves: ln cost_jt = a_j [+ d_t] - lambda ln K_jt, with K_jt world
cumulative generation of technology j (OWID energy data). With year effects, lambda is identified only
from differences in the timing of deployment across technologies.
  (a) five technologies, 2010-2019: solar PV, onshore wind, hydropower, bioenergy, geothermal
      (IRENA global weighted-average LCOE via OWID); K from 1965 (hydro), 1985 (wind, solar), 2000 (bio,
      geothermal; earlier missing), cumulated from the first available year.
  (b) wind and solar, 1984-2022 (IRENA onshore wind LCOE; solar LCOE spliced on module prices).
Part 2. Spillover in the adoption hazard (as ekc_v1445_adoption.py, 1% cutoff): replace own world cost
with cumulative generation of the same technology in countries that were rich in 1990 (income above
$15,000), lagged one year; poorer countries only (1990 income below $15,000), with year effects.
Writes output/v1460_learning_panel.json.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, openpyxl
import statsmodels.api as sm
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))
W = e[e.country == "World"].set_index("year")
gen = {"solar": "solar_electricity", "wind": "wind_electricity", "hydro": "hydro_electricity",
       "bio": "biofuel_electricity", "geo": "other_renewable_exc_biofuel_electricity"}
K = {}
for j, c in gen.items():
    s = W[c].dropna(); s = s[s.index >= 1965]
    K[j] = s.cumsum()
res = {}
# ---- Part 1a
c = pd.read_csv(os.path.join(DATA, "owid_irena_renewable_costs_2020.csv"))
c = c[c.Entity == "World"].set_index("Year")
cc = {"solar": "Solar LCOE (2019 USD/kWh)", "wind": "Onshore wind LCOE (2019 USD/kWh)", "hydro": "Hydro LCOE (219 USD/kWh)",
      "bio": "Bioenergy LCOE (2019 USD/kWh)", "geo": "Geothermal LCOE (219 USD/kWh)"}
rows = []
for j, col in cc.items():
    for y, v in c[col].dropna().items():
        if 2010 <= y <= 2019 and y in K[j].index:
            rows.append(dict(tech=j, year=int(y), lnc=np.log(v), lnK=np.log(K[j][y])))
P = pd.DataFrame(rows)
def ols(form, data):
    return smf.ols(form, data).fit(cov_type="HC1")
out = {"n": int(len(P)), "techs": P.groupby("tech").size().to_dict()}
for lab, form, data in [("tech_FE", "lnc ~ lnK + C(tech)", P), ("tech_year_FE", "lnc ~ lnK + C(tech) + C(year)", P),
                        ("tech_year_FE_no_solar", "lnc ~ lnK + C(tech) + C(year)", P[P.tech != "solar"]),
                        ("tech_year_FE_no_hydro", "lnc ~ lnK + C(tech) + C(year)", P[P.tech != "hydro"])]:
    r = ols(form, data)
    out[lab] = {"lambda": [float(-r.params["lnK"]), float(r.bse["lnK"])], "learning_rate": float(1 - 2 ** r.params["lnK"]), "n": int(r.nobs)}
out["growth_lnK_2010_2019"] = {j: float(np.log(K[j][2019] / K[j][2010]) / 9) for j in cc}
res["panel_5tech_2010_2019"] = out
print("1a", json.dumps(out), flush=True)
# ---- Part 1b
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [x for x in r if x is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float):
        wind[int(r[0])] = float(r[1])
rr = [[x for x in r if x is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
pv = [r for r in rr if r and r[0] == "Solar photovoltaic"][2][1:]
solar = {2010 + i: float(v) for i, v in enumerate(pv)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010):
    solar[yr] = solar[2010] * mod[yr] / mod[2010]
rows = []
for j, cs in [("wind", wind), ("solar", solar)]:
    for y, v in cs.items():
        if 1985 <= y <= 2022 and y in K[j].index and K[j][y] > 0:
            rows.append(dict(tech=j, year=y, lnc=np.log(v), lnK=np.log(K[j][y]), t=y - 2005))
Q = pd.DataFrame(rows)
Q["solar_t"] = (Q.tech == "solar") * Q.t
out = {"n": int(len(Q)), "years": [int(Q.year.min()), int(Q.year.max())]}
for lab, form in [("tech_FE", "lnc ~ lnK + C(tech)"), ("tech_FE_trend", "lnc ~ lnK + C(tech) + t"),
                  ("tech_year_FE", "lnc ~ lnK + C(tech) + C(year)"), ("tech_year_FE_techtrend", "lnc ~ lnK + C(tech) + C(year) + solar_t")]:
    r = smf.ols(form, Q).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    out[lab] = {"lambda": [float(-r.params["lnK"]), float(r.bse["lnK"])], "learning_rate": float(1 - 2 ** r.params["lnK"])}
res["panel_wind_solar_1985_2022"] = out
print("1b", json.dumps(out), flush=True)
# ---- Part 2: spillover in the adoption hazard
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
y90 = d[d.year == 1990].set_index("iso_code").y
first = d.sort_values("year").groupby("iso_code").first().y
inc0 = y90.reindex(first.index).fillna(first)
rich = set(inc0[inc0 >= 15].index)
n = e[e.iso_code.notna() & (e.iso_code.str.len() == 3)][["iso_code", "year", "wind_electricity", "solar_electricity", "wind_share_elec", "solar_share_elec"]]
Kr = {}
for j in ["wind", "solar"]:
    s = n[n.iso_code.isin(rich)].groupby("year")[j + "_electricity"].sum().sort_index().cumsum()
    Kr[j] = s
long = []
for j in ["wind", "solar"]:
    x = n[["iso_code", "year", j + "_share_elec"]].rename(columns={j + "_share_elec": "share"}); x["tech"] = j
    long.append(x)
sh = pd.concat(long)
p = d[["iso_code", "year", "lny", "population"]].merge(sh, on=["iso_code", "year"], how="inner")
p = p[(p.year >= 1986) & p.share.notna()].sort_values(["iso_code", "tech", "year"])
p["lnKrich"] = [np.log(max(Kr[j].get(y - 1, np.nan), 1e-3)) for j, y in zip(p.tech, p.year)]
p["lnKworld"] = [np.log(max(K[j].get(y - 1, np.nan), 1e-3)) for j, y in zip(p.tech, p.year)]
p["solar"] = (p.tech == "solar").astype(float)
p["t"] = p.year - 2005
p["solar_t"] = p.solar * p.t
p["poor"] = (~p.iso_code.isin(rich)).astype(float)
p = p.dropna(subset=["lnKrich", "lny"])
q = p.copy()
q["hit"] = (q.share >= 1.0).astype(int)
q["cum"] = q.groupby(["iso_code", "tech"]).hit.cumsum()
q = q[(q.cum == 0) | ((q.cum == 1) & (q.hit == 1))].copy()
fy = q.groupby(["iso_code", "tech"]).year.transform("min")
bad = q[(q.year == fy) & (q.hit == 1)][["iso_code", "tech"]].assign(bad=1)
q = q.merge(bad, on=["iso_code", "tech"], how="left"); q = q[q.bad.isna()].drop(columns="bad")
q["adopt"] = q.hit
q["lnKrich_poor"] = q.lnKrich * q.poor
ev = q.groupby("year").adopt.sum()
yd = pd.get_dummies(q.year.where(q.year.map(ev) > 0, 0), prefix="yr", drop_first=True).astype(float)
q = pd.concat([q.reset_index(drop=True), yd.reset_index(drop=True)], axis=1)
yrs = list(yd.columns)
def logit(data, X):
    Xm = sm.add_constant(data[X].astype(float), has_constant="add")
    return sm.Logit(data.adopt, Xm).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(data.iso_code)[0]}, maxiter=300)
out = {"n": int(len(q)), "adoptions": int(q.adopt.sum()), "adoptions_poor": int(q[q.poor == 1].adopt.sum()),
       "rich_1990_countries": len(rich)}
qp = q[q.poor == 1]
for lab, data, X in [("poor_trend", qp, ["lny", "lnKrich", "solar", "t"]),
                     ("poor_yearFE", qp, ["lny", "lnKrich", "solar"] + yrs),
                     ("poor_yearFE_techtrend", qp, ["lny", "lnKrich", "solar", "solar_t"] + yrs),
                     ("all_yearFE_interaction", q, ["lny", "lnKrich", "lnKrich_poor", "poor", "solar"] + yrs),
                     ("poor_yearFE_worldK", qp, ["lny", "lnKworld", "solar"] + yrs)]:
    try:
        r = logit(data, X)
        keys = [k for k in ["lny", "lnKrich", "lnKrich_poor", "lnKworld"] if k in X]
        out[lab] = {k: [float(r.params[k]), float(r.bse[k])] for k in keys}
        out[lab]["n"] = int(r.nobs)
    except Exception as ex:
        out[lab] = {"error": str(ex)}
    print("2", lab, out[lab], flush=True)
res["spillover_hazard"] = out
json.dump(res, open(os.path.join(OUT, "v1460_learning_panel.json"), "w"), indent=1)
