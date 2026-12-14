"""Stress test of the adoption ratio (v14.60): is the large cost/income ratio a scale effect
of the adoption measure?

Adoption at 1 per cent of electricity needs capacity proportional to a country's electricity
use, which rises with income. In the model's terms the activity "supply 1% of electricity" then
costs (unit cost) x (electricity per person), so its cost scales with income at the income
elasticity of electricity use, e. With unit costs that do not scale, the predicted ratio is
1/(1-e). Two checks: (i) control for log electricity per person (model: its coefficient equals
the cost coefficient and the ratio returns to 1); (ii) define adoption by generation per person
(kWh), whose cost does not scale with electricity use (model: ratio 1).
Usage: python3 ekc_v1460_adoption_scale.py CODE_DIR DATA_DIR OUT_DIR
"""
import sys, os, json
import numpy as np, pandas as pd
CODE, DATA, OUT = sys.argv[1:4]
sys.path.insert(0, CODE)
import statsmodels.api as sm, statsmodels.formula.api as smf, openpyxl
from ekc_data import load_panel

d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[["iso_code", "year", "lny", "population"]].copy()
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [c for c in r if c is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float):
        wind[int(r[0])] = float(r[1])
rows = [[c for c in r if c is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
pv = [r for r in rows if r and r[0] == "Solar photovoltaic"][2][1:]
solar = {2010 + i: float(v) for i, v in enumerate(pv)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010):
    solar[yr] = solar[2010] * mod[yr] / mod[2010]
cost = pd.DataFrame([(y, "wind", wind[y]) for y in wind] + [(y, "solar", solar[y]) for y in solar], columns=["year", "tech", "cost"])
cost["lncost"] = np.log(cost.cost)

e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))
e = e[["iso_code", "year", "population", "electricity_generation", "wind_share_elec", "solar_share_elec", "wind_electricity", "solar_electricity"]].rename(columns={"population": "pop_e"})
long = []
for k in ["wind", "solar"]:
    x = e[["iso_code", "year", "pop_e", "electricity_generation", k + "_share_elec", k + "_electricity"]].rename(
        columns={k + "_share_elec": "share", k + "_electricity": "gen"})
    x["tech"] = k; long.append(x)
sh = pd.concat(long)
p = d.merge(sh, on=["iso_code", "year"]).merge(cost, on=["year", "tech"])
p = p[(p.year >= 1985) & p.share.notna() & (p.electricity_generation > 0)].sort_values(["iso_code", "tech", "year"])
p["lnelec"] = np.log(p.electricity_generation * 1e9 / p.population)       # kWh per person
p["kwh_pc"] = p.gen.fillna(0) * 1e9 / p.population
p["t"] = p.year - 2005
p["solar"] = (p.tech == "solar").astype(float)

def risk_set(p, var, cut):
    q = p.copy(); q["hit"] = (q[var] >= cut).astype(int)
    q["cum"] = q.groupby(["iso_code", "tech"]).hit.cumsum()
    q = q[(q.cum == 0) | ((q.cum == 1) & (q.hit == 1))].copy()
    first = q.groupby(["iso_code", "tech"]).year.transform("min")
    bad = q[(q.year == first) & (q.hit == 1)][["iso_code", "tech"]]
    q = q.merge(bad.assign(bad=1), on=["iso_code", "tech"], how="left")
    q = q[q.bad.isna()].drop(columns="bad"); q["adopt"] = q.hit
    ev = q.groupby("year").adopt.sum()
    yd = pd.get_dummies(q.year.where(q.year.map(ev) > 0, 0), prefix="yr", drop_first=True).astype(float)
    return pd.concat([q, yd], axis=1), list(yd.columns)

def fit(q, X):
    Xm = sm.add_constant(q[X].astype(float), has_constant="add")
    r = sm.Logit(q.adopt, Xm).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(q.iso_code)[0]}, maxiter=300)
    b, V = r.params, r.cov_params()
    by, bc = b["lny"], b["lncost"]; g = np.array([bc / by**2, -1 / by])
    out = {k: [round(float(b[k]), 3), round(float(r.bse[k]), 3)] for k in ["lny", "lncost"] + (["lnelec"] if "lnelec" in X else [])}
    out["ratio"] = [round(float(-bc / by), 2), round(float(np.sqrt(g @ V.loc[["lny", "lncost"], ["lny", "lncost"]].values @ g)), 2)]
    out["p_ratio_1"] = round(float(r.t_test("lny + lncost = 0").pvalue), 3)
    if "lnelec" in X:
        out["p_elec_eq_cost"] = round(float(r.t_test("lnelec - lncost = 0").pvalue), 3)
    out["n"], out["adoptions"] = int(r.nobs), int(q.adopt.sum())
    return out

res = {}
# income elasticity of electricity use, year effects
m = smf.ols("lnelec ~ lny + C(year)", p[p.tech == "wind"]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p[p.tech == "wind"].iso_code)[0]})
res["elasticity_elec_income"] = [round(m.params["lny"], 3), round(m.bse["lny"], 3)]
for lab, var, cut in [("share_1pct", "share", 1.0), ("kwh_10", "kwh_pc", 10), ("kwh_30", "kwh_pc", 30), ("kwh_100", "kwh_pc", 100)]:
    q, yrs = risk_set(p, var, cut)
    res[lab] = {"trend": fit(q, ["lny", "lncost", "solar", "t"]),
                "yearFE": fit(q, ["lny", "lncost", "solar"] + yrs),
                "trend_elec": fit(q, ["lny", "lncost", "lnelec", "solar", "t"]),
                "yearFE_elec": fit(q, ["lny", "lncost", "lnelec", "solar"] + yrs)}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "v1460_adoption_scale.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
