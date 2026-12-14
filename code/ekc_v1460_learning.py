"""v14.60 learning check (results only). Wright's law for world wind and solar costs:
ln cost_t = a - lambda * ln K_t (+ b t), K_t world cumulative generation (OWID energy data).
Also: the composite cost index on cumulative wind+solar generation; the implied threshold shift
per log unit of deployment, beta*lambda, against the direct estimate kappa (OA Table S6); and the
share of world cumulative wind+solar generation from countries above $15,000 income.
Writes output/v1460_learning.json."""
import sys, os, json
import numpy as np, pandas as pd, openpyxl
import statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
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
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))
w = e[e.country == "World"].set_index("year")[["wind_electricity", "solar_electricity"]].fillna(0)
w = w[w.index >= 1965]
K = w.cumsum()
K["ws"] = K.wind_electricity + K.solar_electricity
res = {}
def wright(y, k, years, trend=False):
    df = pd.DataFrame({"y": np.log(pd.Series(y)), "k": np.log(k)}).loc[years].dropna()
    X = sm.add_constant(np.column_stack([df.k] + ([df.index.values - 2000] if trend else [])))
    r = sm.OLS(df.y.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    lam = -r.params[1]
    return {"lambda": [float(lam), float(r.bse[1])], "learning_rate": float(1 - 2 ** (-lam)), "years": [int(df.index.min()), int(df.index.max())], "n": int(len(df)),
            **({"trend": [float(r.params[2]), float(r.bse[2])]} if trend else {})}
for nm, y, k, yrs in [("solar_module", mod.to_dict(), K.solar_electricity, range(1990, 2023)),
                      ("solar_lcoe_spliced", solar, K.solar_electricity, range(1990, 2023)),
                      ("wind_lcoe", wind, K.wind_electricity, range(1990, 2023))]:
    k = k[k > 0]
    res[nm] = wright(y, k, [x for x in yrs if x in k.index])
    res[nm + "_with_trend"] = wright(y, k, [x for x in yrs if x in k.index], trend=True)
lnC = {y: 0.5 * (np.log(wind[y]) + np.log(solar[y])) for y in set(wind) & set(solar)}
res["cost_index_on_K_ws"] = wright({y: np.exp(v) for y, v in lnC.items()}, K.ws[K.ws > 0], [y for y in range(1990, 2023) if y in lnC])
F = json.load(open(os.path.join(OUT, "v1460_fixes.json")))
beta = F["fix1"]["lnPy"]["C"]["beta"]
lam = res["cost_index_on_K_ws"]["lambda"]
res["implied_kappa_beta_times_lambda"] = [beta[0] * lam[0], float(np.sqrt((beta[1] * lam[0]) ** 2 + (beta[0] * lam[1]) ** 2))]
res["direct_kappa_tableS6_tau1"] = [0.039, 0.015]
gK = float(np.log(K.ws[2022] / K.ws[1990]) / 32)
res["world_K_growth_1990_2022"] = gK
res["implied_gamma"] = res["implied_kappa_beta_times_lambda"][0] * gK
# who deploys
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
n = e[e.iso_code.notna() & (e.iso_code.str.len() == 3)][["iso_code", "year", "wind_electricity", "solar_electricity"]].fillna(0)
n["ws"] = n.wind_electricity + n.solar_electricity
n = n.merge(d[["iso_code", "year", "y"]], on=["iso_code", "year"], how="left")
n["rich"] = n.y >= 15
out = {}
for a, b in [(1990, 2004), (2005, 2012), (2013, 2022), (1990, 2022)]:
    s = n[(n.year >= a) & (n.year <= b) & n.y.notna()]
    out[f"{a}-{b}"] = float(s[s.rich].ws.sum() / s.ws.sum())
res["share_ws_generation_from_countries_above_15k"] = out
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "v1460_learning.json"), "w"), indent=1)
