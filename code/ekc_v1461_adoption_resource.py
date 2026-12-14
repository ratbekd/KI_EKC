"""v14.61 referee round, technical point 6: resources and constructed costs in the within-country-year adoption test.
Uses the paired-difference form (solar minus wind adoption, one row per country-year with both at risk), whose
cost coefficient equals that of main Table 8, columns 3-5. Checks:
  (a) country fixed effects in the paired regression (= country-by-technology effects): fixed differences in a
      country's solar and wind resources cannot load on the cost gap;
  (b) the cost gap interacted with the country's standardised solar resource (Solargis practical PV potential,
      PVOUT level 1); a country with better sun should respond more to a falling solar-minus-wind gap;
  (c) 2010-22 only, where solar costs are IRENA levelised costs rather than scaled module prices.
Standard errors clustered by country and by year (two-way) and a wild bootstrap by year for the cost term.
Writes output/v1461_adoption_resource.json."""
import sys, os, json, warnings
import numpy as np, pandas as pd, openpyxl
import statsmodels.api as sm
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
# ---- costs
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
cost = pd.DataFrame([(y, "wind", np.log(v)) for y, v in wind.items()] + [(y, "solar", np.log(v)) for y, v in solar.items()], columns=["year", "tech", "lncost"])
yrs_c = sorted(set(wind) & set(solar))
lnC = pd.Series({y: 0.5 * (np.log(wind[y]) + np.log(solar[y])) for y in yrs_c}); dlnC = lnC - lnC[1990]
# ---- policy stocks
p = pd.read_csv(os.path.join(DATA, "iea_pams_derived.csv.gz"))   # national, not announced; flags from ekc_pams_prep.py
p["RE"] = p["RE"].astype(bool)
p["CP"] = p["CP"].astype(bool)
p["COAL"] = p["COAL"].astype(bool)
p["WIND"] = p["WIND"].astype(bool)
p["SOLAR"] = p["SOLAR"].astype(bool)
p["iso"] = p.countries.map(lambda v: [c["iso3"] for c in json.loads(v)] if isinstance(v, str) else [])
p = p.explode("iso").dropna(subset=["iso"]); p["end"] = p.yearEnded.fillna(9999)
years = np.arange(1965, 2023); K = ["RE", "CP", "COAL", "WIND", "SOLAR"]
rows = []
for iso, g in p.groupby("iso"):
    act = (g.year.values[:, None] <= years) & (g.end.values[:, None] >= years)
    cnt = g[K].values.T.astype(int) @ act.astype(int)
    for j, yr in enumerate(years):
        rows.append([iso, yr] + cnt[:, j].tolist())
S = pd.DataFrame(rows, columns=["iso_code", "year"] + [f"n_{k}" for k in K])
S["year"] = S.year + 1                       # lag one year
d = d.merge(S, on=["iso_code", "year"], how="left")
for k in K:
    d[f"n_{k}"] = d[f"n_{k}"].fillna(0); d[f"pol_{k}"] = np.log1p(d[f"n_{k}"])
res = {}
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year", "wind_share_elec", "solar_share_elec"]]
long = []
for j in ["wind", "solar"]:
    x = e[["iso_code", "year", j + "_share_elec"]].rename(columns={j + "_share_elec": "share"}); x["tech"] = j; long.append(x)
q = d[["iso_code", "year", "lny", "n_WIND", "n_SOLAR"]].merge(pd.concat(long), on=["iso_code", "year"]).merge(cost, on=["year", "tech"])
q = q[(q.year >= 1986) & q.share.notna()].sort_values(["iso_code", "tech", "year"])
q["pol_tech"] = np.where(q.tech == "wind", np.log1p(q.n_WIND), np.log1p(q.n_SOLAR))
q["solar"] = (q.tech == "solar").astype(float); q["t"] = q.year - 2005
q["hit"] = (q.share >= 1.0).astype(int); q["cum"] = q.groupby(["iso_code", "tech"]).hit.cumsum()
q = q[(q.cum == 0) | ((q.cum == 1) & (q.hit == 1))].copy()
fy = q.groupby(["iso_code", "tech"]).year.transform("min")
bad = q[(q.year == fy) & (q.hit == 1)][["iso_code", "tech"]].assign(bad=1)
q = q.merge(bad, on=["iso_code", "tech"], how="left"); q = q[q.bad.isna()].drop(columns="bad").reset_index(drop=True)
q["adopt"] = q.hit
# paired differences, solar minus wind, country-years with both at risk
w = q.pivot_table(index=["iso_code", "year"], columns="tech", values=["adopt", "lncost", "pol_tech"]).dropna()
P = pd.DataFrame({"dA": w[("adopt", "solar")] - w[("adopt", "wind")], "dC": w[("lncost", "solar")] - w[("lncost", "wind")],
                  "dPol": w[("pol_tech", "solar")] - w[("pol_tech", "wind")]}).reset_index()
P["t"] = P.year - 2005
res["sample"] = {"country_years_both": int(len(P)), "years": int(P.year.nunique()), "first_year": int(P.year.min()), "last_year": int(P.year.max()),
                 "countries": int(P.iso_code.nunique()), "adoptions_in_paired": int(w[("adopt", "solar")].sum() + w[("adopt", "wind")].sum()),
                 "distinct_cost_gaps": int(P.dC.round(10).nunique())}

from scipy import stats
sg = pd.read_csv(os.path.join(DATA, "solargis_pvpotential_countryranking_2020.csv"), header=1)
pv = pd.to_numeric(sg.iloc[:, 11], errors="coerce"); sgm = pd.Series(pv.values, index=sg.ISO_A3).dropna()
P["pv"] = P.iso_code.map(sgm); P["pvz"] = (P.pv - P.pv.mean()) / P.pv.std()


def demean_c(v, g):
    gi = pd.factorize(g)[0]; return v - (np.bincount(gi, v) / np.bincount(gi))[gi]


def est(Pp, cols, country_fe=False, wild=True):
    Pp = Pp.dropna(subset=cols + ["dA"]).reset_index(drop=True)
    y = Pp.dA.values.astype(float); Xc = np.column_stack([Pp[c].values.astype(float) for c in cols])
    if country_fe:
        y = demean_c(y, Pp.iso_code.values); Xc = np.column_stack([demean_c(Xc[:, j], Pp.iso_code.values) for j in range(Xc.shape[1])]); X = Xc
    else:
        X = np.column_stack([np.ones(len(Pp)), Xc])
    j0 = 0 if country_fe else 1
    n, k = X.shape; A = np.linalg.pinv(X.T @ X); b = A @ X.T @ y; u = y - X @ b
    def clus(g):
        gi = pd.factorize(g)[0]; G = gi.max() + 1
        S = np.column_stack([np.bincount(gi, X[:, j] * u, G) for j in range(k)])
        return A @ (S.T @ S) @ A * G / (G - 1), G
    Vc, Gc = clus(Pp.iso_code.values); Vy, Gy = clus(Pp.year.values); Vh, _ = clus(np.arange(n))
    V2 = Vc + Vy - Vh
    if np.any(np.diag(V2) < 0): V2 = Vc + Vy
    o = {"n": int(n), "countries": int(Pp.iso_code.nunique()), "years": int(Gy)}
    for i, c in enumerate(cols):
        o[c] = {"b": float(b[j0 + i]), "se_country": float(np.sqrt(Vc[j0 + i, j0 + i])), "se_twoway": float(np.sqrt(V2[j0 + i, j0 + i]))}
    if wild:
        rng = np.random.default_rng(14613); gi = pd.factorize(Pp.year.values)[0]; G = gi.max() + 1
        Xr = np.delete(X, j0, axis=1); br = np.linalg.lstsq(Xr, y, rcond=None)[0]; ur = y - Xr @ br; fr = Xr @ br
        def tstat(yy):
            bb = A @ X.T @ yy; uu = yy - X @ bb
            S = np.column_stack([np.bincount(gi, X[:, j] * uu, G) for j in range(k)]); V = A @ (S.T @ S) @ A * G / (G - 1)
            return bb[j0] / np.sqrt(V[j0, j0])
        t0 = tstat(y); tb = np.array([tstat(fr + ur * rng.choice([-1.0, 1.0], G)[gi]) for _ in range(1999)])
        o["wild_year_p_cost"] = float(np.mean(np.abs(tb) >= abs(t0)))
    return o


P["dC_pvz"] = P.dC * P.pvz
res["mean_dA"] = float(P.dA.mean())
res["base"] = est(P, ["dC"])
res["base_pv_sample"] = est(P[P.pv.notna()], ["dC"])
res["country_fe"] = est(P, ["dC"], country_fe=True)
res["country_fe_policy"] = est(P, ["dC", "dPol"], country_fe=True)
res["resource_interaction"] = est(P, ["dC", "dC_pvz", "pvz"])
res["resource_interaction_fe"] = est(P, ["dC", "dC_pvz"], country_fe=True)
res["from2010"] = est(P[P.year >= 2010], ["dC"])
res["from2010_policy"] = est(P[P.year >= 2010], ["dC", "dPol"])
for k, v in res.items():
    print(k, json.dumps(v), flush=True)
json.dump(res, open(os.path.join(OUT, "v1461_adoption_resource.json"), "w"), indent=1)
