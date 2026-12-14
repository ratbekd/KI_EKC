"""v14.60: separating falling costs from policy (results only).
Policy data: IEA Policies and Measures database (national, not announced). Classes as ekc_policy.py:
RE (renewable support), CP (carbon pricing), COAL (coal phase-out); plus technology-specific wind and
solar measures (technology tags or text). Stocks = measures in force; lagged one year.
Test 1  Adoption hazard (first year at >= 1% of electricity, wind and solar, 1986-2022), linear
        probability model with country-by-year effects: within a country and year, does the technology
        whose world cost is lower get adopted first, controlling for the country's own technology-specific
        policy? Country-by-year effects absorb income, any policy weight and all non-technology-specific
        policy. Country-clustered SEs.
Test 2  Emission-intensity levels equation (tau free, country effects, 1990-2022) with the threshold
        location m_it = mu + eta*dlnC_t - gamma*t - psi'pol_it, pol = log(1+stock) of RE, CP, COAL.
Test 3  (a) adoption logit with year effects on country-years with no RE or CP measure in force;
        (b) the levels equation of Test 2 (cost only) on countries with no RE or CP measure before 2016,
        1990-2015.
Writes output/v1460_cost_policy.json.
"""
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
res = {"measures": int(len(p)), "tech_specific": {"wind": int(p.drop_duplicates("title_id").WIND.sum()), "solar": int(p.drop_duplicates("title_id").SOLAR.sum())}}

# ================= Test 1
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year", "wind_share_elec", "solar_share_elec"]]
long = []
for j in ["wind", "solar"]:
    x = e[["iso_code", "year", j + "_share_elec"]].rename(columns={j + "_share_elec": "share"}); x["tech"] = j; long.append(x)
q = d[["iso_code", "year", "lny", "n_WIND", "n_SOLAR", "n_RE", "n_CP"]].merge(pd.concat(long), on=["iso_code", "year"]).merge(cost, on=["year", "tech"])
q = q[(q.year >= 1986) & q.share.notna()].sort_values(["iso_code", "tech", "year"])
q["pol_tech"] = np.where(q.tech == "wind", np.log1p(q.n_WIND), np.log1p(q.n_SOLAR))
q["any_tech"] = (np.where(q.tech == "wind", q.n_WIND, q.n_SOLAR) > 0).astype(float)
q["solar"] = (q.tech == "solar").astype(float); q["t"] = q.year - 2005; q["solar_t"] = q.solar * q.t
q["hit"] = (q.share >= 1.0).astype(int); q["cum"] = q.groupby(["iso_code", "tech"]).hit.cumsum()
q = q[(q.cum == 0) | ((q.cum == 1) & (q.hit == 1))].copy()
fy = q.groupby(["iso_code", "tech"]).year.transform("min")
bad = q[(q.year == fy) & (q.hit == 1)][["iso_code", "tech"]].assign(bad=1)
q = q.merge(bad, on=["iso_code", "tech"], how="left"); q = q[q.bad.isna()].drop(columns="bad").reset_index(drop=True)
q["adopt"] = q.hit; q["cy"] = q.iso_code + "_" + q.year.astype(str)
def lpm(data, X, fe):
    y = data.adopt.values.astype(float); Z = data[X].values.astype(float)
    cols = [data[f].astype(str).values for f in fe]
    def dm(v):
        v = v.copy()
        for _ in range(500):
            old = v.copy()
            for c in cols:
                v = v - (pd.Series(v).groupby(c).transform("mean").values if v.ndim == 1 else pd.DataFrame(v).groupby(c).transform("mean").values)
            if np.max(np.abs(v - old)) < 1e-11: break
        return v
    yt, Zt = dm(y), dm(Z)
    b = np.linalg.lstsq(Zt, yt, rcond=None)[0]; u = yt - Zt @ b
    gi = pd.factorize(data.iso_code)[0]; G = gi.max() + 1
    Sg = np.column_stack([np.bincount(gi, Zt[:, j] * u, G) for j in range(Zt.shape[1])])
    A = np.linalg.pinv(Zt.T @ Zt); V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {n: [float(b[i]), float(np.sqrt(V[i, i]))] for i, n in enumerate(X)}
# keep country-years where both technologies are at risk (identifying sample) and all
both = q.groupby("cy").tech.transform("nunique") == 2
out = {"n": int(len(q)), "adoptions": int(q.adopt.sum()), "n_both_at_risk": int(both.sum()), "adoptions_both": int(q[both].adopt.sum()),
       "mean_adopt": float(q.adopt.mean())}
out["A_cy_fe"] = lpm(q, ["lncost", "solar"], ["cy"])
out["B_cy_fe_policy"] = lpm(q, ["lncost", "solar", "pol_tech"], ["cy"])
out["C_cy_fe_policy_soltrend"] = lpm(q, ["lncost", "solar", "solar_t", "pol_tech"], ["cy"])
out["D_cy_fe_anypolicy"] = lpm(q, ["lncost", "solar", "any_tech"], ["cy"])
out["E_country_year_fe_ref"] = lpm(q, ["lncost", "solar", "lny"], ["iso_code", "year"])
res["test1"] = out
print("test1", json.dumps(out), flush=True)

# ================= Test 2
def sp(z): return np.logaddexp(0, z)
def fit_levels(s, pols, with_cost=True, with_trend=True):
    g = pd.factorize(s.iso_code)[0]; cg = np.bincount(g)
    dm = lambda v: v - (np.bincount(g, v) / cg)[g]
    y = dm(s.lnPy.values); X = s[pols].values if pols else np.zeros((len(s), 0))
    def model(pp):
        th, mu, lt = pp[:3]; k = 3; m = np.full(len(s), mu)
        if with_cost: m = m + pp[k] * s.dlnC.values; k += 1
        if with_trend: m = m - pp[k] * s.t.values; k += 1
        if pols: m = m - X @ pp[k:k + len(pols)]
        tau = np.exp(lt); return -th * tau * sp((s.lny.values - m) / tau)
    rf = lambda pp: y - dm(model(pp))
    best = None
    for th0 in (0.5, 1.2):
        for mu0 in (np.log(10), np.log(30)):
            for lt0 in (np.log(0.5), 0.0):
                p0 = [th0, mu0, lt0] + ([0.1] if with_cost else []) + ([0.01] if with_trend else []) + [0.0] * len(pols)
                r = least_squares(rf, p0, x_scale="jac", max_nfev=6000)
                if best is None or r.cost < best.cost: best = r
    pp = best.x; ee = rf(pp)
    h = 1e-6 * np.maximum(1, np.abs(pp))
    J = np.column_stack([(rf(pp + h[j] * np.eye(len(pp))[j]) - rf(pp - h[j] * np.eye(len(pp))[j])) / (2 * h[j]) for j in range(len(pp))])
    Ai = np.linalg.pinv(J.T @ J); Sm = np.zeros((len(pp), len(pp)))
    for gi in np.unique(g):
        sg = J[g == gi].T @ ee[g == gi]; Sm += np.outer(sg, sg)
    G = len(cg); V = Ai @ Sm @ Ai * G / (G - 1); se = np.sqrt(np.diag(V))
    names = ["theta", "mu", "ltau"] + (["eta"] if with_cost else []) + (["gamma"] if with_trend else []) + ["psi_" + c for c in pols]
    o = {n: [float(pp[i]), float(se[i])] for i, n in enumerate(names)}; o["ssr"] = float(ee @ ee); o["n"] = int(len(s)); o["N"] = int(len(cg))
    if with_cost:
        o["cost_shift_1990_2022"] = float(pp[3] * -dlnC[2022])
    if pols:
        k0 = names.index("psi_" + pols[0])
        dpol = (s[s.year == 2022][pols].mean() - s[s.year == 1990][pols].mean()).values
        o["policy_shift_1990_2022"] = float(pp[k0:k0 + len(pols)] @ dpol)
    return o
s2 = d[(d.year >= 1990) & (d.year <= 2022)].copy(); s2["dlnC"] = s2.year.map(dlnC); s2 = s2.dropna(subset=["lnPy", "lny", "dlnC"]).reset_index(drop=True)
P3 = ["pol_RE", "pol_CP", "pol_COAL"]
out = {"cost_trend": fit_levels(s2, []), "cost_trend_policy": fit_levels(s2, P3), "cost_policy_notrend": fit_levels(s2, P3, with_trend=False),
       "policy_trend_nocost": fit_levels(s2, P3, with_cost=False)}
res["test2"] = out
for k, v in out.items(): print("test2", k, json.dumps(v), flush=True)

# ================= Test 3
nopol = (q.n_RE == 0) & (q.n_CP == 0)
qa = q[nopol].copy()
ev = qa.groupby("year").adopt.sum()
yd = pd.get_dummies(qa.year.where(qa.year.map(ev) > 0, 0), prefix="yr", drop_first=True).astype(float)
qa = pd.concat([qa.reset_index(drop=True), yd.reset_index(drop=True)], axis=1)
Xm = sm.add_constant(qa[["lny", "lncost", "solar"] + list(yd.columns)].astype(float), has_constant="add")
r = sm.Logit(qa.adopt, Xm).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(qa.iso_code)[0]}, maxiter=300)
qb = q.copy(); evb = qb.groupby("year").adopt.sum()
ydb = pd.get_dummies(qb.year.where(qb.year.map(evb) > 0, 0), prefix="yr", drop_first=True).astype(float)
qb = pd.concat([qb.reset_index(drop=True), ydb.reset_index(drop=True)], axis=1)
rb = sm.Logit(qb.adopt, sm.add_constant(qb[["lny", "lncost", "solar"] + list(ydb.columns)].astype(float), has_constant="add")).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(qb.iso_code)[0]}, maxiter=300)
out = {"adoption_no_policy": {"lncost": [float(r.params.lncost), float(r.bse.lncost)], "lny": [float(r.params.lny), float(r.bse.lny)], "n": int(r.nobs), "adoptions": int(qa.adopt.sum())},
       "adoption_all_same_spec": {"lncost": [float(rb.params.lncost), float(rb.bse.lncost)], "n": int(rb.nobs)}}
first = d[(d.n_RE > 0) | (d.n_CP > 0)].groupby("iso_code").year.min()
never = set(d.iso_code.unique()) - set(first[first <= 2015].index)
s3 = s2[s2.iso_code.isin(never) & (s2.year <= 2015)].reset_index(drop=True)
out["levels_no_policy_countries"] = fit_levels(s3, [], with_trend=False)
out["levels_no_policy_countries_trend"] = fit_levels(s3, [])
out["n_no_policy_countries"] = len(never & set(s3.iso_code))
res["test3"] = out
print("test3", json.dumps(out), flush=True)
json.dump(res, open(os.path.join(OUT, "v1460_cost_policy.json"), "w"), indent=1)
