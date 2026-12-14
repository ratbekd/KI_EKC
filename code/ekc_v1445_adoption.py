"""v14.45 check: when do countries first adopt wind and solar power?

The model says an abatement activity starts once income passes a threshold that is
proportional to its cost.  So, country by country, the hazard of first adopting a
technology should rise with income and with falls in that technology's world cost,
and the two effects should be of similar size (threshold proportional to cost:
beta_cost = -beta_income).

Adoption: first year the technology's share of electricity reaches 1% (OWID energy
data; 0.5% and 3% as checks).
World costs (IRENA 2023 workbook, 2023 USD/kWh):
  onshore wind LCOE, global weighted average, 1984-2023 (Fig 2.11);
  solar PV LCOE, global weighted average, 2010-2023 (Fig 1.5), spliced before 2010
  with the world PV module price (OWID/Lafond et al.), 1976-2019.
Sample: countries in the main panel, 1985-2022, at risk until first adoption.
"""
import sys, os, json
import numpy as np
import pandas as pd
import warnings
import openpyxl
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

warnings.filterwarnings("ignore", category=UserWarning)
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[["iso_code", "country", "year", "lny", "population"]].copy()

# ---- world cost series ----------------------------------------------------
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [c for c in r if c is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float):
        wind[int(r[0])] = float(r[1])
rows = [[c for c in r if c is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
# Fig 1.5 has three blocks (installed cost, capacity factor, LCOE; the block labels in
# the sheet are shifted by one). The LCOE block is the third: 0.46 USD/kWh in 2010.
pvrows = [r for r in rows if r and r[0] == "Solar photovoltaic"]
pv_lcoe = pvrows[2][1:]
assert 0.4 < pv_lcoe[0] < 0.5 and pv_lcoe[-1] < 0.06
solar = {2010 + i: float(v) for i, v in enumerate(pv_lcoe)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010):                       # splice on module-price growth
    solar[yr] = solar[2010] * mod[yr] / mod[2010]
cost = pd.DataFrame([(y, "wind", wind[y]) for y in wind] + [(y, "solar", solar[y]) for y in solar],
                    columns=["year", "tech", "cost"])
cost["lncost"] = np.log(cost.cost)

# ---- adoption ---------------------------------------------------------------
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))
e = e[["iso_code", "year", "wind_share_elec", "solar_share_elec"]]
long = []
for k in ["wind", "solar"]:
    x = e[["iso_code", "year", k + "_share_elec"]].rename(columns={k + "_share_elec": "share"})
    x["tech"] = k
    long.append(x)
sh = pd.concat(long)
p = d.merge(sh, on=["iso_code", "year"], how="inner").merge(cost, on=["year", "tech"], how="inner")
p = p[(p.year >= 1985) & p.share.notna()].sort_values(["iso_code", "tech", "year"])
p["lnpop"] = np.log(p.population)
p["t"] = p.year - 2005
p["solar"] = (p.tech == "solar").astype(float)


def risk_set(p, cut):
    """Country-technology years at risk: up to and including the first year share >= cut."""
    q = p.copy()
    q["hit"] = (q.share >= cut).astype(int)
    q["cum"] = q.groupby(["iso_code", "tech"]).hit.cumsum()
    q = q[(q.cum == 0) | ((q.cum == 1) & (q.hit == 1))].copy()
    first = q.groupby(["iso_code", "tech"]).year.transform("min")
    # drop spells already adopted in their first observed year (left-censored)
    bad = q[(q.year == first) & (q.hit == 1)][["iso_code", "tech"]]
    q = q.merge(bad.assign(bad=1), on=["iso_code", "tech"], how="left")
    q = q[q.bad.isna()].drop(columns="bad")
    q["adopt"] = q.hit
    return q


def cl(res, names):
    return {n: [float(res.params[n]), float(res.bse[n])] for n in names}


def ratio(res):
    """-beta_cost / beta_income with a delta-method s.e. (model: 1)."""
    b, V = res.params, res.cov_params()
    by, bc = b["lny"], b["lncost"]
    r = -bc / by
    g = np.array([bc / by ** 2, -1 / by])
    Vs = V.loc[["lny", "lncost"], ["lny", "lncost"]].values
    return [float(r), float(np.sqrt(g @ Vs @ g))]


def logit(q, X, link=None):
    Xm = sm.add_constant(q[X].astype(float), has_constant="add")
    grp = pd.factorize(q.iso_code)[0]
    if link == "cloglog":
        m = sm.GLM(q.adopt, Xm, family=sm.families.Binomial(sm.families.links.CLogLog()))
        return m.fit(cov_type="cluster", cov_kwds={"groups": grp})
    return sm.Logit(q.adopt, Xm).fit(disp=0, cov_type="cluster", cov_kwds={"groups": grp}, maxiter=200)


def lpm_fe(q, X, fe):
    """Linear probability model with absorbed fixed effects, country-clustered s.e."""
    y = q.adopt.values.astype(float)
    Z = q[X].values.astype(float)
    D = pd.get_dummies(q[fe].astype(str), drop_first=False).values.astype(float)
    # iterative demeaning (alternating projections)
    cols = [q[f].astype(str).values for f in fe]
    def dm(v):
        v = v.copy()
        for _ in range(200):
            old = v.copy()
            for c in cols:
                v = v - pd.Series(v).groupby(c).transform("mean").values if v.ndim == 1 else \
                    v - pd.DataFrame(v).groupby(c).transform("mean").values
            if np.max(np.abs(v - old)) < 1e-10:
                break
        return v
    yt, Zt = dm(y), dm(Z)
    b = np.linalg.lstsq(Zt, yt, rcond=None)[0]
    u = yt - Zt @ b
    gi = pd.factorize(q.iso_code)[0]
    G = gi.max() + 1
    S = np.column_stack([np.bincount(gi, Zt[:, j] * u, G) for j in range(Zt.shape[1])])
    A = np.linalg.pinv(Zt.T @ Zt)
    Vb = A @ (S.T @ S) @ A * G / (G - 1)
    se = np.sqrt(np.diag(Vb))
    return {n: [float(b[i]), float(se[i])] for i, n in enumerate(X)}, b, Vb


res = {"cost_series": {"wind_1990": wind[1990], "wind_2010": wind[2010], "wind_2022": wind[2022],
                       "solar_1990": solar[1990], "solar_2010": solar[2010], "solar_2022": solar[2022]}}

for cut in [1.0, 0.5, 3.0]:
    q = risk_set(p, cut)
    # year dummies only for years with at least one adoption: in years with none the
    # dummy is perfectly predicted and adds nothing to the other coefficients
    ev = q.groupby("year").adopt.sum()
    q["yrc"] = np.where(q.year.map(ev) > 0, q.year, 0)
    q = q[q.yrc > 0].copy() if False else q
    yd = pd.get_dummies(q.year.where(q.year.map(ev) > 0, 0), prefix="yr", drop_first=True).astype(float)
    q = pd.concat([q, yd], axis=1)
    yrs = list(yd.columns)
    q["solar_t"] = q.solar * q.t
    out = {"n": int(len(q)), "adoptions": int(q.adopt.sum()),
           "adopt_by_tech": q.groupby("tech").adopt.sum().astype(int).to_dict(),
           "countries": int(q.iso_code.nunique())}
    specs = {
        "A_basic": ["lny", "lncost", "solar"],
        "B_trend": ["lny", "lncost", "solar", "t"],
        "C_yearFE": ["lny", "lncost", "solar"] + yrs,
        "D_trend_pop": ["lny", "lncost", "solar", "t", "lnpop"],
        "G_yearFE_techtrend": ["lny", "lncost", "solar", "solar_t"] + yrs,
    }
    for lab, X in specs.items():
        try:
            r = logit(q, X)
            out[lab] = dict(coef=cl(r, ["lny", "lncost"]), ratio=ratio(r), ll=float(r.llf),
                            p_equal=float(r.t_test("lny + lncost = 0").pvalue))
        except Exception as ex:
            out[lab] = {"error": str(ex)}
    r = logit(q, ["lny", "lncost", "solar", "t"], link="cloglog")
    out["E_cloglog_trend"] = dict(coef=cl(r, ["lny", "lncost"]), ratio=ratio(r),
                                  p_equal=float(r.t_test("lny + lncost = 0").pvalue))
    # LPM with country and year FE: cost identified from within-country gap between
    # solar and wind adoption vs the relative cost path
    c, b, Vb = lpm_fe(q, ["lny", "lncost", "solar"], ["iso_code", "year"])
    out["F_lpm_country_year_FE"] = c
    res[f"cut_{cut}"] = out

# ---- income at adoption vs cost at adoption (adopters only; censoring caveat) ---
q = risk_set(p, 1.0)
a = q[q.adopt == 1].copy()
Xm = sm.add_constant(a[["lncost", "solar"]].astype(float))
r = sm.OLS(a.lny, Xm).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.iso_code)[0]})
res["income_at_adoption"] = dict(n=int(len(a)), slope_lncost=[float(r.params["lncost"]), float(r.bse["lncost"])],
                                 median_y_wind=float(np.exp(a[a.tech == "wind"].lny.median())),
                                 median_y_solar=float(np.exp(a[a.tech == "solar"].lny.median())),
                                 by_period={str(k): float(np.exp(v)) for k, v in
                                            a.groupby([a.tech, pd.cut(a.year, [1984, 2004, 2012, 2017, 2022])]).lny.median().items()},
                                 n_by_period={str(k): int(v) for k, v in
                                              a.groupby([a.tech, pd.cut(a.year, [1984, 2004, 2012, 2017, 2022])]).size().items()})
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "v1445_adoption.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
