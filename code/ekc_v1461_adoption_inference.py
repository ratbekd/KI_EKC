"""v14.61: common-shock inference for the within-country-year adoption test (main Table 3, columns 3-5).
With country-by-year effects the cost regressor is the solar-wind world cost gap, one value per year, so
countries do not give independent draws of it. This script
  (1) counts the years and country-years in which both technologies are still at risk;
  (2) re-estimates columns 3-5 as the equivalent paired-difference regression (solar minus wind, one row
      per country-year with both at risk), which gives identical coefficients;
  (3) reports standard errors clustered by country (as in the paper), by year, two-way by country and year
      (Cameron-Gelbach-Miller, small-sample factor and t critical values with years-1 degrees of freedom),
      by five-year blocks, and Newey-West on the year-level score sums (lags 2 and 4);
  (4) collapses to one observation per year (mean paired difference, weighted by the number of country-years)
      and regresses it on the cost gap with Newey-West errors;
  (5) a wild-cluster bootstrap by year (Rademacher, 1999 draws, null imposed) for the cost coefficient.
Data construction is copied from ekc_v1460_cost_policy.py.
Writes output/v1461_adoption_inference.json."""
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
def ses(X, u, groups_list):
    A = np.linalg.pinv(X.T @ X); n, k = X.shape
    def meat(g):
        gi = pd.factorize(g)[0]; G = gi.max() + 1
        S = np.column_stack([np.bincount(gi, X[:, j] * u, G) for j in range(k)])
        return S.T @ S, G
    return A, meat
def run(cols, label):
    X = np.column_stack([np.ones(len(P))] + [P[c].values for c in cols]); y = P.dA.values
    b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b; n, k = X.shape
    A = np.linalg.pinv(X.T @ X)
    def clus(g):
        gi = pd.factorize(g)[0]; G = gi.max() + 1
        S = np.column_stack([np.bincount(gi, X[:, j] * u, G) for j in range(k)])
        return A @ (S.T @ S) @ A * G / (G - 1) * (n - 1) / (n - k), G
    Vc, Gc = clus(P.iso_code.values); Vy, Gy = clus(P.year.values)
    Vcy, _ = clus((P.iso_code + P.year.astype(str)).values)   # = HC
    V2 = Vc + Vy - Vcy
    if np.any(np.diag(V2) < 0): V2 = Vc + Vy
    Vb, Gb = clus(((P.year - 1986) // 5).values)
    # Newey-West on year-level score sums
    yrs = np.sort(P.year.unique()); S = np.array([X[P.year.values == t].T @ u[P.year.values == t] for t in yrs])
    def nw(L):
        O = S.T @ S
        for l in range(1, L + 1):
            G_ = S[l:].T @ S[:-l]; O += (1 - l / (L + 1)) * (G_ + G_.T)
        return A @ O @ A * len(yrs) / (len(yrs) - 1)
    o = {"b": float(b[1]), "se_country": float(np.sqrt(Vc[1, 1])), "G_country": int(Gc), "se_year": float(np.sqrt(Vy[1, 1])), "G_year": int(Gy),
         "se_twoway": float(np.sqrt(V2[1, 1])), "se_5yr_blocks": float(np.sqrt(Vb[1, 1])), "G_blocks": int(Gb),
         "se_nw_year_scores_L2": float(np.sqrt(nw(2)[1, 1])), "se_nw_year_scores_L4": float(np.sqrt(nw(4)[1, 1]))}
    o["p_twoway_t"] = float(2 * stats.t.sf(abs(o["b"] / o["se_twoway"]), Gy - 1))
    o["p_year_t"] = float(2 * stats.t.sf(abs(o["b"] / o["se_year"]), Gy - 1))
    o["p_blocks_t"] = float(2 * stats.t.sf(abs(o["b"] / o["se_5yr_blocks"]), Gb - 1))
    o["p_nw4_t"] = float(2 * stats.t.sf(abs(o["b"] / o["se_nw_year_scores_L4"]), Gy - 1))
    # wild cluster bootstrap by year, null b1 = 0 imposed, Rademacher weights
    rng = np.random.default_rng(1461)
    Xr = np.delete(X, 1, axis=1); br = np.linalg.lstsq(Xr, y, rcond=None)[0]; ur = y - Xr @ br; fr = Xr @ br
    gi = pd.factorize(P.year.values)[0]; G = gi.max() + 1
    def tstat(yy):
        bb = np.linalg.lstsq(X, yy, rcond=None)[0]; uu = yy - X @ bb
        Sg = np.column_stack([np.bincount(gi, X[:, j] * uu, G) for j in range(k)])
        V = A @ (Sg.T @ Sg) @ A * G / (G - 1) * (n - 1) / (n - k); return bb[1] / np.sqrt(V[1, 1])
    t0 = tstat(y); tb = np.array([tstat(fr + ur * rng.choice([-1.0, 1.0], G)[gi]) for _ in range(1999)])
    o["wild_year_p"] = float(np.mean(np.abs(tb) >= abs(t0)))
    # collapsed to years, weighted by country-years
    Y = P.groupby("year").agg(dA=("dA", "mean"), dC=("dC", "first"), dPol=("dPol", "mean"), n=("dA", "size"), t=("t", "first")).reset_index()
    Xy = sm.add_constant(Y[cols]); wls = sm.WLS(Y.dA, Xy, weights=Y.n).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    o["collapsed"] = {"b": float(wls.params["dC"]), "se_nw4": float(wls.bse["dC"]), "years": int(len(Y)),
                      "p_t": float(2 * stats.t.sf(abs(wls.params["dC"] / wls.bse["dC"]), len(Y) - len(cols) - 1))}
    res[label] = o
    print(label, json.dumps(o), flush=True)
run(["dC"], "col3")
run(["dC", "dPol"], "col4")
run(["dC", "t", "dPol"], "col5")
json.dump(res, open(os.path.join(OUT, "v1461_adoption_inference.json"), "w"), indent=1)
