"""Two checks for v14.7.

Part 1. Country-varying exposure to specific cost changes (all with country and year
effects, ln y, (ln y)^2, and an exposure-specific linear trend; errors clustered by country):
  S  solar resource x world solar module price. Solar resource is proxied by geography:
     sun_i = -|latitude_i| (standardised), predetermined. Interaction with
     ln(p_t/p_1990), zero before 1990, through 2019 (module price series).
  G  relative fuel price x pre-sample coal dependence: coal_i = mean coal share of
     primary energy, first five years <= 2000 (standardised), times
     ln(P_gas,Europe / P_coal,Australia), from 1970 (Pink Sheet, real).
  F  the fossil-electricity exposure x world deployment of Table 4, for comparison.
  Outcomes: ln CI, ln EI and primary-energy shares of coal, gas, solar, wind, nuclear, hydro.
  A horse race puts F, S and G in one regression.

Part 2. Regional shocks and the income instrument (partners' income, IMTS 1965-74 weights):
  continent-year effects; leave-own-continent-out instrument; distance cut-offs;
  a lead test (partners' income five years ahead, given current); and a placebo
  that replaces partners' income with partners' energy intensity.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry_convert as pcc
import pycountry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, partners, shift_share, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2
res = {}


def twfe(s, y, xc, fe2=None):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year if fe2 is None else s[fe2])
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique())}


z = lambda v: (v - v.mean()) / v.std()

# ------------------------------------------------------------------ Part 1 exposures
cc = pd.read_csv(os.path.join(DATA, "countries.csv"), keep_default_na=False)
cc = cc[cc.latitude != ""]
cc["iso3"] = cc.country.map(lambda a: getattr(pycountry.countries.get(alpha_2=a), "alpha_3", None))
lat = cc.dropna(subset=["iso3"]).set_index("iso3").latitude.astype(float)
d["sun"] = -d.iso_code.map(lat).abs()

sh_cols = ["coal_share_energy", "gas_share_energy", "solar_share_energy", "wind_share_energy",
           "nuclear_share_energy", "hydro_share_energy"]
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"), usecols=["iso_code", "year"] + sh_cols)
d = d.merge(en, on=["iso_code", "year"], how="left")
pre = d[(d.year <= 2000) & d.coal_share_energy.notna()].sort_values("year")
d["coal0"] = d.iso_code.map(pre.groupby("iso_code").head(5).groupby("iso_code").coal_share_energy.mean())

px = pd.read_excel(os.path.join(DATA, "CMO-Historical-Data-Annual.xlsx"), sheet_name="Annual Prices (Real)", header=None)
yrs = pd.to_numeric(px.iloc[8:, 0], errors="coerce")
fuel = pd.DataFrame({"year": yrs, "coal": pd.to_numeric(px.iloc[8:, 5], errors="coerce"),
                     "gas": pd.to_numeric(px.iloc[8:, 8], errors="coerce")}).dropna()
fuel["year"] = fuel.year.astype(int)
fuel["lrel"] = np.log(fuel.gas / fuel.coal)
d = d.merge(fuel[["year", "lrel"]], on="year", how="left")
pv = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
pv = pv[pv.Entity == "World"].set_index("Year")["Unit cost"]
d["lpv"] = np.where(d.year >= 1990, np.log(d.year.map(pv)) - np.log(pv[1990]), 0.0)
lnK90 = np.log(d.loc[d.year == 1990, "Kws_world"].iloc[0])
d["dlnK"] = np.where(d.year >= 1990, np.log(d.Kws_world.clip(lower=1e-9)) - lnK90, 0.0)

OUTC = ["lnCI", "lnEI"] + sh_cols
p1 = {}
# S: solar resource x module price, 1965-2019
s = d[d.sun.notna() & (d.year <= 2019)].copy()
s["xs"] = z(s.sun)
s["xs_p"], s["xs_t"] = s["xs"] * s.lpv, s["xs"] * s.t
p1["solar"] = {y: twfe(s, y, ["xs_p", "xs_t", "lny", "lny2"]) for y in OUTC}
# G: coal dependence x gas/coal price, 1970-2022
g = d[d.coal0.notna() & d.lrel.notna()].copy()
g["xc"] = z(g.coal0)
g["xc_r"], g["xc_t"] = g.xc * g.lrel, g.xc * g.t
p1["gascoal"] = {y: twfe(g, y, ["xc_r", "xc_t", "lny", "lny2"]) for y in OUTC}
# F: fossil electricity x world deployment (Table 4)
f = d[d.x_fe.notna()].copy()
f["xf"] = z(f.x_fe)
f["xf_K"], f["xf_t"] = f.xf * f.dlnK, f.xf * f.t
p1["fossil_elec"] = {y: twfe(f, y, ["xf_K", "xf_t", "lny", "lny2"]) for y in OUTC}
# horse race, 1970-2019
h = d[d.x_fe.notna() & d.coal0.notna() & d.sun.notna() & d.lrel.notna() & (d.year <= 2019)].copy()
for c, v in [("xf", "x_fe"), ("xc", "coal0"), ("xs", "sun")]:
    h[c] = z(h[v])
h["xf_K"], h["xc_r"], h["xs_p"] = h.xf * h.dlnK, h.xc * h.lrel, h["xs"] * h.lpv
h["xf_t"], h["xc_t"], h["xs_t"] = h.xf * h.t, h.xc * h.t, h["xs"] * h.t
X = ["xf_K", "xc_r", "xs_p", "xf_t", "xc_t", "xs_t", "lny", "lny2"]
p1["horse_race"] = {y: twfe(h, y, X) for y in ["lnCI", "lnEI", "coal_share_energy", "gas_share_energy"]}
p1["corr_exposures"] = h[["x_fe", "coal0", "sun"]].corr().round(3).to_dict()
p1["gas_coal_ratio"] = {int(k): float(v) for k, v in fuel.set_index("year").lrel.loc[[1970, 1980, 1990, 2000, 2010, 2019, 2022]].items()}
res["part1"] = p1

# ------------------------------------------------------------------ Part 2 regional shocks
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
xsh = P["xsh"]


def cont(iso3):
    try:
        a2 = pycountry.countries.get(alpha_3=iso3).alpha_2
        return pcc.country_alpha2_to_continent_code(a2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


d["cont"] = d.iso_code.map(cont)
CONT = {j: cont(j) for j in P["Jc"]}


def unscaled(name, km=0.0, drop_same_continent=False):
    def w(i, Jc):
        base = tw(i, Jc)
        if base is None:
            return None
        if drop_same_continent:
            ci = cont(i)
            base = base * np.array([CONT[j] != ci for j in Jc])
        return base
    zz = shift_share(d, P, w, name, km)
    zz[name] = zz[name] / zz.iso_code.map(xsh)
    return zz


for name, km, lo in [("zu", 0, False), ("zu_far2", 2000, False), ("zu_loco", 0, True)]:
    d = d.merge(unscaled(name, km, lo), on=["iso_code", "year"], how="left")
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)
d = d.sort_values(["iso_code", "year"])
d["zu_lead5"] = d.groupby("iso_code").zu.shift(-5)
Y = ["lnPy", "lnEI", "lnCI"]


def iv(s, instr, fe="trend"):
    s = s.dropna(subset=instr + ["lny"] + Y + ["cont"])
    if fe == "trend":
        return {y: fe_iv(s, y, "lny", ["t"], instr) for y in Y}
    if fe == "year":
        return {y: fe_iv(s, y, "lny", [], instr, two_way=True) for y in Y}
    # continent-year effects: absorb via two-way within on (country, continent-year)
    s = s.copy()
    s["year_orig"] = s.year
    s["year"] = s.cy
    return {y: fe_iv(s, y, "lny", [], instr, two_way=True) for y in Y}


p2 = {}
for lab, ins in [("all", ["zu"]), ("far2000", ["zu_far2"]), ("leave_continent_out", ["zu_loco"])]:
    for fe in ["trend", "year", "contyear"]:
        p2[f"{lab}_{fe}"] = iv(d, ins, fe)
# lead test: reduced form of outcomes on current and lead instrument, country + year effects
s = d.dropna(subset=["zu", "zu_lead5"] + Y)
p2["lead_test_reduced_form"] = {y: twfe(s, y, ["zu", "zu_lead5"]) for y in Y + ["lny"]}
res["part2"] = p2
res["continents"] = d.drop_duplicates("iso_code").cont.value_counts().to_dict()

with open(os.path.join(OUT, "v147_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

# control-function margin and AR sets with the leave-continent-out instrument
from ekc_data import mean_growth
from ekc_nls import fit, delta
from ekc_models import hinge
s = d.dropna(subset=["zu_loco"] + Y).copy()
W = Within(s.iso_code)
Xf = W(np.column_stack([s.zu_loco.values, s.t.values]))
v = W(s.lny.values) - Xf @ np.linalg.lstsq(Xf, W(s.lny.values), rcond=None)[0]
lny, t = s.lny.values, s.t.values
gy = mean_growth(s)
r = fit(lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * v, s.lnPy.values,
        [1.7, np.log(95), 0.025, 0.0], W, s.iso_code)
res["part2"]["loco_cf"] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(),
                               margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))


def ar_set(s, ycol, instr, grid=np.linspace(-6, 3, 901)):
    W = Within(s.iso_code)
    y, xx = W(s[ycol].values), W(s.lny.values)
    Zm = W(s[[instr, "t"]].values.astype(float))
    keep = []
    for bb in grid:
        u = y - bb * xx
        c = np.linalg.lstsq(Zm, u, rcond=None)[0]
        e = u - Zm @ c
        S, G = _clustered(Zm, e, s.iso_code.values)
        A = np.linalg.pinv(Zm.T @ Zm)
        V = A @ (S.T @ S) @ A * G / (G - 1)
        if c[0] ** 2 / V[0, 0] < 3.841:
            keep.append(bb)
    return (float(min(keep)), float(max(keep))) if keep else None


res["part2"]["loco_AR"] = {y: ar_set(s, y, "zu_loco") for y in Y}
with open(os.path.join(OUT, "v147_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
