"""Income instruments with actual trade data and commodity prices (v14.2).

Instruments for ln y (all with fixed pre-sample weights):
  z_grav   v14.1 shift-share, gravity weights GDP_j,1970 / dist_ij (kept for comparison)
  z_trade  same, with actual 1965-74 bilateral export weights from IMF IMTS
           (exporter reports; partner-reported imports / 1.1 where missing)
  *_far    the same with partners within 2,000 km dropped
  z_met    commodity price shift-share: sum_k w_ik ln P_kt, where P_kt is the real
           World Bank Pink Sheet price of metal k and w_ik the 1965-74 mean value of
           country i's mine output of k over its GDP (Clio-Infra/USGS volumes).
           Metals only: aluminium, iron ore, lead, tin, nickel, zinc, gold, silver.
           Copper is left out because the Clio copper series fail basic checks
           (Chile 21 kt and Zambia 0 in 1970; world output three times the USGS figure).
  z_com22  check only: all non-fuel Pink Sheet commodities, weights from BACI HS22
           2022 export composition x PWT 2015-19 export share. Post-sample weights,
           so this is not a valid instrument on its own; it shows what fuller
           commodity coverage would add.

Specifications: FE-2SLS with country effects and a linear trend (as in v14.1), and
with country and year effects; country-clustered errors; Anderson-Rubin sets;
Hansen J for z_trade + z_met; control-function version of the structural equation.
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge
from ekc_ivtools import fe_iv, partners, shift_share, gravity_weights, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
PINK = sys.argv[3] if len(sys.argv) > 3 else os.path.join(DATA, "CMO-Historical-Data-Annual.xlsx")
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
res = {}

# ------------------------------------------------------------------ trade instruments
P = partners(DATA)
tw, meta = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
res["imts"] = {"mirror_share": meta["mirror_share"],
               "late_start": {k: int(v) for k, v in meta["window_start"].items() if v > 1965}}
for name, wf, km in [("z_grav", gravity_weights(P), 0), ("z_grav_far", gravity_weights(P), 2000),
                     ("z_trade", tw, 0), ("z_trade_far", tw, 2000)]:
    d = d.merge(shift_share(d, P, wf, name, km), on=["iso_code", "year"], how="left")

# ------------------------------------------------------------------ Pink Sheet prices
x = pd.read_excel(PINK, sheet_name="Annual Prices (Real)", header=None)
names = [str(v).strip() for v in x.iloc[6]]
px = x.iloc[8:].copy()
px.columns = ["year"] + names[1:]
px = px[pd.to_numeric(px.year, errors="coerce").notna()]
px["year"] = px.year.astype(int)
px = px.set_index("year").apply(pd.to_numeric, errors="coerce")
lp = np.log(px)
lp["Coffee"] = lp[["Coffee, Arabica", "Coffee, Robusta"]].mean(axis=1)
PINKMAP = {"Cocoa": "Cocoa", "Coffee": "Coffee", "Tea": "Tea, avg 3 auctions", "Coconut oil": "Coconut oil",
           "Groundnuts": "Groundnuts", "Fish meal": "Fish meal", "Groundnut oil": "Groundnut oil",
           "Palm oil": "Palm oil", "Palm kernel oil": "Palm kernel oil", "Soybeans": "Soybeans",
           "Soybean oil": "Soybean oil", "Soybean meal": "Soybean meal", "Barley": "Barley", "Maize": "Maize",
           "Sorghum": "Sorghum", "Rice": "Rice, Thai 5%", "Wheat": "Wheat, US HRW", "Banana": "Banana, US",
           "Orange": "Orange", "Beef": "Beef", "Chicken": "Chicken", "Lamb": "Lamb", "Shrimp": "Shrimps, Mexican",
           "Sugar": "Sugar, world", "Tobacco": "Tobacco, US import u.v.", "Logs": "Logs, Malaysian",
           "Sawnwood": "Sawnwood, Malaysian", "Plywood": "Plywood", "Cotton": "Cotton, A Index",
           "Rubber": "Rubber, RSS3", "Phosphate rock": "Phosphate rock", "DAP": "DAP", "TSP": "TSP",
           "Urea": "Urea", "Potassium chloride": "Potassium chloride", "Aluminum": "Aluminum",
           "Iron ore": "Iron ore, cfr spot", "Copper": "Copper", "Lead": "Lead", "Tin": "Tin",
           "Nickel": "Nickel", "Zinc": "Zinc", "Gold": "Gold", "Platinum": "Platinum", "Silver": "Silver"}
LP = lp.loc[1960:2022, [v for v in PINKMAP.values()]]
LP.columns = list(PINKMAP.keys())
full_prices = [k for k in LP.columns if LP.loc[1965:2022, k].notna().all()]
res["commodities_full_price_1965_2022"] = full_prices

# ------------------------------------------------------------------ z_met (production weights)
raw = pd.read_csv(os.path.join(DATA, "owid-co2-data.csv"), usecols=["country", "iso_code", "year", "gdp"])
name2iso = raw.dropna(subset=["iso_code"]).drop_duplicates("country").set_index("country").iso_code.to_dict()
name2iso.update({"Congo, DRC": "COD", "Czech Republic": "CZE", "Korea": "KOR", "Macedonia": "MKD",
                 "Swaziland": "SWZ"})
mp = pd.read_csv(os.path.join(DATA, "owid_metal_production_clio_usgs.csv"))
mp.columns = [c.replace(" Production (Clio-Infra & USGS)", "") for c in mp.columns]
mp["iso_code"] = mp.Entity.map(name2iso)
# volume units: kt for base metals, Mt for iron ore, t for gold and silver; to tonnes or troy oz
METALS = {"Aluminium": ("Aluminum", 1e3), "Iron Ore": ("Iron ore", 1e6), "Lead": ("Lead", 1e3),
          "Tin": ("Tin", 1e3), "Nickel": ("Nickel", 1e3), "Zinc": ("Zinc", 1e3),
          "Gold": ("Gold", 32150.7), "Silver": ("Silver", 32150.7)}
gdp = raw.dropna(subset=["iso_code", "gdp"]).set_index(["iso_code", "year"]).gdp
pre = mp[(mp.Year >= 1965) & (mp.Year <= 1974) & mp.iso_code.notna()].copy()
wm = {}
for col, (pk, scale) in METALS.items():
    val = pre[col].fillna(0) * scale * np.exp(LP.loc[pre.Year, pk].values)      # real 2010 USD
    g = gdp.reindex(list(zip(pre.iso_code, pre.Year))).values
    pre["w_" + pk] = val / g
W_met = pre.groupby("iso_code")[["w_" + v[0] for v in METALS.values()]].mean().fillna(0.0)
W_met.columns = [c[2:] for c in W_met.columns]
res["met_weights_top"] = W_met.sum(1).sort_values(ascending=False).head(12).round(4).to_dict()


def price_shift_share(Wk, name):
    Z = Wk.values @ LP.loc[:, Wk.columns].fillna(0.0).T.values          # countries x years
    return pd.DataFrame(Z, index=Wk.index, columns=LP.index).stack().rename(name).reset_index() \
             .rename(columns={"level_1": "year"})


d = d.merge(price_shift_share(W_met, "z_met"), on=["iso_code", "year"], how="left")
d["z_met"] = d.z_met.fillna(0.0)          # countries with no recorded mine output

# ------------------------------------------------------------------ z_com22 (BACI 2022 check)
b = pd.read_csv(os.path.join(DATA, "baci_hs22_2022_commodities.csv"))
b = b[b.com.isin(full_prices)]
b["sh"] = b.value / b.total
pwt = pd.read_csv(os.path.join(DATA, "pwt1001.csv"))
xsh2 = pwt[(pwt.year >= 2015) & (pwt.year <= 2019)].groupby("isocode").csh_x.mean()
Wc = b.pivot_table(index="iso_code", columns="com", values="sh", fill_value=0.0)
Wc = Wc.mul(xsh2.reindex(Wc.index), axis=0).dropna()
d = d.merge(price_shift_share(Wc, "z_com22"), on=["iso_code", "year"], how="left")

# ------------------------------------------------------------------ estimates
def block(s, instr, two_way):
    exog = [] if two_way else ["t"]
    return {y: fe_iv(s, y, "lny", exog, instr, two_way=two_way) for y in ["lnPy", "lnEI", "lnCI"]}


specs = {"z_grav": ["z_grav"], "z_grav_far": ["z_grav_far"], "z_trade": ["z_trade"],
         "z_trade_far": ["z_trade_far"], "z_met": ["z_met"], "z_com22": ["z_com22"],
         "z_trade+z_met": ["z_trade", "z_met"]}
for lab, two in [("trend", False), ("twoway", True)]:
    res[lab] = {}
    for k, ins in specs.items():
        s = d.dropna(subset=ins + ["lny", "lnPy", "lnEI", "lnCI"])
        res[lab][k] = block(s, ins, two)


def ar_set(s, ycol, instr, two_way, grid=np.linspace(-6, 3, 901)):
    W = Within(s.iso_code, s.year) if two_way else Within(s.iso_code)
    y, xx = W(s[ycol].values), W(s.lny.values)
    Zm = W(s[[instr] + ([] if two_way else ["t"])].values.astype(float))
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
    if not keep:
        return None
    return (float(min(keep)), float(max(keep)), bool(min(keep) <= grid[0] or max(keep) >= grid[-1]))


s = d.dropna(subset=["z_trade"])
res["anderson_rubin_trade"] = {y: ar_set(s, y, "z_trade", False) for y in ["lnPy", "lnEI", "lnCI"]}
res["anderson_rubin_trade_twoway"] = {y: ar_set(s, y, "z_trade", True) for y in ["lnPy", "lnEI", "lnCI"]}

# control function, structural equation (tau = 1), z_trade
W = Within(s.iso_code)
Xf = W(np.column_stack([s.z_trade.values, s.t.values]))
v = W(s.lny.values) - Xf @ np.linalg.lstsq(Xf, W(s.lny.values), rcond=None)[0]
lny, t = s.lny.values, s.t.values
gy = mean_growth(s)
for lab, cf in [("nls_no_cf", None), ("nls_cf", v)]:
    if cf is None:
        f, p0 = (lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)), [1.7, np.log(95), 0.025]
    else:
        f, p0 = (lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * cf), [1.7, np.log(95), 0.025, 0.0]
    r = fit(f, s.lnPy.values, p0, W, s.iso_code)
    p, V = r["p"], r["V"]
    res["trade_" + lab] = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), n=int(len(s)),
                               margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))

res["corr_instruments"] = d[["z_grav", "z_trade", "z_met", "z_com22"]].corr().round(3).to_dict()
with open(os.path.join(OUT, "iv2_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
