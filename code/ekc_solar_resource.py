"""Country solar resource x world solar cost (v14.8).

Solar resource: Global Solar Atlas country averages (World Bank/ESMAP and Solargis 2020,
"Global Photovoltaic Power Potential by Country"): practical potential PVOUT Level 1
(kWh/kWp/day) and theoretical GHI (kWh/m2/day), long-term, predetermined.
Exposure (standardised) is interacted with
  (a) ln world PV module price relative to 1990 (zero before 1990), to 2019, and
  (b) ln world wind and solar capacity relative to 1990 (as in Table 4).
All regressions: country and year effects, exposure x linear trend, ln y, (ln y)^2;
errors clustered by country. A horse race adds the fossil-electricity exposure.
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lny2"] = d.lny ** 2


def twfe(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique())}


z = lambda v: (v - v.mean()) / v.std()
g = pd.read_csv(os.path.join(DATA, "solargis_pvpotential_countryranking_2020.csv"), header=1)
g.columns = [" ".join(str(c).split()) for c in g.columns]
pv_col = [c for c in g.columns if c.startswith("Average practical potential")][0]
ghi_col = [c for c in g.columns if c.startswith("Average theoretical potential")][0]
g = g[g.ISO_A3.str.len() == 3]
d["pvout"] = d.iso_code.map(pd.to_numeric(g.set_index("ISO_A3")[pv_col], errors="coerce"))
d["ghi"] = d.iso_code.map(pd.to_numeric(g.set_index("ISO_A3")[ghi_col], errors="coerce"))

sh = ["coal_share_energy", "gas_share_energy", "solar_share_energy", "wind_share_energy"]
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"), usecols=["iso_code", "year"] + sh)
d = d.merge(en, on=["iso_code", "year"], how="left")
pv = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
pv = pv[pv.Entity == "World"].set_index("Year")["Unit cost"]
d["lpv"] = np.where(d.year >= 1990, np.log(d.year.map(pv)) - np.log(pv[1990]), 0.0)
lnK90 = np.log(d.loc[d.year == 1990, "Kws_world"].iloc[0])
d["dlnK"] = np.where(d.year >= 1990, np.log(d.Kws_world.clip(lower=1e-9)) - lnK90, 0.0)

OUTC = ["lnCI", "lnEI"] + sh
res = {"countries_with_pvout": int(d.dropna(subset=["pvout"]).iso_code.nunique())}
for ex in ["pvout", "ghi"]:
    s = d[d[ex].notna() & (d.year <= 2019)].copy()
    s["e"] = z(s[ex])
    s["e_p"], s["e_K"], s["e_t"] = s.e * s.lpv, s.e * s.dlnK, s.e * s.t
    res[ex + "_price"] = {y: twfe(s, y, ["e_p", "e_t", "lny", "lny2"]) for y in OUTC}
    res[ex + "_deploy"] = {y: twfe(s, y, ["e_K", "e_t", "lny", "lny2"]) for y in OUTC}
h = d[d.pvout.notna() & d.x_fe.notna() & (d.year <= 2019)].copy()
h["e"], h["f"] = z(h.pvout), z(h.x_fe)
h["e_K"], h["e_t"], h["f_K"], h["f_t"] = h.e * h.dlnK, h.e * h.t, h.f * h.dlnK, h.f * h.t
res["horse_race"] = {y: twfe(h, y, ["f_K", "e_K", "f_t", "e_t", "lny", "lny2"]) for y in OUTC}
# horse race as in Table exposure2 Panel B, with PVOUT in place of latitude
pre = d[(d.year <= 2000) & d.coal_share_energy.notna()].sort_values("year")
d["coal0"] = d.iso_code.map(pre.groupby("iso_code").head(5).groupby("iso_code").coal_share_energy.mean())
px = pd.read_excel(os.path.join(DATA, "CMO-Historical-Data-Annual.xlsx"), sheet_name="Annual Prices (Real)", header=None)
fuel = pd.DataFrame({"year": pd.to_numeric(px.iloc[8:, 0], errors="coerce"),
                     "coal": pd.to_numeric(px.iloc[8:, 5], errors="coerce"),
                     "gas": pd.to_numeric(px.iloc[8:, 8], errors="coerce")}).dropna()
fuel["year"] = fuel.year.astype(int)
fuel["lrel"] = np.log(fuel.gas / fuel.coal)
d = d.merge(fuel[["year", "lrel"]], on="year", how="left")
h3 = d[d.x_fe.notna() & d.coal0.notna() & d.pvout.notna() & d.lrel.notna() & (d.year <= 2019)].copy()
for c, v in [("xf", "x_fe"), ("xc", "coal0"), ("xs", "pvout")]:
    h3[c] = z(h3[v])
h3["xf_K"], h3["xc_r"], h3["xs_p"] = h3.xf * h3.dlnK, h3.xc * h3.lrel, h3["xs"] * h3.lpv
h3["xf_t"], h3["xc_t"], h3["xs_t"] = h3.xf * h3.t, h3.xc * h3.t, h3["xs"] * h3.t
X3 = ["xf_K", "xc_r", "xs_p", "xf_t", "xc_t", "xs_t", "lny", "lny2"]
res["horse_race3"] = {y: twfe(h3, y, X3) for y in ["lnCI", "lnEI", "coal_share_energy"]}
res["corr_pvout_xfe"] = float(h.drop_duplicates("iso_code")[["pvout", "x_fe"]].corr().iloc[0, 1])
with open(os.path.join(OUT, "solar_resource_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1)
for k, v in res.items():
    if isinstance(v, dict):
        print(k)
        for y, r in v.items():
            print("  ", y, {c: (round(b[0], 4), round(b[1], 4)) for c, b in r.items() if c[:2] in ("e_", "f_")}, r["N"])
    else:
        print(k, v)
