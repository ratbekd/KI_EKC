"""Non-fuel commodity price shocks with pre-sample export weights (v14.13 exploration).

z_it = sum_c s_ic ln p_ct, where p_ct is the real World Bank (Pink Sheet) price of commodity c
and s_ic is commodity c's share of country i's exports in 1962-64 (Harvard Atlas, SITC Rev. 2).
Commodities and SITC codes:
  agriculture: cocoa 072, coffee 071, tea 0741, coconut oil 4243, copra 2231, groundnuts 2221,
    groundnut oil 4234, palm oil 4242, soybeans 2222, soybean oil 4232, maize 044, rice 042,
    wheat 041, bananas 0573, beef 011, sugar 061, tobacco 121, logs 247, sawnwood 248,
    cotton 263, rubber 232
  ores: phosphate rock 2713, iron ore 281, copper ore 2871, nickel ore 2872, lead ore 2874,
    zinc ore 2875, tin ore 2876, precious-metal ores 2891, gold 9710
  refined metals (energy-intensive smelting): copper 682, nickel 683, lead 685, zinc 686, tin 687,
    silver and platinum 681
Fuels, aluminium and bauxite, fertilisers and steel are excluded.
Variants: C1 agriculture; C2 agriculture + ores; C3 C2 + refined metals; each also scaled by
the 1962-64 export share of GDP (PWT csh_x, as in ekc_ivtools.partners).
Tests: 2SLS with country effects and trend, country + year, country + continent-year effects;
lead placebo (five-year lead of the instrument) with continent-year effects.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry, pycountry_convert as pcc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, partners, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))

AG = {"cocoa": (11, ["072"]), "coffee": ((12, 13), ["071"]), "tea": (14, ["0741"]), "coconut": (18, ["4243", "2231"]),
      "groundnut": (19, ["2221"]), "groundnut_oil": (21, ["4234"]), "palm_oil": (22, ["4242"]),
      "soybeans": (24, ["2222"]), "soy_oil": (25, ["4232"]), "maize": (28, ["044"]), "rice": (30, ["042"]),
      "wheat": (34, ["041"]), "banana": (36, ["0573"]), "beef": (39, ["011"]), "sugar": (45, ["061"]),
      "tobacco": (46, ["121"]), "logs": (47, ["247"]), "sawnwood": (49, ["248"]), "cotton": (52, ["263"]),
      "rubber": (54, ["232"])}
ORE = {"phosphate": (55, ["2713"]), "iron_ore": (61, ["281"]), "copper_ore": (62, ["2871"]), "nickel_ore": (65, ["2872"]),
       "lead_ore": (63, ["2874"]), "zinc_ore": (66, ["2875"]), "tin_ore": (64, ["2876"]), "silver_ore": (69, ["2891"]),
       "gold": (67, ["9710"])}
MET = {"copper": (62, ["682"]), "nickel": (65, ["683"]), "lead": (63, ["685"]), "zinc": (66, ["686"]),
       "tin": (64, ["687"]), "silver": (69, ["681"])}

px = pd.read_excel(os.path.join(DATA, "CMO-Historical-Data-Annual.xlsx"), sheet_name="Annual Prices (Real)", header=None)
yrs = pd.to_numeric(px.iloc[8:, 0], errors="coerce")
P = pd.DataFrame(index=yrs.values)


def price(col):
    if isinstance(col, tuple):
        return np.log(pd.concat([pd.to_numeric(px.iloc[8:, c], errors="coerce") for c in col], axis=1).mean(axis=1)).values
    return np.log(pd.to_numeric(px.iloc[8:, col], errors="coerce")).values


for k, (col, _) in {**AG, **ORE, **MET}.items():
    P[k] = price(col)
P = P[P.index.notna()]
P.index = P.index.astype(int)
P = P.loc[1962:2022]
P = P.ffill().bfill()                                   # a few series start after 1962

X = pd.read_csv(os.path.join(DATA, "sitc4_exports.csv.gz"), dtype={"p": str})
X = X[(X.year >= 1962) & (X.year <= 1964)]
tot = X.groupby("iso").x.sum()


def shares(groups):
    S = {}
    for k, (_, codes) in groups.items():
        S[k] = X[X.p.str.startswith(tuple(codes))].groupby("iso").x.sum().reindex(tot.index).fillna(0) / tot
    return pd.DataFrame(S)


xsh = partners(DATA)["xsh"]
VAR = {"C1": AG, "C2": {**AG, **ORE}, "C3": {**AG, **ORE, **MET}}
res = {"commodity_share_of_exports_1962_64": {}}
for nm, G in VAR.items():
    S = shares(G)
    res["commodity_share_of_exports_1962_64"][nm] = float(S.sum(1).median())
    Z = S.values @ P[list(G)].values.T                   # countries x years
    zz = pd.DataFrame(Z, index=S.index, columns=P.index).stack().rename(nm).reset_index()
    zz.columns = ["iso_code", "year", nm]
    d = d.merge(zz, on=["iso_code", "year"], how="left")
    d[nm + "s"] = d[nm] * d.iso_code.map(xsh)


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


d["cont"] = d.iso_code.map(cont)
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)
d = d.sort_values(["iso_code", "year"])
Y = ["lnPy", "lnEI", "lnCI"]


def iv(s, ins, fe):
    s = s.dropna(subset=[ins, "lny", "cont"] + Y).copy()
    if fe == "trend":
        return {y: fe_iv(s, y, "lny", ["t"], [ins]) for y in Y}
    if fe == "contyear":
        s["year"] = s.cy
    return {y: fe_iv(s, y, "lny", [], [ins], two_way=True) for y in Y}


def twfe(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.cy)
    Yv, Xm = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(Xm, Yv, rcond=None)[0]
    e = Yv - Xm @ b
    Sg, G = _clustered(Xm, e, s.iso_code.values)
    A = np.linalg.pinv(Xm.T @ Xm)
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s))}


for nm in ["C1", "C1s", "C2", "C2s", "C3", "C3s"]:
    res[nm] = {fe: iv(d, nm, fe) for fe in ["trend", "year", "contyear"]}
    d[nm + "_lead5"] = d.groupby("iso_code")[nm].shift(-5)
    s = d.dropna(subset=[nm, nm + "_lead5"])
    res[nm]["lead_test"] = {y: twfe(s, y, [nm, nm + "_lead5"]) for y in Y + ["lny"]}
with open(os.path.join(OUT, "iv7_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
