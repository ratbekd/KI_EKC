"""Product-level Bartik instrument for income (v14.10 exploration).

Shares: country i's export composition across 4-digit SITC Rev. 2 products, 1962-64
(before the panel starts), Harvard Growth Lab Atlas data.
Shifts: ln world exports of product p in year t, leaving out country i (P1, P3) or
leaving out every country on i's continent (P2).
z_it = sum_p s_ip ln X_pt^(-i), shares renormalised over products with positive shifts.
Products: P1 and P2 drop fuels and energy-intensive goods (SITC 25 pulp, 3 mineral fuels,
51-52 basic chemicals, 56 fertilisers, 64 paper, 66 non-metallic minerals incl. cement,
67 iron and steel, 68 non-ferrous metals); P3 keeps all products.
Tests as in ekc_iv4.py: 2SLS with country effects and a trend, country + year effects,
and country + continent-year effects; lead placebo with continent-year effects.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry, pycountry_convert as pcc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


X = pd.read_csv(os.path.join(DATA, "sitc4_exports.csv.gz"), dtype={"p": str})
X = X[(X.year >= 1962) & (X.year <= 2022) & X.iso.str.fullmatch(r"[A-Z]{3}")]
EI = ("25", "3", "51", "52", "56", "64", "66", "67", "68")
X["clean"] = ~X.p.str.startswith(EI)
X["cont"] = X.iso.map(cont)
years = np.arange(1962, 2023)


def build(name, clean_only, loco):
    Xs = X[X.clean] if clean_only else X
    world = Xs.pivot_table(index="year", columns="p", values="x", aggfunc="sum").reindex(years)
    bycont = Xs.groupby(["cont", "year", "p"]).x.sum()
    sh = Xs[Xs.year <= 1964].groupby(["iso", "p"]).x.sum()
    rows = []
    for i in d.iso_code.unique():
        if i not in sh.index.get_level_values(0):
            continue
        s = sh.loc[i]
        s = s / s.sum()
        P = s.index
        if loco:
            ci = cont(i)
            if ci is None:
                continue
            sub = bycont.loc[ci].unstack().reindex(index=years, columns=P).fillna(0.0) if ci in bycont.index.get_level_values(0) else 0.0
        else:
            sub = Xs[Xs.iso == i].pivot_table(index="year", columns="p", values="x", aggfunc="sum").reindex(index=years, columns=P).fillna(0.0)
        rest = world[P].fillna(0.0) - sub
        L = np.log(rest.where(rest > 0))
        ok = L.notna().values
        w = ok * s.values
        z = (np.nan_to_num(L.values) * w).sum(1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)
        rows.append(pd.DataFrame({"iso_code": i, "year": years, name: z}))
    return pd.concat(rows)


for nm, cl, lo in [("P1", True, False), ("P2", True, True), ("P3", False, False)]:
    d = d.merge(build(nm, cl, lo), on=["iso_code", "year"], how="left")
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


res = {"products_clean": int(X[X.clean].p.nunique()), "products_all": int(X.p.nunique())}
for nm in ["P1", "P2", "P3"]:
    res[nm] = {fe: iv(d, nm, fe) for fe in ["trend", "year", "contyear"]}
    d[nm + "_lead5"] = d.groupby("iso_code")[nm].shift(-5)
    s = d.dropna(subset=[nm, nm + "_lead5"])
    res[nm]["lead_test"] = {y: twfe(s, y, [nm, nm + "_lead5"]) for y in Y + ["lny"]}
with open(os.path.join(OUT, "iv6_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
