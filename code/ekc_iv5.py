"""Bartik-type import-demand instrument (v14.10 exploration).

Shift: partner j's total imports in year t from all countries except i (leave-one-out),
ln(M_jt - M_jit), IMTS (importer-reported CIF imports; exporter-reported exports x 1.1
where the importer did not report). Share: i's 1965-74 export shares to j (as in Table 9).
z_it = sum_j s_ij ln M_jt^(-i), shares renormalised over partners with data in t.
Variants:
  B1  all partners
  B2  partners outside i's continent only
  B3  shifts net of their continent-year mean (idiosyncratic import demand)
Nominal USD: common price changes are absorbed by year or continent-year effects.
Same tests as ekc_iv4.py: 2SLS with country + year and country + continent-year effects;
lead placebo with country and continent-year effects.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry, pycountry_convert as pcc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
path = os.path.join(DATA, "imts_annual_bilateral.csv.gz")
tw, _ = imts_weights(path)


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


t = pd.read_csv(path)
t = t[t.par.str.fullmatch(r"[A-Z]{3}") & t.rep.str.fullmatch(r"[A-Z]{3}") & (t.year >= 1965)]
m = t[t.flow == "M"].rename(columns={"rep": "imp", "par": "exp"})[["imp", "exp", "year", "value"]]
x = t[t.flow == "X"].rename(columns={"rep": "exp", "par": "imp"})[["imp", "exp", "year", "value"]]
x = x.assign(value=x.value * 1.1)
b = m.merge(x, on=["imp", "exp", "year"], how="outer", suffixes=("_m", "_x"))
b["v"] = b.value_m.fillna(b.value_x)
b = b[b.v > 0]
M = b.groupby(["year", "imp"]).v.sum().unstack()                 # year x importer
Bij = b.set_index(["year", "imp", "exp"]).v                       # bilateral imports of imp from exp
years = M.index.values
J = np.array(M.columns)
CJ = pd.Series({j: cont(j) for j in J})


def shifts_minus(i):
    """ln(M_jt - M_jit) for all j, as a year x J array."""
    own = Bij.xs(i, level="exp").unstack().reindex(index=M.index, columns=J).fillna(0.0)
    return np.log((M - own).where(lambda v: v > 0))


lnM_cont_mean = None
rows = {"B1": [], "B2": [], "B3": []}
for i in d.iso_code.unique():
    w = tw(i, list(J))
    if w is None:
        continue
    w = np.where(J == i, 0.0, w)
    if w.sum() <= 0:
        continue
    S = shifts_minus(i)
    S3 = S.copy()
    for c in CJ.dropna().unique():
        cols = CJ.index[CJ == c]
        S3[cols] = S[cols].sub(S[cols].mean(axis=1), axis=0)
    ci = cont(i)
    for nm, Sx, ww in [("B1", S, w), ("B2", S, w * np.array([CJ.get(j) != ci for j in J])), ("B3", S3, w)]:
        if ww.sum() <= 0:
            continue
        V = Sx.values
        ok = ~np.isnan(V)
        wm = ok * ww
        z = np.where(wm.sum(1) > 0, np.nansum(np.nan_to_num(V) * wm, 1) / np.maximum(wm.sum(1), 1e-12), np.nan)
        rows[nm].append(pd.DataFrame({"iso_code": i, "year": years, nm: z}))
for nm in rows:
    d = d.merge(pd.concat(rows[nm]), on=["iso_code", "year"], how="left")
d["cont"] = d.iso_code.map(cont)
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)
d = d.sort_values(["iso_code", "year"])
Y = ["lnPy", "lnEI", "lnCI"]


def iv(s, ins, fe):
    s = s.dropna(subset=[ins, "lny", "cont"] + Y).copy()
    if fe == "contyear":
        s["year"] = s.cy
    return {y: fe_iv(s, y, "lny", [], [ins], two_way=True) for y in Y}


def twfe(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.cy)
    Yv, X = W(s[y].values), W(s[xc].values.astype(float))
    bb = np.linalg.lstsq(X, Yv, rcond=None)[0]
    e = Yv - X @ bb
    Sg, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(bb[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s))}


res = {}
for nm in ["B1", "B2", "B3"]:
    res[nm] = {"year": iv(d, nm, "year"), "contyear": iv(d, nm, "contyear")}
    d[nm + "_lead5"] = d.groupby("iso_code")[nm].shift(-5)
    s = d.dropna(subset=[nm, nm + "_lead5"])
    res[nm]["lead_test"] = {y: twfe(s, y, [nm, nm + "_lead5"]) for y in Y + ["lny"]}
with open(os.path.join(OUT, "iv5_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
