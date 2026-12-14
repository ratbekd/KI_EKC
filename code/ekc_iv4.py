"""Can the income instrument survive regional shocks? (v14.10 exploration)

v14.7 showed that partners' income (IMTS 1965-74 export weights) loses its first
stage under continent-year effects (F 1.8) and fails a lead placebo. Here the
shift is purged of regional co-movement before it is shared out:
  I1  partners' idiosyncratic income: ln y_jt minus the mean of ln y in j's continent in t
  I2  I1 with partners outside i's own continent only
  I3  partners' cyclical income: ln y_jt minus j's own linear trend (HP-free, 1965-2022)
  I4  I3 with partners outside i's own continent only
All unscaled (weights sum to one). Second stage: country effects plus continent-year
effects (the demanding case), and country + year effects. Lead placebo: reduced form of
outcomes on the instrument and its five-year lead, with country and continent-year effects.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry, pycountry_convert as pcc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, partners, shift_share, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


d["cont"] = d.iso_code.map(cont)
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)
LY = P["LY"]
CJ = pd.Series({j: cont(j) for j in LY.columns})
# I1 shift: partner income net of its continent-year mean
LY_idio = LY.copy()
for c in CJ.dropna().unique():
    cols = CJ.index[CJ == c]
    LY_idio[cols] = LY[cols].sub(LY[cols].mean(axis=1), axis=0)
# I3 shift: partner income net of its own linear trend
yr = LY.index.values.astype(float)
LY_cyc = LY.copy()
for j in LY.columns:
    m = LY[j].notna().values
    if m.sum() >= 10:
        b = np.polyfit(yr[m], LY[j].values[m], 1)
        LY_cyc[j] = LY[j] - (b[0] * yr + b[1])
    else:
        LY_cyc[j] = np.nan
Jc = P["Jc"]


def build(LYx, name, loco):
    Px = dict(P, LY=LYx.fillna(0.0))
    def w(i, J):
        base = tw(i, J)
        if base is None:
            return None
        if loco:
            base = base * np.array([CJ.get(j) != cont(i) for j in J])
        return base
    zz = shift_share(d, Px, w, name)
    zz[name] = zz[name] / zz.iso_code.map(P["xsh"])
    return zz


for nm, LYx, lo in [("I1", LY_idio, False), ("I2", LY_idio, True), ("I3", LY_cyc, False), ("I4", LY_cyc, True)]:
    d = d.merge(build(LYx, nm, lo), on=["iso_code", "year"], how="left")
d = d.sort_values(["iso_code", "year"])
Y = ["lnPy", "lnEI", "lnCI"]


def iv(s, ins, fe):
    s = s.dropna(subset=[ins, "lny", "cont"] + Y).copy()
    if fe == "contyear":
        s["year"] = s.cy
    return {y: fe_iv(s, y, "lny", [], [ins], two_way=True) for y in Y}


def twfe(s, y, xc, fe2="cy"):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s[fe2])
    Yv, X = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(X, Yv, rcond=None)[0]
    e = Yv - X @ b
    S, G = _clustered(X, e, s.iso_code.values)
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s))}


res = {}
for nm in ["I1", "I2", "I3", "I4"]:
    res[nm] = {"year": iv(d, nm, "year"), "contyear": iv(d, nm, "contyear")}
    d[nm + "_lead5"] = d.groupby("iso_code")[nm].shift(-5)
    s = d.dropna(subset=[nm, nm + "_lead5"])
    res[nm]["lead_test"] = {y: twfe(s, y, [nm, nm + "_lead5"]) for y in Y + ["lny"]}
with open(os.path.join(OUT, "iv4_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
