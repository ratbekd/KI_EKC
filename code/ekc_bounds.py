"""Non-instrument routes for the within-country income effect (v14.13 exploration).

A. Oster (2019) coefficient stability for the within OLS elasticity of ln P (and ln(P/y),
   ln EI, ln CI) with respect to ln y. Restricted: country effects. Full: country and year
   effects, or country and continent-year effects. R-squared is within-country.
   delta(beta=0) = beta_f (R_f - R_r) / ((beta_r - beta_f)(R_max - R_f)), R_max = min(1.3 R_f, 1);
   beta*(delta = 1) = beta_f - (beta_r - beta_f)(R_max - R_f)/(R_f - R_r).
B. Plausibly exogenous instrument (Conley, Hansen and Rossi 2012, union of confidence intervals):
   partners'-income instrument of Table 11 (unscaled, IMTS 1965-74 weights), country effects and
   trend, or country and year effects. A direct effect gamma of the instrument on the outcome
   gives beta(gamma) = (rho - gamma)/pi; the UCI is the union of 95% intervals over
   |gamma| <= k |rho|, k = 0.25, 0.5, 1.
C. Lewbel (2012) heteroskedasticity-based instruments: (Z - mean Z) x first-stage residual,
   Z = (t, t^2); country effects and trend. Reported as a robustness check only.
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


def cont(iso3):
    try:
        return pcc.country_alpha2_to_continent_code(pycountry.countries.get(alpha_3=iso3).alpha_2)
    except Exception:
        return {"TLS": "AS", "SXM": "NA", "CUW": "NA", "KOS": "EU"}.get(iso3)


d["cont"] = d.iso_code.map(cont)
d["cy"] = d.cont.astype(str) + "_" + d.year.astype(str)
Y = ["lnP", "lnPy", "lnEI", "lnCI"]
res = {"oster": {}, "conley": {}, "lewbel": {}}


def within_fit(s, y, fe2):
    W = Within(s.iso_code) if fe2 is None else Within(s.iso_code, s[fe2])
    Wc = Within(s.iso_code)
    yc = Wc(s[y].values)
    tss = float(((yc - yc.mean()) ** 2).sum())
    Yv, X = W(s[y].values), W(s[["lny"]].values.astype(float))
    b = float(np.linalg.lstsq(X, Yv, rcond=None)[0][0])
    e = Yv - X[:, 0] * b
    return b, 1 - float(e @ e) / tss


s = d.dropna(subset=Y + ["lny", "cont"])
for y in Y:
    br, Rr = within_fit(s, y, None)
    out = {"restricted": (br, Rr)}
    for lab, fe2 in [("year", "year"), ("contyear", "cy")]:
        bf, Rf = within_fit(s, y, fe2)
        Rm = min(1.3 * Rf, 1.0)
        dl = bf * (Rf - Rr) / ((br - bf) * (Rm - Rf)) if (br != bf and Rm > Rf) else float("nan")
        bstar = bf - (br - bf) * (Rm - Rf) / (Rf - Rr) if Rf != Rr else float("nan")
        out[lab] = {"beta": bf, "R2": Rf, "Rmax": Rm, "delta_for_zero": dl, "beta_star_delta1": bstar}
    res["oster"][y] = out

# B. Conley UCI with the partners'-income instrument
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
d = d.merge(shift_share(d, P, tw, "z_trade"), on=["iso_code", "year"], how="left")
d["zu"] = d.z_trade / d.iso_code.map(P["xsh"])


def reduced_and_first(s, y, exog, two_way):
    W = Within(s.iso_code, s.year) if two_way else Within(s.iso_code)
    cl = s.iso_code.values
    Z = W(s[["zu"] + exog].values.astype(float))
    out = {}
    for v in [y, "lny"]:
        b = np.linalg.lstsq(Z, W(s[v].values), rcond=None)[0]
        e = W(s[v].values) - Z @ b
        Sg, G = _clustered(Z, e, cl)
        A = np.linalg.pinv(Z.T @ Z)
        V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
        out[v] = (float(b[0]), float(np.sqrt(V[0, 0])))
    return out[y], out["lny"]


for lab, exog, tw2 in [("trend", ["t"], False), ("year", [], True)]:
    s = d.dropna(subset=["zu", "lny"] + Y)
    res["conley"][lab] = {}
    for y in ["lnP", "lnPy"]:
        r = fe_iv(s, y, "lny", exog, ["zu"], two_way=tw2)
        (rho, rse), (pi, pse) = reduced_and_first(s, y, exog, tw2)
        b, bse = r["iv"]
        o = {"iv": r["iv"], "ols": r["ols"], "F": r["F"], "rho": (rho, rse), "pi": (pi, pse)}
        for k in [0.25, 0.5, 1.0]:
            lo, hi = [], []
            for g in np.linspace(-k * abs(rho), k * abs(rho), 41):
                bg = (rho - g) / pi
                lo.append(bg - 1.96 * bse)
                hi.append(bg + 1.96 * bse)
            o[f"UCI_k{k}"] = (float(min(lo)), float(max(hi)))
        o["gamma_to_ols_share_of_rho"] = float((rho - pi * r["ols"][0]) / rho) if rho else None
        res["conley"][lab][y] = o

# C. Lewbel
s = d.dropna(subset=["lny"] + Y).copy()
W = Within(s.iso_code)
Xe = W(s[["t"]].values.astype(float))
ly = W(s.lny.values)
e1 = ly - Xe @ np.linalg.lstsq(Xe, ly, rcond=None)[0]
for j, zc in enumerate([s.t.values, s.t.values ** 2]):
    s[f"lw{j}"] = (zc - zc.mean()) * e1
# heteroskedasticity check: e1^2 on (t, t^2)
H = np.column_stack([np.ones(len(s)), s.t.values, s.t.values ** 2])
bh = np.linalg.lstsq(H, e1 ** 2, rcond=None)[0]
eh = e1 ** 2 - H @ bh
Sg, G = _clustered(H, eh, s.iso_code.values)
A = np.linalg.pinv(H.T @ H)
Vh = A @ (Sg.T @ Sg) @ A * G / (G - 1)
res["lewbel"]["hetero_wald"] = float(bh[1:] @ np.linalg.solve(Vh[1:, 1:], bh[1:]) / 2)
res["lewbel"]["iv"] = {y: fe_iv(s, y, "lny", ["t"], ["lw0", "lw1"]) for y in Y}
with open(os.path.join(OUT, "bounds_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
