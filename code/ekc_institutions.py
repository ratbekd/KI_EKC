"""Do institutions explain why richer countries cut emission intensity faster? (v14.13)

Same design as ekc_v1412.py (country and year effects, ln y, (ln y)^2, trend x 1990 log
income, trend x 1990 outcome; 1990-2022; clustered by country). Institutions from V-Dem
(Coppedge et al.), 1988-92 means, standardised, entered as trend x institution:
  democracy     electoral democracy index (v2x_polyarchy)
  rule_of_law   rule of law index (v2x_rule)
  corruption    political corruption index (v2x_corr; higher = more corrupt, sign flipped)
  fiscal        state fiscal capacity (v2stfisccap)
  impartial     rigorous and impartial public administration (v2clrspct)
  civil_society core civil society index (v2xcs_ccsi)
  all           all six
Also with the activation share (Table 10, Panel C) in place of 1990 log income, and the
institutions as time-varying mediators (levels, not interacted).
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
v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
V = {"democracy": "v2x_polyarchy", "rule_of_law": "v2x_rule", "corruption": "v2x_corr", "fiscal": "v2stfisccap",
     "impartial": "v2clrspct", "civil_society": "v2xcs_ccsi"}
v = v[["iso_code", "year"] + list(V.values())].copy()
v["v2x_corr"] = -v["v2x_corr"]                                     # higher = cleaner
d = d.merge(v, on=["iso_code", "year"], how="left")
z = lambda x: (x - x.mean()) / x.std()


def m90(col):
    return d[(d.year >= 1988) & (d.year <= 1992)].groupby("iso_code")[col].mean()


C = pd.DataFrame({"lny90": m90("lny")})
for k, c in V.items():
    C[k] = m90(c)
C["lny90c"] = C.lny90 - C.lny90.mean()
C["sig"] = 1 / (1 + np.exp(-(C.lny90 - 4.555)))
C = C.dropna()
for k in list(V) + ["sig"]:
    C[k + "_z"] = z(C[k])
d = d.join(C[[c for c in C.columns if c.endswith("_z")] + ["lny90c"]], on="iso_code")
for c in ["lny90c", "sig_z"] + [k + "_z" for k in V]:
    d["t_" + c] = d.t * d[c]
for k, c in V.items():
    d["lvl_" + k] = d[c]


def fe_ols(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, Xm = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(Xm, Y, rcond=None)[0]
    e = Y - Xm @ b
    Sg, G = _clustered(Xm, e, s.iso_code.values)
    A = np.linalg.pinv(Xm.T @ Xm)
    Vb = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(Vb[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique()), "ssr": float(e @ e)}


res = {"countries": int(len(C)), "corr_with_lny90": C[["lny90"] + list(V)].corr().lny90.round(3).to_dict()}
CH = {k: ["t_" + k + "_z"] for k in V}
CH["all"] = sum(CH.values(), [])
for ycol in ["lnPy", "lnCI", "lnEI"]:
    d[ycol + "90"] = d.iso_code.map(m90(ycol))
    s = d[(d.year >= 1990) & d.lny90c.notna()].copy()
    s["t_rev"] = s.t * (s[ycol + "90"] - s[ycol + "90"].mean())
    base = ["lny", "lny2", "t_lny90c", "t_rev"]
    out = {"base": fe_ols(s, ycol, base)}
    for k, xc in CH.items():
        out[k] = fe_ols(s, ycol, base + xc)
    out["sigma_all"] = fe_ols(s, ycol, ["lny", "lny2", "t_sig_z", "t_rev"] + CH["all"])
    out["sigma_fiscal"] = fe_ols(s, ycol, ["lny", "lny2", "t_sig_z", "t_rev", "t_fiscal_z"])
    out["sigma_base"] = fe_ols(s, ycol, ["lny", "lny2", "t_sig_z", "t_rev"])
    out["mediators"] = fe_ols(s, ycol, base + ["lvl_" + k for k in V])
    res[ycol] = out
with open(os.path.join(OUT, "institutions_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
