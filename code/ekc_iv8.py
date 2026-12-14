"""Partners'-income instrument with main-trade-partner-by-year effects (v14.14 exploration).

Each country's main partner is its largest export destination in 1965-74 (IMTS weights, as in
Table 11). Countries whose main partner is shared by fewer than three countries are pooled
in an 'other' group. Group-year fixed effects absorb shocks common to countries with the same
main partner (for example, all countries that exported mainly to the United States), in place of
continent-year effects. Instrument: unscaled partners' income (ekc_iv3.py, T1).
Also: leave-main-partner-out instrument (drops the main partner from the weights).
Tests: 2SLS first stage, elasticities, AR sets (grid), and the five-year lead placebo.
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_nls import Within
from ekc_ivtools import fe_iv, partners, shift_share, imts_weights, _clustered

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["lnP_"] = d.lnP
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
Jc = list(P["Jc"])
main = {}
for i in d.iso_code.unique():
    w = tw(i, Jc)
    if w is None:
        continue
    w = np.where(np.array(Jc) == i, 0.0, w)
    if w.sum() > 0:
        main[i] = Jc[int(np.argmax(w))]
main = pd.Series(main)
cnt = main.value_counts()
grp = main.where(main.map(cnt) >= 3, "other")
d["mp"] = d.iso_code.map(grp)
d["mpy"] = d.mp.astype(str) + "_" + d.year.astype(str)
d = d.merge(shift_share(d, P, tw, "z_trade"), on=["iso_code", "year"], how="left")
d["zu"] = d.z_trade / d.iso_code.map(P["xsh"])


def w_lmo(i, J):
    b = tw(i, J)
    if b is None or i not in main.index:
        return None
    return b * (np.array(J) != main[i])


zz = shift_share(d, P, w_lmo, "z_lmo")
d = d.merge(zz, on=["iso_code", "year"], how="left")
d["zu_lmo"] = d.z_lmo / d.iso_code.map(P["xsh"])
d = d.sort_values(["iso_code", "year"])
Y = ["lnP_", "lnPy", "lnEI", "lnCI"]


def iv(s, ins, fe):
    s = s.dropna(subset=[ins, "lny", "mp"] + Y).copy()
    if fe == "mpyear":
        s["year"] = s.mpy
    return {y: fe_iv(s, y, "lny", [], [ins], two_way=True) for y in Y}


def twfe(s, y, xc, fe2):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s[fe2])
    Yv, Xm = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(Xm, Yv, rcond=None)[0]
    e = Yv - Xm @ b
    Sg, G = _clustered(Xm, e, s.iso_code.values)
    A = np.linalg.pinv(Xm.T @ Xm)
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)}


def ar_set(s, ycol, ins, fe2, grid=np.linspace(-6, 4, 1001)):
    s = s.dropna(subset=[ins, "lny", ycol, "mp"])
    W = Within(s.iso_code, s[fe2])
    y, xx, Zm = W(s[ycol].values), W(s.lny.values), W(s[[ins]].values.astype(float))
    keep = []
    for bb in grid:
        u = y - bb * xx
        c = np.linalg.lstsq(Zm, u, rcond=None)[0]
        e = u - Zm @ c
        Sg, G = _clustered(Zm, e, s.iso_code.values)
        A = np.linalg.pinv(Zm.T @ Zm)
        V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
        if c[0] ** 2 / V[0, 0] < 3.841:
            keep.append(bb)
    if not keep:
        return None
    return [float(min(keep)), float(max(keep)), len(keep) == len(grid)]


res = {"groups": {str(k): int(v) for k, v in grp.value_counts().items()}}
for ins in ["zu", "zu_lmo"]:
    for fe, fe2 in [("year", "year"), ("mpyear", "mpy")]:
        res[f"{ins}_{fe}"] = iv(d, ins, fe)
        res[f"{ins}_{fe}_AR"] = {y: ar_set(d, y, ins, fe2) for y in Y}
    d[ins + "_lead5"] = d.groupby("iso_code")[ins].shift(-5)
    s = d.dropna(subset=[ins, ins + "_lead5", "mp"])
    for fe2 in ["year", "mpy"]:
        res[f"{ins}_lead_{fe2}"] = {y: twfe(s, y, [ins, ins + "_lead5"], fe2) for y in Y + ["lny"]}
# trend specification for the leave-main-partner-out instrument
s = d.dropna(subset=["zu_lmo", "lny"] + Y)
res["zu_lmo_trend"] = {y: fe_iv(s, y, "lny", ["t"], ["zu_lmo"]) for y in Y}
# control-function margin with the leave-main-partner-out first stage (country effects, trend)
from ekc_data import mean_growth
from ekc_nls import fit, delta
from ekc_models import hinge
s = d.dropna(subset=["zu_lmo", "lnPy"]).copy()
W = Within(s.iso_code)
Xf = W(np.column_stack([s.zu_lmo.values, s.t.values]))
v = W(s.lny.values) - Xf @ np.linalg.lstsq(Xf, W(s.lny.values), rcond=None)[0]
lny, t = s.lny.values, s.t.values
gy = mean_growth(s)
r = fit(lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * v, s.lnPy.values, [1.7, np.log(95), 0.025, 0.0], W, s.iso_code)
res["zu_lmo_cf"] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), n=int(r["n"]),
                        margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))
with open(os.path.join(OUT, "iv8_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
