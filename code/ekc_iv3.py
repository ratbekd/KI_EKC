"""Search for a stronger income instrument (v14.6 exploration).

Candidates, all with fixed pre-sample weights:
  T0  z_trade (v14.2): xsh_i * sum_j s_ij ln y_jt, IMTS 1965-74 shares
  T1  unscaled: sum_j s_ij ln y_jt (no export-share scaling)
  T2  z_trade plus its first and second lags (three instruments)
  T3  z_trade on 5-year averages
  T4  partners' income growth instead of level: xsh_i * sum_j s_ij (ln y_jt - ln y_j,1970)
      with country effects only, i.e. T0 without the trend control
  O1  oil price shock: pre-sample (1965-74) net oil imports as a share of primary
      energy x log real crude oil price (Pink Sheet). Exclusion is doubtful: oil prices
      change energy use and fuel mix directly.
  O2  T0 + O1 (over-identified; Hansen J)
Specifications: country effects + trend (as in Table 6) and country + year effects.
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_ivtools import fe_iv, partners, shift_share, imts_weights

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
P = partners(DATA)
tw, _ = imts_weights(os.path.join(DATA, "imts_annual_bilateral.csv.gz"))
d = d.merge(shift_share(d, P, tw, "z_trade"), on=["iso_code", "year"], how="left")
xsh = P["xsh"]
d["z_unscaled"] = d.z_trade / d.iso_code.map(xsh)
d = d.sort_values(["iso_code", "year"])
g = d.groupby("iso_code").z_trade
d["z_l1"], d["z_l2"] = g.shift(1), g.shift(2)

# oil
px = pd.read_excel(os.path.join(DATA, "CMO-Historical-Data-Annual.xlsx"), sheet_name="Annual Prices (Real)", header=None)
oil = pd.DataFrame({"year": pd.to_numeric(px.iloc[8:, 0], errors="coerce"),
                    "oil": pd.to_numeric(px.iloc[8:, 1], errors="coerce")}).dropna()
oil["year"] = oil.year.astype(int)
oil["lnoil"] = np.log(oil.oil)
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"),
                 usecols=["iso_code", "year", "oil_consumption", "oil_production", "primary_energy_consumption"])
en = en[en.iso_code.notna() & (en.year >= 1965) & (en.year <= 1974)]
en["ni"] = (en.oil_consumption - en.oil_production.fillna(0)) / en.primary_energy_consumption
ni = en.dropna(subset=["ni"]).groupby("iso_code").ni.mean()
d = d.merge(oil[["year", "lnoil"]], on="year", how="left")
d["z_oil"] = d.iso_code.map(ni) * d.lnoil
res = {"net_oil_import_countries": int(ni.size)}

Y = ["lnPy", "lnEI", "lnCI"]


def run(s, instr, two_way):
    exog = [] if two_way else ["t"]
    s = s.dropna(subset=instr + ["lny"] + Y)
    return {y: fe_iv(s, y, "lny", exog, instr, two_way=two_way) for y in Y}


specs = {"T0": ["z_trade"], "T1": ["z_unscaled"], "T2": ["z_trade", "z_l1", "z_l2"],
         "O1": ["z_oil"], "O2": ["z_trade", "z_oil"]}
for lab, two in [("trend", False), ("twoway", True)]:
    res[lab] = {k: run(d, v, two) for k, v in specs.items()}

# T3: five-year averages
a = d.dropna(subset=["z_trade"]).copy()
a["per"] = (a.year // 5) * 5
a = a.groupby(["iso_code", "per"])[["lny", "z_trade", "z_oil", "t"] + Y].mean().reset_index().rename(columns={"per": "year"})
res["T3_trend"] = run(a, ["z_trade"], False)
res["T3_twoway"] = run(a, ["z_trade"], True)
# T4: no trend control (country effects only)
s = d.dropna(subset=["z_trade"] + Y)
res["T4_country_fe_only"] = {y: fe_iv(s, y, "lny", [], ["z_trade"], two_way=False) for y in Y}

with open(os.path.join(OUT, "iv3_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

# T1 robustness: partners at least 2,000 or 4,000 km away, and AR sets
from ekc_ivtools import _clustered
from ekc_nls import Within
for km in [2000, 4000]:
    zz = shift_share(d, P, tw, f"zf{km}", km)
    d = d.drop(columns=[f"zf{km}"], errors="ignore").merge(zz, on=["iso_code", "year"], how="left")
    d[f"zu{km}"] = d[f"zf{km}"] / d.iso_code.map(xsh)
    res[f"T1_far{km}_trend"] = run(d, [f"zu{km}"], False)
    res[f"T1_far{km}_twoway"] = run(d, [f"zu{km}"], True)


def ar_set(s, ycol, instr, two_way, grid=np.linspace(-3, 3, 601)):
    s = s.dropna(subset=[instr, "lny", ycol])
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
    return (float(min(keep)), float(max(keep))) if keep else None


res["T1_AR_trend"] = {y: ar_set(d, y, "z_unscaled", False) for y in Y}
res["T1_AR_twoway"] = {y: ar_set(d, y, "z_unscaled", True) for y in Y}

# T1 in the structural equation: control function (tau = 1)
from ekc_data import mean_growth
from ekc_nls import fit, delta
from ekc_models import hinge
s = d.dropna(subset=["z_unscaled"] + Y).copy()
W = Within(s.iso_code)
Xf = W(np.column_stack([s.z_unscaled.values, s.t.values]))
v = W(s.lny.values) - Xf @ np.linalg.lstsq(Xf, W(s.lny.values), rcond=None)[0]
lny, t = s.lny.values, s.t.values
gy = mean_growth(s)
for lab, cf in [("nls_no_cf", None), ("nls_cf", v)]:
    if cf is None:
        f, p0 = (lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)), [1.7, np.log(95), 0.025]
    else:
        f, p0 = (lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * cf), [1.7, np.log(95), 0.025, 0.0]
    r = fit(f, s.lnPy.values, p0, W, s.iso_code)
    res["T1_" + lab] = dict(p=r["p"].tolist(), se=np.sqrt(np.diag(r["V"])).tolist(), n=int(len(s)),
                            margin=delta(lambda q: q[0] * (gy + q[2]) - gy, r["p"], r["V"]))

with open(os.path.join(OUT, "iv3_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
