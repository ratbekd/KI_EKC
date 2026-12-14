"""Why does emission intensity fall faster in richer countries? (v14.12)

Baseline (Table 9, Panel B): ln X_it on ln y, (ln y)^2, t x ln y_i,1990 (centred) and
t x ln X_i,1990 (mean reversion), country and year effects, 1990-2022, clustered by country.
Channels, each entered as t x (predetermined 1990 characteristic), on a common sample, to see
how much of the income gradient they absorb:
  coal      coal share of primary energy, 1988-92
  fossil    fossil-electricity exposure (Table 4)
  industry  energy-intensive goods in exports, 1988-92 (Atlas SITC: 25, 51, 52, 56, 64, 66, 67, 68)
  fuelx     fuels (SITC 3) in exports, 1988-92
  policy    ln(1 + IEA measures in force in 2000)
  all       all of the above together
Mediators (time-varying, post-treatment, shown for decomposition only):
  coal, gas, nuclear + hydro and wind + solar shares of primary energy; ln(1 + measures in force).
Model check: the model implies a decline proportional to sigma((ln y - m_t)/tau), so the
regressor t x sigma(ln y_i,1990 - m_1990) (tau = 1, m from Table 1) should fit at least as
well as t x ln y_i,1990.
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
sh = ["coal_share_energy", "gas_share_energy", "nuclear_share_energy", "hydro_share_energy",
      "solar_share_energy", "wind_share_energy"]
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"), usecols=["iso_code", "year"] + sh)
d = d.merge(en, on=["iso_code", "year"], how="left")
d["nh_share"] = d.nuclear_share_energy.fillna(0) + d.hydro_share_energy.fillna(0)
d["ws_share"] = d.solar_share_energy.fillna(0) + d.wind_share_energy.fillna(0)
for c in ["nh_share", "ws_share"]:
    d.loc[d.coal_share_energy.isna(), c] = np.nan


def m90(col, data=d):
    return data[(data.year >= 1988) & (data.year <= 1992)].groupby("iso_code")[col].mean()


z = lambda v: (v - v.mean()) / v.std()
C = pd.DataFrame({"lny90": m90("lny"), "coal90": m90("coal_share_energy")})
C["fossil"] = d.drop_duplicates("iso_code").set_index("iso_code").x_fe
# Atlas export mix
X = pd.read_csv(os.path.join(DATA, "sitc4_exports.csv.gz"), dtype={"p": str})
X = X[(X.year >= 1988) & (X.year <= 1992)]
tot = X.groupby("iso").x.sum()
C["industry"] = X[X.p.str.startswith(("25", "51", "52", "56", "64", "66", "67", "68"))].groupby("iso").x.sum() / tot
C["fuelx"] = X[X.p.str.startswith("3")].groupby("iso").x.sum().reindex(tot.index).fillna(0) / tot
# IEA policies in force in 2000 (as in ekc_policy.py)
p = pd.read_csv(os.path.join(DATA, "iea_pams_derived.csv.gz"))   # national, not announced; flags from ekc_pams_prep.py
p["iso"] = p.countries.map(lambda v: [c["iso3"] for c in json.loads(v)] if isinstance(v, str) else [])
p = p.explode("iso").dropna(subset=["iso"])
p["end"] = p.yearEnded.fillna(9999)
C["policy"] = np.log1p(p[(p.year <= 2000) & (p.end >= 2000)].groupby("iso").size()).reindex(C.index).fillna(0)
yrs = np.arange(1965, 2023)
cnt = {}
for iso, g in p.groupby("iso"):
    act = (g.year.values[:, None] <= yrs) & (g.end.values[:, None] >= yrs)
    cnt[iso] = act.sum(0)
S = pd.DataFrame([(i, y, n) for i, v in cnt.items() for y, n in zip(yrs, v)], columns=["iso_code", "year", "npol"])
d = d.merge(S, on=["iso_code", "year"], how="left")
d["pol"] = np.log1p(d.npol.fillna(0))

C["lny90c"] = C.lny90 - C.lny90.mean()
# model regressor: sigma(ln y_1990 - m_1990), tau = 1, m_1990 = 4.555 (Table 1, tau = 1)
C["sig"] = 1 / (1 + np.exp(-(C.lny90 - 4.555)))
for c in ["coal90", "fossil", "industry", "fuelx", "policy", "sig"]:
    C[c + "_z"] = z(C[c])
d = d.join(C, on="iso_code")
for c in ["lny90c", "coal90_z", "fossil_z", "industry_z", "fuelx_z", "policy_z", "sig_z"]:
    d["t_" + c] = d.t * d[c]
s0 = d[d.year >= 1990].copy()


def fe_ols(s, y, xc):
    s = s.dropna(subset=[y] + xc)
    W = Within(s.iso_code, s.year)
    Y, Xm = W(s[y].values), W(s[xc].values.astype(float))
    b = np.linalg.lstsq(Xm, Y, rcond=None)[0]
    e = Y - Xm @ b
    Sg, G = _clustered(Xm, e, s.iso_code.values)
    A = np.linalg.pinv(Xm.T @ Xm)
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return {c: (float(b[k]), float(np.sqrt(V[k, k]))) for k, c in enumerate(xc)} | {"n": int(len(s)), "N": int(s.iso_code.nunique()), "ssr": float(e @ e)}


CH = {"coal": ["t_coal90_z"], "fossil": ["t_fossil_z"], "industry": ["t_industry_z"], "fuelx": ["t_fuelx_z"],
      "policy": ["t_policy_z"]}
CH["all"] = sum(CH.values(), [])
MED = {"fuel_mix": ["coal_share_energy", "gas_share_energy", "nh_share", "ws_share"], "policy_stock": ["pol"]}
res = {"corr_with_lny90": C[["lny90", "coal90", "fossil", "industry", "fuelx", "policy", "sig"]].corr().lny90.round(3).to_dict()}
for ycol in ["lnPy", "lnCI", "lnEI"]:
    m = ycol + "90"
    d[m] = d.iso_code.map(m90(ycol))
    s0 = d[d.year >= 1990].copy()
    s0["t_rev"] = s0.t * (s0[m] - s0[m].mean())
    base = ["lny", "lny2", "t_lny90c", "t_rev"]
    out = {}
    # each predetermined channel on its own common sample, plus all on the all-sample
    for k, v in CH.items():
        ss = s0.dropna(subset=v)
        out[k] = {"without": fe_ols(ss, ycol, base), "with": fe_ols(ss, ycol, base + v)}
    for k, v in MED.items():
        ss = s0.dropna(subset=v)
        out["med_" + k] = {"without": fe_ols(ss, ycol, base), "with": fe_ols(ss, ycol, base + v)}
    ss = s0.dropna(subset=["t_sig_z"])
    out["model_sigma"] = {"linear": fe_ols(ss, ycol, ["lny", "lny2", "t_lny90c", "t_rev"]),
                          "sigma": fe_ols(ss, ycol, ["lny", "lny2", "t_sig_z", "t_rev"]),
                          "both": fe_ols(ss, ycol, ["lny", "lny2", "t_lny90c", "t_sig_z", "t_rev"])}
    res[ycol] = out
with open(os.path.join(OUT, "v1412_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
