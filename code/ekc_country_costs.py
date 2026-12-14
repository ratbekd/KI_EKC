"""Country-level clean-power costs from IRENA (2024), Renewable Power Generation Costs
in 2023, data file (v14.3).

Series (2023 USD/kWh, weighted-average LCOE of new projects by country and year):
  onshore wind: Fig 2.12 (15 main markets, 1984-2023) and Fig 2.13 (other markets, 1994-2023)
  utility-scale solar PV: Fig 3.11 (2010-2023)
Gaps inside a country's observed range are filled by log-linear interpolation; no
extrapolation.

Estimates (CO2 sample ends 2022):
  1. Own-country cost, country and year effects, ln y and (ln y)^2:
        ln I_it = a_i + b_t + beta ln LCOE_it + controls
     Year effects absorb the world cost path, so beta uses only country deviations
     from it. Own costs fall faster where deployment is larger, so beta is a
     conditional association, not a causal effect.
  2. The same with the cost interacted with pre-2000 fossil electricity exposure.
  4. Channel check (national deployment, OWID energy data): does exposure x world
     deployment raise own wind and solar generation, and which primary-energy shares
     move with it?
  3. Structural emission-intensity equation (tau = 1, country effects) on the
     countries with wind costs, with the activation location moving with own wind
     LCOE instead of a trend.
"""
import sys, os, json
import numpy as np
import pandas as pd
import pycountry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
XL = os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx")
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))

FIX = {"Republic of Korea": "KOR", "Republic of South Korea": "KOR", "Russian Federation": "RUS",
       "Viet Nam": "VNM", "Turkey": "TUR", "Türkiye": "TUR", "Iran": "IRN"}


def iso(name):
    name = str(name).strip()
    if name in FIX:
        return FIX[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        return pycountry.countries.search_fuzzy(name)[0].alpha_3


def country_block(sheet):
    """Rows of (country, year columns) under the first header row that holds years."""
    x = pd.read_excel(XL, sheet_name=sheet, header=None)
    for r in range(len(x)):
        yrs = pd.to_numeric(x.iloc[r], errors="coerce")
        if (yrs.between(1980, 2030)).sum() >= 5:
            break
    ycols = [c for c in x.columns if 1980 <= (pd.to_numeric(x.iloc[r, c], errors="coerce") or 0) <= 2030]
    namecol = max(c for c in x.columns if c < ycols[0] and x.iloc[r + 1:, c].map(lambda v: isinstance(v, str)).any())
    rows = []
    for rr in range(r + 1, len(x)):
        nm = x.iloc[rr, namecol]
        if not isinstance(nm, str):
            if rows:
                break
            continue
        for c in ycols:
            v = pd.to_numeric(x.iloc[rr, c], errors="coerce")
            if pd.notna(v) and v > 0:
                rows.append((iso(nm), int(x.iloc[r, c]), float(v)))
    return pd.DataFrame(rows, columns=["iso_code", "year", "lcoe"])


def fill(df):
    out = []
    for i, g in df.groupby("iso_code"):
        g = g.groupby("year").lcoe.mean()
        yrs = np.arange(g.index.min(), g.index.max() + 1)
        out.append(pd.DataFrame({"iso_code": i, "year": yrs,
                                 "ln_lcoe": np.interp(yrs, g.index, np.log(g.values)),
                                 "observed": np.isin(yrs, g.index)}))
    return pd.concat(out)


wind_raw = pd.concat([country_block("Fig 2.12"), country_block("Fig 2.13")])
pv_raw = country_block("Fig. 3.11")
wind, pv = fill(wind_raw), fill(pv_raw)
res = {"wind_countries": sorted(wind.iso_code.unique().tolist()), "pv_countries": sorted(pv.iso_code.unique().tolist()),
       "wind_obs": int(len(wind_raw)), "pv_obs": int(len(pv_raw))}


def twfe(s, ycol, xcols):
    W = Within(s.iso_code, s.year)
    Y, X = W(s[ycol].values), W(s[xcols].values.astype(float))
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    _, ci = np.unique(s.iso_code.values, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, q] * e, G) for q in range(X.shape[1])])
    A = np.linalg.pinv(X.T @ X)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return [(float(b[q]), float(np.sqrt(V[q, q]))) for q in range(len(xcols))]


d["lny2"] = d.lny ** 2
xm, xs = d.x_fe.mean(), d.x_fe.std()
for tech, C in [("wind", wind), ("pv", pv)]:
    s = d.merge(C, on=["iso_code", "year"], how="inner").dropna(subset=["lnCI", "lnEI", "lnPy"])
    s = s[s.year <= 2022]
    out = {"n": int(len(s)), "countries": int(s.iso_code.nunique()),
           "years": [int(s.year.min()), int(s.year.max())]}
    out["own"] = {y: twfe(s, y, ["ln_lcoe", "lny", "lny2"])[0] for y in ["lnCI", "lnEI", "lnPy"]}
    so = s[s.observed]
    out["own_observed_only"] = {y: twfe(so, y, ["ln_lcoe", "lny", "lny2"])[0] for y in ["lnCI", "lnEI", "lnPy"]}
    out["n_observed"] = int(len(so))
    e = s.dropna(subset=["x_fe"]).copy()
    e["x_lcoe"] = (e.x_fe - xm) / xs * e.ln_lcoe
    out["exposure"] = {y: twfe(e, y, ["ln_lcoe", "x_lcoe", "lny", "lny2"])[:2] for y in ["lnCI", "lnEI"]}
    out["exposure_n"] = [int(len(e)), int(e.iso_code.nunique())]
    res[tech] = out

# structural equation, wind countries, location moves with own wind LCOE
s = d.merge(wind, on=["iso_code", "year"], how="inner").dropna(subset=["lnPy"])
s = s[(s.year >= 1990) & (s.year <= 2022)].copy()
s["dl"] = s.ln_lcoe - s.ln_lcoe.mean()
gy = mean_growth(s)
gl = float(-np.polyfit(s.year, s.ln_lcoe, 1)[0])      # pooled yearly fall in log cost
W = Within(s.iso_code)
lny, t, k = s.lny.values, s.t.values, s.dl.values
st = {"n": int(len(s)), "countries": int(s.iso_code.nunique()), "lcoe_yearly_decline": gl}
for lab, f, p0 in [("trend", lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0), [1.5, np.log(30), 0.02]),
                   ("lcoe", lambda p: hinge(lny, p[1] + p[2] * k, p[0], 1.0), [1.5, np.log(30), 0.1]),
                   ("both", lambda p: hinge(lny, p[1] + p[2] * k - p[3] * t, p[0], 1.0), [1.5, np.log(30), 0.1, 0.0])]:
    r = fit(f, s.lnPy.values, p0, W, s.iso_code)
    p, V = r["p"], r["V"]
    o = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), ssr=float(r["ssr"]))
    if lab == "trend":
        o["margin"] = delta(lambda q: q[0] * (gy + q[2]) - gy, p, V)
    if lab == "lcoe":
        o["margin"] = delta(lambda q: q[0] * (gy + q[2] * gl) - gy, p, V)
    st[lab] = o
res["structural_wind"] = st


# ------------------------------------------------ national deployment as the channel
# Own wind+solar generation as a share of primary energy (OWID energy data, Ember/EI;
# the IRENASTAT export supplied holds only non-renewable generation). Instrument:
# the exposure design's exposure x log world deployment, with exposure x trend,
# ln y, (ln y)^2, country and year effects. The 2SLS coefficient asks whether the
# exposure effect on carbon intensity runs through own wind and solar deployment.
en = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"),
                 usecols=["iso_code", "year", "wind_electricity", "solar_electricity", "primary_energy_consumption"])
en = en[en.iso_code.notna()]
en["ws_share"] = (en.wind_electricity.fillna(0) + en.solar_electricity.fillna(0)) / en.primary_energy_consumption
e = d.merge(en[["iso_code", "year", "ws_share"]], on=["iso_code", "year"], how="left")
e = e[e.x_fe.notna() & e.ws_share.notna()].copy()
e["xz"] = (e.x_fe - e.x_fe.mean()) / e.x_fe.std()
lnK90 = np.log(e.loc[e.year == 1990, "Kws_world"].iloc[0])
e["xK"] = np.where(e.year >= 1990, e.xz * (np.log(e.Kws_world.clip(lower=1e-9)) - lnK90), 0.0)
e["xt"] = e.xz * e.t
e["ws_pp"] = 100 * e.ws_share
from ekc_ivtools import fe_iv
ch = {"n": int(len(e)), "countries": int(e.iso_code.nunique()),
      "mean_ws_pp_2022": float(e[e.year == 2022].ws_pp.mean())}
ch["first_stage"] = twfe(e, "ws_pp", ["xK", "xt", "lny", "lny2"])[0]
for y in ["lnCI", "lnEI"]:
    ch[y] = fe_iv(e, y, "ws_pp", ["xt", "lny", "lny2"], ["xK"], two_way=True)
    ch[y + "_reduced"] = twfe(e, y, ["xK", "xt", "lny", "lny2"])[0]

# which primary-energy shares respond to exposure x world deployment?
SH = ["coal_share_energy", "gas_share_energy", "oil_share_energy", "nuclear_share_energy",
      "hydro_share_energy", "wind_share_energy", "solar_share_energy", "low_carbon_share_energy"]
sh = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"), usecols=["iso_code", "year"] + SH)
es = e.merge(sh, on=["iso_code", "year"], how="left")
ch["shares"] = {}
for c in SH:
    q = es.dropna(subset=[c])
    ch["shares"][c] = twfe(q, c, ["xK", "xt", "lny", "lny2"])[0] + (int(len(q)), int(q.iso_code.nunique()))
res["deployment_channel"] = ch

with open(os.path.join(OUT, "country_cost_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
