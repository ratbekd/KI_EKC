"""Income instrument and system GMM check for the revised paper (v14.1).

Shift-share instrument: partners' income, weighted by gravity-predicted trade shares
and scaled by each country's pre-sample export share.

    z_it = xsh_i * sum_{j != i} w_ij ln y_jt,   w_ij ~ GDP_j,1970 / dist_ij

xsh_i is the mean export share of GDP over the first ten years with data (PWT 10.01,
csh_x). Partners are the 146 countries with complete income data for 1965-2022, so
the partner set does not change over time. Bilateral trade data could not be
downloaded in this environment, so gravity weights stand in for actual export shares.
A robustness version drops partners within 2,000 km, which removes most spatially
correlated shocks.

Outputs: first stage, FE-OLS vs FE-2SLS elasticities, a control-function version of
the structural emission-intensity equation, and a system GMM check on 5-year averages.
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
os.makedirs(OUT, exist_ok=True)

d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))

# ---------------------------------------------------------------- partners
raw = pd.read_csv(os.path.join(DATA, "owid-co2-data.csv"))
raw = raw[raw.iso_code.notna() & ~raw.iso_code.astype(str).str.startswith("OWID")]
raw = raw[(raw.year >= 1965) & (raw.year <= 2022)].dropna(subset=["gdp", "population"])
full = raw.groupby("iso_code").year.count()
partners = full[full == 58].index
pr = raw[raw.iso_code.isin(partners)].copy()
pr["lny"] = np.log(pr.gdp / pr.population / 1000)
LY = pr.pivot(index="year", columns="iso_code", values="lny")          # T x J
gdp70 = pr[pr.year == 1970].set_index("iso_code").gdp

# coordinates (ISO2 in the file -> ISO3)
cc = pd.read_csv(os.path.join(DATA, "countries.csv"), keep_default_na=False)
def iso3(a2):
    c = pycountry.countries.get(alpha_2=a2)
    return c.alpha_3 if c else None
cc["iso3"] = cc.country.map(iso3)
cc = cc[(cc.latitude != "") & cc.iso3.notna()].set_index("iso3")[["latitude", "longitude"]].astype(float)

def dist_km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, [a[0], a[1], b[0], b[1]])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))

# pre-sample export share (PWT)
pwt = pd.read_csv(os.path.join(DATA, "pwt1001.csv"))
pwt = pwt.dropna(subset=["csh_x"]).sort_values("year")
xsh = pwt[pwt.year >= 1960].groupby("isocode").head(10).groupby("isocode").csh_x.mean()

Jc = [j for j in LY.columns if j in cc.index and j in gdp70.index]

def instrument(min_km=0.0):
    rows = []
    for i in d.iso_code.unique():
        if i not in cc.index or i not in xsh.index:
            continue
        w = {}
        for j in Jc:
            if j == i:
                continue
            dk = dist_km(cc.loc[i].values, cc.loc[j].values)
            if dk < max(min_km, 1.0):
                continue
            w[j] = gdp70[j] / dk
        ws = pd.Series(w)
        ws = ws / ws.sum()
        s = LY[ws.index] @ ws.values
        rows.append(pd.DataFrame({"iso_code": i, "year": LY.index, "pinc": s.values,
                                  "z": xsh[i] * s.values}))
    return pd.concat(rows)

Z0 = instrument(0.0)
Z2 = instrument(2000.0).rename(columns={"pinc": "pinc2", "z": "z2"})
d = d.merge(Z0, on=["iso_code", "year"], how="left").merge(Z2, on=["iso_code", "year"], how="left")
s = d.dropna(subset=["z", "z2"]).copy()
res = {"n": len(s), "countries": int(s.iso_code.nunique()), "partners": len(Jc)}


# ------------------------------------------------------- linear FE-OLS / FE-2SLS
def clustered(X, e, cl):
    _, ci = np.unique(cl, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, k] * e, G) for k in range(X.shape[1])])
    return S, G


def fe_iv(s, ycol, endog, exog, instr, two_way=False):
    """2SLS with absorbed country (and optionally year) effects; clustered by country."""
    W = Within(s.iso_code, s.year) if two_way else Within(s.iso_code)
    y = W(s[ycol].values)
    X = W(s[[endog] + exog].values.astype(float))
    Zm = W(s[instr + exog].values.astype(float))
    PZ = Zm @ np.linalg.pinv(Zm.T @ Zm) @ Zm.T @ X
    b = np.linalg.lstsq(PZ, y, rcond=None)[0]
    e = y - X @ b
    S, G = clustered(PZ, e, s.iso_code.values)
    A = np.linalg.pinv(PZ.T @ PZ)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    # OLS
    bo = np.linalg.lstsq(X, y, rcond=None)[0]
    eo = y - X @ bo
    So, _ = clustered(X, eo, s.iso_code.values)
    Ao = np.linalg.pinv(X.T @ X)
    Vo = Ao @ (So.T @ So) @ Ao * G / (G - 1)
    # first stage, cluster-robust Wald F on excluded instruments
    x1 = X[:, 0]
    pf = np.linalg.lstsq(Zm, x1, rcond=None)[0]
    u = x1 - Zm @ pf
    Sf, _ = clustered(Zm, u, s.iso_code.values)
    Af = np.linalg.pinv(Zm.T @ Zm)
    Vf = Af @ (Sf.T @ Sf) @ Af * G / (G - 1)
    k = len(instr)
    bf, Vff = pf[:k], Vf[:k, :k]
    F = float(bf @ np.linalg.solve(Vff, bf) / k)
    return dict(iv=(b[0], np.sqrt(V[0, 0])), ols=(bo[0], np.sqrt(Vo[0, 0])),
                first=[(float(bf[q]), float(np.sqrt(Vff[q, q]))) for q in range(k)], F=F)

s["lnPy_"] = s.lnPy
lin = {}
for spec, instr in [("gravity", ["z"]), ("gravity_far", ["z2"])]:
    lin[spec] = {}
    for ycol in ["lnPy", "lnEI", "lnCI"]:
        lin[spec][ycol] = fe_iv(s, ycol, "lny", ["t"], instr)
res["linear_trend"] = lin


def ar_set(s, ycol, instr="z", grid=np.linspace(-6, 3, 901)):
    """Anderson-Rubin 95% set for the income coefficient (robust to weak instruments)."""
    W = Within(s.iso_code)
    y, x = W(s[ycol].values), W(s.lny.values)
    Zm = W(s[[instr, "t"]].values.astype(float))
    keep = []
    for b in grid:
        u = y - b * x
        c = np.linalg.lstsq(Zm, u, rcond=None)[0]
        e = u - Zm @ c
        S, G = clustered(Zm, e, s.iso_code.values)
        A = np.linalg.pinv(Zm.T @ Zm)
        V = A @ (S.T @ S) @ A * G / (G - 1)
        if (c[0] ** 2 / V[0, 0]) < 3.841:
            keep.append(b)
    return (min(keep), max(keep)) if keep else None

res["anderson_rubin"] = {ycol: ar_set(s, ycol) for ycol in ["lnPy", "lnEI", "lnCI"]}
res["linear_twoway"] = {ycol: fe_iv(s, ycol, "lny", [], ["z"], two_way=True) for ycol in ["lnPy", "lnEI", "lnCI"]}

# --------------------------------------- control function in the structural equation
W = Within(s.iso_code)
Xf = W(np.column_stack([s.z.values, s.t.values]))
v = W(s.lny.values) - Xf @ np.linalg.lstsq(Xf, W(s.lny.values), rcond=None)[0]
lny, t = s.lny.values, s.t.values
gy = mean_growth(s)
for lab, cf in [("nls_no_cf", None), ("nls_cf", v)]:
    if cf is None:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)
        p0 = [1.7, np.log(95), 0.025]
    else:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0) + p[3] * cf
        p0 = [1.7, np.log(95), 0.025, 0.0]
    r = fit(f, s.lnPy.values, p0, W, s.iso_code)
    p, V = r["p"], r["V"]
    res[lab] = dict(p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(),
                    margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))
# note: control-function standard errors ignore first-stage estimation error

# ---------------------------------------------------- system GMM, 5-year averages
from ekc_sysgmm import sysgmm
g = s.copy()
g["per"] = (g.year // 5) * 5
a = g.groupby(["iso_code", "per"])[["lnPy", "lny", "lnEI", "lnCI"]].mean().reset_index()
res["sysgmm"] = {ycol: sysgmm(a, ycol, "lny") for ycol in ["lnPy", "lnEI", "lnCI"]}

with open(os.path.join(OUT, "iv_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
