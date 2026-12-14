"""v14.60 follow-up: three checks on the empirical weaknesses (results only).

Model (levels, country effects): ln I_it = a_i - Theta*tau*softplus((ln y_it - m_it)/tau).
Fix 1  Cost-shifted thresholds, 1990-2022: m_t = mu + beta*dlnC_t - gamma0*t, where dlnC_t is the
       change since 1990 in a world low-carbon cost index (mean of log IRENA onshore-wind LCOE and
       log solar PV LCOE spliced on module prices before 2010). Specs: trend only (T), cost only (C),
       both (TC), and C and T with a common linear trend outside the activation function (+d), and
       with year effects (YFE). Outcomes ln(P/y), ln CI, ln EI. Country-cluster sandwich SEs.
Fix 2  Current margin M_it = Theta*Lambda(u_it/tau)*(g_y+gamma) - g_y from the 1965-2022 levels
       estimate (tau free) and from long differences (tau = 1, with and without a constant),
       at g_y = 0.022. Delta-method SEs.
Fix 3  Dynamics: in adjacent five-year blocks (1965-69 ... 2015-19), the change in emissions growth
       on the model's predicted change, -Theta*f(u)*(g+gamma)^2*5 + e*dg_y, with block effects.
Writes output/v1460_fixes.json.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import openpyxl
import statsmodels.formula.api as smf
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
GY = 0.022
d0 = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d0 = d0[d0.year >= 1965].reset_index(drop=True)

# ---- world cost index (as ekc_v1445_adoption.py) ----
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [c for c in r if c is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float):
        wind[int(r[0])] = float(r[1])
rows = [[c for c in r if c is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
pv = [r for r in rows if r and r[0] == "Solar photovoltaic"][2][1:]
solar = {2010 + i: float(v) for i, v in enumerate(pv)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv"))
mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010):
    solar[yr] = solar[2010] * mod[yr] / mod[2010]
yrs = sorted(set(wind) & set(solar))
lnC = pd.Series({y: 0.5 * (np.log(wind[y]) + np.log(solar[y])) for y in yrs})
dlnC = lnC - lnC[1990]
res = {"cost_index": {"years": [int(min(yrs)), int(max(yrs))], "dlnC_2022": float(dlnC[2022]),
                      "dlnC_2000": float(dlnC[2000]), "dlnC_2010": float(dlnC[2010])}}


def sp(z):
    return np.logaddexp(0, z)


def lam(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class Panel:
    def __init__(self, s, yv, yfe=False):
        self.s = s.reset_index(drop=True)
        self.g = pd.factorize(self.s.iso_code)[0]; self.cg = np.bincount(self.g)
        self.h = pd.factorize(self.s.year)[0]; self.ch = np.bincount(self.h)
        self.yfe = yfe
        self.y = self.dm(self.s[yv].values.astype(float))

    def dm(self, v):
        if not self.yfe:
            return v - (np.bincount(self.g, v) / self.cg)[self.g]
        w = v.copy()
        for _ in range(30):
            w = w - (np.bincount(self.g, w) / self.cg)[self.g]
            w = w - (np.bincount(self.h, w) / self.ch)[self.h]
        return w


def model(p, s, spec):
    th, mu, lt = p[0], p[1], p[2]
    tau = np.exp(lt); k = 3
    m = np.full(len(s), mu)
    if "C" in spec:
        m = m + p[k] * s.dlnC.values; k += 1
    if "T" in spec:
        m = m - p[k] * s.t.values; k += 1
    f = -th * tau * sp((s.lny.values - m) / tau)
    if "d" in spec:
        f = f + p[k] * s.t.values; k += 1
    return f


def npar(spec):
    return 3 + ("C" in spec) + ("T" in spec) + ("d" in spec)


def fit(P, spec, starts=None):
    rf = lambda p: P.y - P.dm(model(p, P.s, spec))
    best = None
    for th0 in (0.5, 1.0):
        for mu0 in (np.log(10), np.log(30)):
            for lt0 in (np.log(0.5), 0.0):
                p0 = [th0, mu0, lt0] + [0.5] * ("C" in spec) + [0.02] * ("T" in spec) + [0.0] * ("d" in spec)
                r = least_squares(rf, p0, x_scale="jac", max_nfev=5000)
                if best is None or r.cost < best.cost:
                    best = r
    p = best.x; e = rf(p)
    h = 1e-6 * np.maximum(1, np.abs(p))
    J = np.column_stack([(rf(p + h[j] * np.eye(len(p))[j]) - rf(p - h[j] * np.eye(len(p))[j])) / (2 * h[j]) for j in range(len(p))])
    Ai = np.linalg.pinv(J.T @ J)
    S = np.zeros((len(p), len(p)))
    for gi in np.unique(P.g):
        idx = P.g == gi
        sg = J[idx].T @ e[idx]
        S += np.outer(sg, sg)
    G = len(np.unique(P.g))
    V = Ai @ S @ Ai * G / (G - 1)
    return p, V, float(e @ e)


def dmeth(fn, p, V):
    h = 1e-6
    gr = np.array([(fn(p + h * max(1, abs(p[k])) * np.eye(len(p))[k]) - fn(p - h * max(1, abs(p[k])) * np.eye(len(p))[k])) / (2 * h * max(1, abs(p[k]))) for k in range(len(p))])
    return float(fn(p)), float(np.sqrt(max(gr @ V @ gr, 0)))


# ================= Fix 1 =================
s1 = d0[(d0.year >= 1990) & d0.year.isin(dlnC.index)].copy()
s1["dlnC"] = s1.year.map(dlnC)
res["fix1"] = {}
for yv in ["lnPy", "lnCI", "lnEI"]:
    out = {}
    for spec, yfe in [("T", False), ("C", False), ("CT", False), ("Td", False), ("Cd", False), ("T", True), ("C", True), ("CT", True)]:
        P = Panel(s1, yv, yfe)
        p, V, ssr = fit(P, spec)
        se = np.sqrt(np.diag(V))
        o = {"theta": [p[0], se[0]], "tau": float(np.exp(p[2])), "ssr": ssr, "n": int(len(s1)), "N": int(s1.iso_code.nunique())}
        k = 3
        if "C" in spec:
            o["beta"] = [p[k], se[k]]; kb = k; k += 1
        if "T" in spec:
            o["gamma"] = [p[k], se[k]]; kg = k; k += 1
        if "d" in spec:
            o["delta"] = [p[k], se[k]]
        # implied threshold shift 1990-2022 (log points) and parts
        shift = lambda q: (q[kb] * (-dlnC[2022]) if "C" in spec else 0) + (q[kg] * 32 if "T" in spec else 0)
        o["shift_1990_2022"] = list(dmeth(shift, p, V))
        if "C" in spec and "T" in spec:
            o["cost_part"] = list(dmeth(lambda q: q[kb] * (-dlnC[2022]), p, V))
            o["trend_part"] = list(dmeth(lambda q: q[kg] * 32, p, V))
        o = {kk: ([float(x) for x in vv] if isinstance(vv, (list, np.ndarray)) else vv) for kk, vv in o.items()}
        key = spec + ("_yfe" if yfe else "")
        out[key] = o
        print("fix1", yv, key, {kk: (np.round(vv, 4).tolist() if isinstance(vv, list) else round(vv, 4)) for kk, vv in o.items() if kk not in ("n", "N")}, flush=True)
    res["fix1"][yv] = out

# ================= Fix 2 =================
P = Panel(d0, "lnPy")
p, V, ssr = fit(P, "T")
s = d0.copy()
gam = p[4 - 1 + 1 - 1] if False else p[3]
res["fix2"] = {"levels": {"theta": float(p[0]), "tau": float(np.exp(p[2])), "gamma": float(p[3]), "mu_k": float(np.exp(p[1])),
                          "M_longrun": list(dmeth(lambda q: q[0] * (GY + q[3]) - GY, p, V))}}
s22 = d0[d0.year == 2022].copy()
pop = s22.population.values


def Mcur(q, x, t):
    u = (x - q[1] + q[3] * t) / np.exp(q[2])
    return q[0] * lam(u) * (GY + q[3]) - GY


x22, t22 = s22.lny.values, s22.t.values
Mi = Mcur(p, x22, t22)
res["fix2"]["levels"]["share_countries_M_pos_2022"] = float((Mi > 0).mean())
res["fix2"]["levels"]["popw_M_2022"] = list(dmeth(lambda q: np.average(Mcur(q, x22, t22), weights=pop), p, V))
res["fix2"]["levels"]["median_M_2022"] = float(np.median(Mi))
bands = [(0, 5), (5, 15), (15, 35), (35, 1e9)]
res["fix2"]["levels"]["by_income_2022"] = {}
for a, b in bands:
    idx = (s22.y.values >= a) & (s22.y.values < b)
    res["fix2"]["levels"]["by_income_2022"][f"{a}-{b}"] = {"n": int(idx.sum()), "M": list(dmeth(lambda q: Mcur(q, x22[idx], t22[idx]).mean(), p, V)),
                                                          "share_pos": float((Mi[idx] > 0).mean())}
for yr in [1990, 2000, 2010, 2022]:
    sy = d0[d0.year == yr]
    res["fix2"]["levels"][f"popw_M_{yr}"] = list(dmeth(lambda q: np.average(Mcur(q, sy.lny.values, sy.t.values), weights=sy.population.values), p, V))
    res["fix2"]["levels"][f"share_pos_{yr}"] = float((Mcur(p, sy.lny.values, sy.t.values) > 0).mean())
print("fix2 levels", json.dumps(res["fix2"]["levels"]), flush=True)

# long differences, tau = 1, full sample
pm = lambda a, b: d0[(d0.year >= a) & (d0.year <= b)].groupby("iso_code")[["lny", "lnPy", "population"]].mean()
A, B = pm(1990, 1994), pm(2018, 2022)
D = A.join(B, lsuffix="1", rsuffix="2").dropna()
yrsL, t1, t2 = 28.0, 2.0, 30.0
lhs, y1, y2 = (D.lnPy2 - D.lnPy1).values, D.lny1.values, D.lny2.values
gyL = float(((y2 - y1) / yrsL).mean())
res["fix2"]["ld"] = {"N": int(len(D)), "gy_sample": gyL}
for const in (False, True):
    def f(q):
        m1, m2 = q[1] - q[2] * t1, q[1] - q[2] * t2
        return -q[0] * sp(y2 - m2) + q[0] * sp(y1 - m1) + (q[3] * yrsL if const else 0)
    rf = lambda q: lhs - f(q)
    best = None
    for th0 in (0.8, 1.5, 2.5):
        for mu0 in (np.log(10), np.log(40)):
            r = least_squares(rf, [th0, mu0, 0.02] + ([0.0] if const else []), x_scale="jac", max_nfev=40000)
            if best is None or r.cost < best.cost:
                best = r
    q = best.x; e = rf(q)
    h = 1e-6 * np.maximum(1, np.abs(q))
    J = np.column_stack([(rf(q + h[j] * np.eye(len(q))[j]) - rf(q - h[j] * np.eye(len(q))[j])) / (2 * h[j]) for j in range(len(q))])
    Ai = np.linalg.pinv(J.T @ J)
    VL = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(q))
    Mc = lambda qq: qq[0] * lam(y2 - qq[1] + qq[2] * t2) * (GY + qq[2]) - GY
    o = {"theta": [float(q[0]), float(np.sqrt(VL[0, 0]))], "gamma": [float(q[2]), float(np.sqrt(VL[2, 2]))],
         "M_longrun": list(dmeth(lambda qq: qq[0] * (GY + qq[2]) - GY, q, VL)),
         "M_current_popw_2020": list(dmeth(lambda qq: np.average(Mc(qq), weights=D.population2.values), q, VL)),
         "M_current_mean_2020": list(dmeth(lambda qq: Mc(qq).mean(), q, VL)),
         "share_pos_2020": float((Mc(q) > 0).mean())}
    if const:
        o["const_per_year"] = [float(q[3]), float(np.sqrt(VL[3, 3]))]
        o["M_with_const_longrun"] = list(dmeth(lambda qq: qq[0] * (GY + qq[2]) - GY - qq[3], q, VL))
        o["M_with_const_current_popw"] = list(dmeth(lambda qq: np.average(Mc(qq), weights=D.population2.values) - qq[3], q, VL))
    res["fix2"]["ld"]["const" if const else "noconst"] = o
    print("fix2 LD", const, json.dumps(o), flush=True)

# ================= Fix 3 =================
th, mu, tau, gm = p[0], p[1], np.exp(p[2]), p[3]
d0["blk"] = (d0.year - 1965) // 5
bl = d0[d0.year <= 2019].groupby(["iso_code", "blk"]).agg(lny=("lny", "mean"), lnP=("lnP", "mean"), lnPy=("lnPy", "mean"),
                                                         n=("year", "size"), t=("t", "mean")).reset_index()
bl = bl[bl.n == 5].sort_values(["iso_code", "blk"])
rows = []
for iso, gdf in bl.groupby("iso_code"):
    gdf = gdf.set_index("blk")
    for b in gdf.index:
        if b + 1 in gdf.index and b + 2 in gdf.index:
            a0, a1, a2 = gdf.loc[b], gdf.loc[b + 1], gdf.loc[b + 2]
            g1y, g2y = (a1.lny - a0.lny) / 5, (a2.lny - a1.lny) / 5
            g1p, g2p = (a1.lnP - a0.lnP) / 5, (a2.lnP - a1.lnP) / 5
            g1i, g2i = (a1.lnPy - a0.lnPy) / 5, (a2.lnPy - a1.lnPy) / 5
            u = (a1.lny - mu + gm * a1.t) / tau
            L = lam(u); fdens = L * (1 - L) / tau
            gbar = 0.5 * (g1y + g2y)
            rows.append(dict(iso_code=iso, blk=b, dgP=g2p - g1p, dgI=g2i - g1i, dgy=g2y - g1y, e=1 - th * L,
                             accel=-th * fdens * (gbar + gm) ** 2 * 5, L=L, gbar=gbar))
Q = pd.DataFrame(rows)
Q["e_dgy"] = Q.e * Q.dgy
r1 = smf.ols("dgP ~ accel + e_dgy + C(blk)", Q).fit(cov_type="cluster", cov_kwds={"groups": Q.iso_code})
r2 = smf.ols("dgP ~ accel + dgy + C(blk)", Q).fit(cov_type="cluster", cov_kwds={"groups": Q.iso_code})
r3 = smf.ols("dgI ~ accel + dgy + C(blk)", Q).fit(cov_type="cluster", cov_kwds={"groups": Q.iso_code})
r4 = smf.ols("dgP ~ accel + dgy + C(blk) + C(iso_code)", Q).fit(cov_type="cluster", cov_kwds={"groups": Q.iso_code})
Qg = Q[Q.gbar > 0]
r5 = smf.ols("dgP ~ accel + dgy + C(blk)", Qg).fit(cov_type="cluster", cov_kwds={"groups": Qg.iso_code})
cf = lambda r, k: [float(r.params[k]), float(r.bse[k])]
res["fix3"] = {"n": int(len(Q)), "N": int(Q.iso_code.nunique()), "mean_accel": float(Q.accel.mean()),
               "sd_accel": float(Q.accel.std()),
               "dgP_on_accel_edgy": {"accel": cf(r1, "accel"), "e_dgy": cf(r1, "e_dgy")},
               "dgP_on_accel_dgy": {"accel": cf(r2, "accel"), "dgy": cf(r2, "dgy")},
               "dgI_on_accel_dgy": {"accel": cf(r3, "accel"), "dgy": cf(r3, "dgy")},
               "dgP_country_fe": {"accel": cf(r4, "accel"), "dgy": cf(r4, "dgy")},
               "dgP_growing_only": {"accel": cf(r5, "accel"), "dgy": cf(r5, "dgy"), "n": int(r5.nobs)}}
print("fix3", json.dumps(res["fix3"]), flush=True)
json.dump(res, open(os.path.join(OUT, "v1460_fixes.json"), "w"), indent=1, default=float)
