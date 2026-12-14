"""Estimates for the revised paper.

  1. Baseline (original Table 4, Panel A) and its activation reading: the estimating
     equation is the aggregate of many activities with logistic activation incomes,
     so the parameter inside the log is a median activation income, not spending.
     Generalisation with a free dispersion tau.
  2. Measured clean-energy deployment in place of the time trend (1990-2022).
  3. Exposure design: countries with more fossil electricity before 2000 gain more
     from cheaper wind and solar power. Two-way fixed effects, so all common shocks
     are absorbed; event-study coefficients by five-year period.

Usage: python ekc_revision_estimates.py <data dir> <output dir>
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, CCE, fit, delta, Stacked
from ekc_models import hinge, logistic

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
os.makedirs(OUT, exist_ok=True)
res = {}


def se(r):
    return np.sqrt(np.diag(r["V"]))


d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d["hi"] = d.groupby("iso_code").y.transform("median") > 15
lnK90 = np.log(d.loc[d.year == 1990, "Kws_world"].iloc[0])
d["dlnK"] = np.log(d.Kws_world.where(d.Kws_world > 0)) - lnK90
T22 = 2022 - 1990


# ---------------------------------------------------------------- 1. baseline
def panelA(s, tau_free=False):
    lny, t = s.lny.values, s.t.values
    W = Within(s.iso_code)
    if tau_free:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], np.exp(p[3]))
        r = fit(f, s.lnPy.values, [1.0, np.log(40), 0.025, 0.0], W, s.iso_code,
                bounds=([0, -5, -0.2, np.log(0.05)], [8, 9, 0.4, np.log(10)]))
    else:
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)
        r = fit(f, s.lnPy.values, [1.7, np.log(95), 0.025], W, s.iso_code)
    return r


def ts_threshold(Theta, m22, gamma, gy, tau=1.0):
    """Income at which d ln P/dt = 0 for an economy growing at gy in 2022.
    With activation share L = logistic((ln y - m)/tau):
        d ln P/dt = gy - Theta * L * (gy + gamma)."""
    need = gy / (Theta * (gy + gamma))
    if not (0 < need < 1):
        return np.nan
    return float(np.exp(m22 + tau * np.log(need / (1 - need))))


for lab, s in [("all", d), ("hi", d[d.hi])]:
    gy = mean_growth(s)
    out = {"n": len(s), "countries": int(s.iso_code.nunique()), "gy": gy}
    r = panelA(s)
    p, V = r["p"], r["V"]
    out["A_tau1"] = dict(Theta=(p[0], se(r)[0]), r90=float(np.exp(p[1])), mu=(p[1], se(r)[1]),
                         gamma=(p[2], se(r)[2]), ssr=r["ssr"],
                         margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V),
                         thr22=delta(lambda q: ts_threshold(q[0], q[1] - q[2] * T22, q[2], gy), p, V),
                         r22=float(np.exp(p[1] - p[2] * T22)))
    # share of abatement activities in use, by observation and at the threshold
    m_t = p[1] - p[2] * s.t.values
    L = logistic(s.lny.values - m_t)
    out["A_tau1"]["active_share_median_obs"] = float(np.median(L))
    out["A_tau1"]["active_share_2022_median"] = float(np.median(L[s.year.values == 2022]))
    out["A_tau1"]["active_share_at_threshold"] = gy / (p[0] * (gy + p[2]))
    rt = panelA(s, tau_free=True)
    pt, Vt = rt["p"], rt["V"]
    out["A_taufree"] = dict(Theta=(pt[0], se(rt)[0]), mu=(pt[1], se(rt)[1]), gamma=(pt[2], se(rt)[2]),
                            tau=float(np.exp(pt[3])), lntau=(pt[3], se(rt)[3]), ssr=rt["ssr"],
                            margin=delta(lambda q: q[0] * (gy + q[2]) - gy, pt, Vt),
                            thr22=delta(lambda q: ts_threshold(q[0], q[1] - q[2] * T22, q[2], gy, np.exp(q[3])), pt, Vt),
                            r22=float(np.exp(pt[1] - pt[2] * T22)))
    res[lab] = out


# ---------------------------------------------- 2. measured deployment, 1990-2022
def panelA_measured(s, mode):
    lny, t, k = s.lny.values, s.t.values, s.dlnK.values
    W = Within(s.iso_code)
    if mode == "trend":
        f = lambda p: hinge(lny, p[1] - p[2] * t, p[0], 1.0)
        p0, lb, ub = [1.5, np.log(60), 0.02], [0, -5, -0.3], [8, 9, 0.5]
    elif mode == "K":
        f = lambda p: hinge(lny, p[1] - p[2] * k, p[0], 1.0)
        p0, lb, ub = [1.5, np.log(60), 0.1], [0, -5, -1], [8, 9, 2]
    else:  # both
        f = lambda p: hinge(lny, p[1] - p[2] * k - p[3] * t, p[0], 1.0)
        p0, lb, ub = [1.5, np.log(60), 0.05, 0.01], [0, -5, -1, -0.3], [8, 9, 2, 0.5]
    return fit(f, s.lnPy.values, p0, W, s.iso_code, bounds=(lb, ub))


def panelC(s, mode):
    """System for ln EI and ln CI with the original shared activation scale.
    mode 'trend': fuel-switching cost falls at gamma_C per year.
    mode 'K':     fuel-switching cost falls with world wind+solar deployment."""
    n = len(s)
    lny, t, k, y = s.lny.values, s.t.values, s.dlnK.values, s.y.values
    W = Stacked([Within(s.iso_code), Within(s.iso_code)], [n, n])
    cl = np.concatenate([s.iso_code.values] * 2)
    lhs = np.concatenate([s.lnEI.values, s.lnCI.values])
    drvC = t if mode == "trend" else k

    def f(p):
        tE, tC, lgE, lgC, gE, gC = p
        gb = np.exp(lgE - gE * t) + np.exp(lgC - gC * drvC)
        return np.concatenate([-tE * gE * t - tE * np.log(y + gb),
                               -tC * gC * drvC - tC * np.log(y + gb)])
    p0 = [1.0, 0.05, np.log(12), np.log(1.8), 0.005, 0.09 if mode == "trend" else 0.3]
    return fit(f, lhs, p0, W, cl, bounds=([0, 0, -5, -5, 0, 0], [6, 6, 8, 8, 0.5, 3]))


s9 = d[(d.year >= 1990) & d.dlnK.notna()]
for lab, s in [("all", s9), ("hi", s9[s9.hi])]:
    gy = mean_growth(s)
    blk = {"n": len(s), "countries": int(s.iso_code.nunique()), "gy": gy}
    # average yearly growth of world cumulative wind+solar, 1990-2022
    gK = float((np.log(s9.Kws_world.max()) - lnK90) / T22)
    blk["gK"] = gK
    for mode in ["trend", "K", "both"]:
        r = panelA_measured(s, mode)
        blk["A_" + mode] = dict(p=r["p"].tolist(), se=se(r).tolist(), ssr=r["ssr"])
        if mode == "K":
            p, V = r["p"], r["V"]
            # implied rate of decline of activation incomes = kappa * gK
            blk["A_K"]["gamma_implied"] = delta(lambda q: q[2] * gK, p, V)
            blk["A_K"]["margin"] = delta(lambda q: q[0] * (gy + q[2] * gK) - gy, p, V)
            blk["A_K"]["thr22"] = delta(lambda q: ts_threshold(q[0], q[1] - q[2] * (np.log(s9.Kws_world.max()) - lnK90),
                                                               q[2] * gK, gy), p, V)
    for mode in ["trend", "K"]:
        r = panelC(s, mode)
        blk["C_" + mode] = dict(p=r["p"].tolist(), se=se(r).tolist(), ssr=r["ssr"])
    res["measured_" + lab] = blk


# ---------------------------------------------------------- 3. exposure design
def twfe_ols(s, ycol, xcols):
    W = Within(s.iso_code, s.year)
    Y = W(s[ycol].values)
    X = W(s[xcols].values.astype(float))
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    _, ci = np.unique(s.iso_code.values, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, k] * e, G) for k in range(X.shape[1])])
    A = np.linalg.pinv(X.T @ X)
    Vb = A @ (S.T @ S) @ A * G / (G - 1)
    return b, np.sqrt(np.diag(Vb))


e = d[d.x_fe.notna()].copy()
e["xz"] = (e.x_fe - e.x_fe.mean()) / e.x_fe.std()
e["lny2"] = e.lny ** 2
e["xK"] = e.xz * e.dlnK.fillna(e.dlnK.min()).where(e.year >= 1990, 0.0)
e.loc[e.year < 1990, "xK"] = 0.0
# Event-study: exposure x five-year period, 1965-69 omitted
e["per"] = (np.minimum(e.year, 2019) // 5) * 5
pers = sorted(e.per.unique())[1:]
for pp in pers:
    e[f"xp{pp}"] = e.xz * (e.per == pp)
ev = {}
for ycol in ["lnCI", "lnEI", "lnPy"]:
    b, sb = twfe_ols(e, ycol, ["xK", "lny", "lny2"])
    ev[ycol] = {"xK": (b[0], sb[0]), "lny": (b[1], sb[1]), "lny2": (b[2], sb[2])}
    b2, sb2 = twfe_ols(e, ycol, [f"xp{pp}" for pp in pers] + ["lny", "lny2"])
    ev[ycol]["event"] = {int(pp): (b2[i], sb2[i]) for i, pp in enumerate(pers)}
    # also with exposure x linear trend, so identification comes from the
    # acceleration of world deployment, not from a steady divergence
    e["xt"] = e.xz * e.t
    b3, sb3 = twfe_ols(e, ycol, ["xK", "xt", "lny", "lny2"])
    ev[ycol]["xK_with_xtrend"] = (b3[0], sb3[0])
ev["n"] = len(e)
ev["countries"] = int(e.iso_code.nunique())
res["exposure"] = ev

# Exposure inside the structural CI equation with year fixed effects:
# fuel-switching activation income falls faster where exposure is higher.
s = e[(e.year >= 1990)].copy()
n = len(s)
lny, k, xz, y, t = s.lny.values, s.dlnK.values, s.xz.values, s.y.values, s.t.values
Wtw = Within(s.iso_code, s.year)


def fCI(p):
    tC, mC, kap, phi = p
    m = mC - (kap + phi * xz) * k
    return hinge(lny, m, tC, 1.0)


rC = fit(fCI, s.lnCI.values, [0.3, 3.0, 0.1, 0.05], Wtw, s.iso_code,
         bounds=([0, -5, -2, -2], [6, 9, 3, 3]))
res["exposure_structural_CI"] = dict(p=rC["p"].tolist(), se=se(rC).tolist(), n=n,
                                     names=["theta_C", "mu_C", "kappa", "phi"])

with open(os.path.join(OUT, "revision_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))

# Robustness of the exposure design: drop transition economies (post-1990 collapse
# of heavy industry) and major fossil-fuel exporters.
TRANS = "RUS UKR BLR KAZ UZB TKM KGZ TJK ARM AZE GEO MDA EST LVA LTU POL CZE SVK HUN ROU BGR SVN HRV SRB BIH MKD MNE ALB".split()
FOSSIL = "SAU ARE KWT QAT OMN BHR IRN IRQ NGA DZA LBY AGO VEN TTO BRN NOR".split()
rob = {}
for lab, mask in [("no_transition", ~e.iso_code.isin(TRANS)),
                  ("no_fossil_exporters", ~e.iso_code.isin(FOSSIL)),
                  ("since_1980", e.year >= 1980)]:
    ee = e[mask].copy()
    out = {"n": len(ee), "countries": int(ee.iso_code.nunique())}
    for ycol in ["lnCI", "lnEI"]:
        b3, sb3 = twfe_ols(ee, ycol, ["xK", "xt", "lny", "lny2"])
        out[ycol] = (b3[0], sb3[0])
    pr = [pp for pp in pers if pp in set(ee.per)][1:] if lab == "since_1980" else pers
    b2, sb2 = twfe_ols(ee, "lnCI", [f"xp{pp}" for pp in pr] + ["lny", "lny2"])
    out["event_CI"] = {int(pp): (b2[i], sb2[i]) for i, pp in enumerate(pr)}
    rob[lab] = out
res["exposure_robustness"] = rob
with open(os.path.join(OUT, "revision_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(rob, indent=0, default=float))
