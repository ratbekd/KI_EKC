"""Panel unit-root and cointegration tests, and a first-difference version (v14.1).

  CIPS (Pesaran 2007): cross-sectionally augmented Dickey-Fuller regressions, one lag,
       intercept and trend for the levels, intercept only for residuals.
  Westerlund (2007) group-mean error-correction tests Gt and Ga, one lag, intercept
       and trend, on cross-sectionally demeaned data.
  Critical values for both are simulated for the same N and T (independent random
       walks under the null; 499 replications, fixed seed).
  First differences: the structural emission-intensity equation (tau = 1) estimated
       in first differences, which removes country effects and any I(1) component
       in the level errors.

Balanced panels: 62 countries with data for every year 1965-2022, and all countries
with data for every year 1990-2022.
"""
import sys, os, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel, mean_growth
from ekc_nls import Within, fit, delta
from ekc_models import hinge

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 499
rng = np.random.default_rng(20261126)
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))


def balanced(d, y0, y1):
    s = d[(d.year >= y0) & (d.year <= y1)]
    c = s.groupby("iso_code").year.count()
    return s[s.iso_code.isin(c[c == y1 - y0 + 1].index)].sort_values(["iso_code", "year"])


def ols_t(Y, X, k):
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    s2 = e @ e / (len(Y) - X.shape[1])
    V = s2 * np.linalg.pinv(X.T @ X)
    return b, b[k] / np.sqrt(V[k, k])


def cips(M, trend=True, p=1):
    """M: N x T array. Returns CIPS statistic (truncated CADF average)."""
    N, T = M.shape
    yb = M.mean(0)
    dy, dyb = np.diff(M, axis=1), np.diff(yb)
    ts = []
    for i in range(N):
        rows = range(p + 1, T)
        Y = np.array([dy[i, t - 1] for t in rows])
        cols = [np.ones(len(Y)), [M[i, t - 1] for t in rows], [yb[t - 1] for t in rows],
                [dyb[t - 1] for t in rows]]
        for j in range(1, p + 1):
            cols += [[dy[i, t - 1 - j] for t in rows], [dyb[t - 1 - j] for t in rows]]
        if trend:
            cols.append(np.arange(len(Y), dtype=float))
        X = np.column_stack(cols)
        _, tt = ols_t(Y, X, 1)
        K1, K2 = (6.42, 1.70) if not trend else (6.19, 2.61)
        ts.append(np.clip(tt, -K1, K2))
    return float(np.mean(ts))


def westerlund(Ym, Xm, p=1):
    """Group-mean Gt and Ga with intercept and trend. Ym, Xm: N x T."""
    N, T = Ym.shape
    Gt, Ga = [], []
    for i in range(N):
        y, x = Ym[i], Xm[i]
        dy, dx = np.diff(y), np.diff(x)
        rows = range(p + 1, T)
        Y = np.array([dy[t - 1] for t in rows])
        cols = [np.ones(len(Y)), np.arange(len(Y), dtype=float),
                [y[t - 1] for t in rows], [x[t - 1] for t in rows]]
        for j in range(1, p + 1):
            cols.append([dy[t - 1 - j] for t in rows])
        for j in range(0, p + 1):
            cols.append([dx[t - 1 - j] for t in rows])
        X = np.column_stack(cols)
        b, tt = ols_t(Y, X, 2)
        a = b[2]
        asum = sum(b[4:4 + p])
        Gt.append(tt)
        Ga.append(len(Y) * a / (1 - asum))
    return float(np.mean(Gt)), float(np.mean(Ga))


def sim_cips(N, T, trend):
    return np.quantile([cips(np.cumsum(rng.standard_normal((N, T)), 1), trend) for _ in range(REPS)],
                       [0.01, 0.05, 0.10])


def sim_west(N, T):
    sims = []
    for _ in range(REPS):
        Y = np.cumsum(rng.standard_normal((N, T)), 1)
        X = np.cumsum(rng.standard_normal((N, T)), 1)
        sims.append(westerlund(Y, X))
    sims = np.array(sims)
    return np.quantile(sims[:, 0], [0.01, 0.05, 0.10]), np.quantile(sims[:, 1], [0.01, 0.05, 0.10])


res = {}
for lab, (y0, y1) in [("1965_2022", (1965, 2022)), ("1990_2022", (1990, 2022))]:
    s = balanced(d, y0, y1)
    N, T = s.iso_code.nunique(), y1 - y0 + 1
    out = {"N": int(N), "T": int(T)}
    piv = {v: s.pivot(index="iso_code", columns="year", values=v).values
           for v in ["lnP", "lny", "lnEI", "lnCI", "lnPy"]}
    # residuals of the structural equation (tau=1) on this panel
    W = Within(s.iso_code)
    lny, t = s.lny.values, s.t.values
    r = fit(lambda q: hinge(lny, q[1] - q[2] * t, q[0], 1.0), s.lnPy.values, [1.7, np.log(95), 0.025], W, s.iso_code)
    s = s.assign(resid=r["resid"])
    piv["resid_A"] = s.pivot(index="iso_code", columns="year", values="resid").values
    cv_tr, cv_c = sim_cips(N, T, True), sim_cips(N, T, False)
    out["cips_cv_trend"] = cv_tr.tolist()
    out["cips_cv_const"] = cv_c.tolist()
    out["cips"] = {}
    for v, M in piv.items():
        tr = not v.startswith("resid")
        out["cips"][v] = {"level": cips(M, tr), "diff": cips(np.diff(M, axis=1), False)}
    # Westerlund on cross-sectionally demeaned data
    dm = {v: M - M.mean(0) for v, M in piv.items()}
    gcv, acv = sim_west(N, T)
    out["west_cv_Gt"], out["west_cv_Ga"] = gcv.tolist(), acv.tolist()
    out["westerlund"] = {f"{v}~lny": westerlund(dm[v], dm["lny"]) for v in ["lnPy", "lnEI", "lnCI", "lnP"]}
    res[lab] = out


# ------------------------------------------- long differences and annual differences
from scipy.optimize import least_squares
import statsmodels.api as sm


def period_mean(a, b):
    return d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lnPy", "lny", "lnEI", "lnCI"]].mean()


def long_diff(a1, b1, a2, b2):
    """Structural equation (tau = 1) in long differences between two five-year means.
    Differencing removes country effects and any I(1) country-specific level error;
    the optional constant absorbs any common shock over the period."""
    D = period_mean(a1, b1).join(period_mean(a2, b2), lsuffix="1", rsuffix="2").dropna()
    t1, t2 = (a1 + b1) / 2 - 1990, (a2 + b2) / 2 - 1990
    yrs = t2 - t1
    gy = float(((D.lny2 - D.lny1) / yrs).mean())
    lhs, y1, y2 = (D.lnPy2 - D.lnPy1).values, D.lny1.values, D.lny2.values
    out = {"N": len(D), "gy": gy}
    for const in [False, True]:
        def f(p):
            c = p[3] * yrs if const else 0.0
            return hinge(y2, p[1] - p[2] * t2, p[0], 1.0) - hinge(y1, p[1] - p[2] * t1, p[0], 1.0) + c
        rf = lambda p: lhs - f(p)
        p0 = [1.5, np.log(40), 0.02] + ([0.0] if const else [])
        p = least_squares(rf, p0, x_scale="jac", max_nfev=20000).x
        e = rf(p)
        h = 1e-6 * np.maximum(1, np.abs(p))
        J = np.column_stack([(rf(p + h[k] * np.eye(len(p))[k]) - rf(p - h[k] * np.eye(len(p))[k])) / (2 * h[k])
                             for k in range(len(p))])
        A = np.linalg.pinv(J.T @ J)
        V = A @ (J.T * e ** 2) @ J @ A * len(e) / (len(e) - len(p))      # HC1
        out["const" if const else "no_const"] = dict(
            p=p.tolist(), se=np.sqrt(np.diag(V)).tolist(), r0=float(np.exp(p[1])),
            margin=delta(lambda q: q[0] * (gy + q[2]) - gy, p, V))
    Dl = (D[[c for c in D if c.endswith("2")]].values - D[[c for c in D if c.endswith("1")]].values) / yrs
    Dl = pd.DataFrame(Dl, columns=["lnPy", "lny", "lnEI", "lnCI"])
    out["linear"] = {}
    for y in ["lnPy", "lnEI", "lnCI"]:
        m = sm.OLS(Dl[y], sm.add_constant(Dl["lny"])).fit(cov_type="HC1")
        out["linear"][y] = dict(const=(m.params["const"], m.bse["const"]), lny=(m.params["lny"], m.bse["lny"]))
    return out

res["long_diff_1990_2022"] = long_diff(1990, 1994, 2018, 2022)

# annual first differences with period-specific common drifts (short-run responses)
a = d.sort_values(["iso_code", "year"]).copy()
gg = a.groupby("iso_code")
for v in ["lnPy", "lny", "lnEI", "lnCI"]:
    a["d" + v] = gg[v].diff()
a = a[gg.year.diff() == 1]
a["per"] = pd.cut(a.year, [1965, 1989, 2007, 2022], labels=["1966-89", "1990-07", "2008-22"])
fdp = {}
for y in ["dlnPy", "dlnEI", "dlnCI"]:
    X = pd.get_dummies(a.per).astype(float)
    X["dlny"] = a.dlny
    m = sm.OLS(a[y], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.iso_code)[0]})
    fdp[y] = {k: (float(m.params[k]), float(m.bse[k])) for k in X.columns}
res["first_diff_annual"] = fdp

with open(os.path.join(OUT, "unitroot_estimates.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
