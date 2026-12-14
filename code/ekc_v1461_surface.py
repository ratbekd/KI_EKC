"""v14.61: test of the shifting-surface restriction L_xt = gamma * L_xx (Online Appendix S8.2, gap comment 1).

If thresholds fall at a common rate gamma, log intensity is L(x,t) = a_i + d_t + h(x + gamma*t) for some
function h, with x = ln y and an arbitrary additive time effect d_t. Then L_xt = gamma*L_xx at every (x,t):
the way the income slope moves over time is tied to the curvature in income. The test does not use the
logistic form.

Unrestricted: L_it = a_i + d_t + sum_{p>=1, p+q<=K} pi_pq x^p t^q   (country and year effects)
Restricted:   h(v) = sum_{k=1..K} b_k v^k, v = x + gamma*t, so pi_pq = b_{p+q} * C(p+q, p) * gamma^q.
Estimated by minimum distance on the unrestricted coefficients with a country-clustered covariance; the
minimised distance is chi-squared with (#pi - K - 1) degrees of freedom. x is ln y centred at its sample mean,
t is decades from 1990. Reported: the J statistic and p-value, gamma per year with its standard error, and the
two separate implied rates from the first-order terms (pi_11 = 2 b_2 gamma and pi_21 = 3 b_3 gamma).
Outcomes ln(P/y), ln CI, ln EI; samples 1965-2022 and 1990-2022; K = 3 and 4. Also a year-effects-free
version (country effects and a common linear trend) as a check.
Writes output/v1461_surface.json.
"""
import sys, os, json
from math import comb
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_v1461_common import Demean

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d0 = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d0 = d0[d0.year >= 1965].reset_index(drop=True)


def terms(K):
    return [(p, q) for k in range(1, K + 1) for p in range(1, k + 1) for q in [k - p]]


def run(s, yv, K, year_fe=True):
    s = s.reset_index(drop=True)
    x = s.lny.values - s.lny.mean(); t = (s.year.values - 1990) / 10.0
    TT = terms(K)
    X = np.column_stack([x ** p * t ** q for p, q in TT])
    if not year_fe:
        X = np.column_stack([X, t])
    D = Demean(s, year_fe); Xd = np.column_stack([D(X[:, j]) for j in range(X.shape[1])]); y = D(s[yv].values)
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]; u = y - Xd @ b
    A = np.linalg.pinv(Xd.T @ Xd); G = D.g.max() + 1
    Sg = np.column_stack([np.bincount(D.g, Xd[:, j] * u, G) for j in range(Xd.shape[1])])
    V = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    pi, Vp = b[:len(TT)], V[:len(TT), :len(TT)]
    W = np.linalg.inv(Vp)

    def pi_of(th):
        bk, gam = th[:K], th[K]
        return np.array([bk[p + q - 1] * comb(p + q, p) * gam ** q for p, q in TT])
    Lc = np.linalg.cholesky(W)
    rf = lambda th: Lc.T @ (pi - pi_of(th))
    # starts: b from the t=0 terms, gamma over a grid (per decade)
    b0 = [pi[TT.index((k, 0))] for k in range(1, K + 1)]
    best = None
    for g0 in (-0.5, -0.1, 0.0, 0.1, 0.3, 0.6):
        r = least_squares(rf, b0 + [g0], max_nfev=5000)
        if best is None or r.cost < best.cost:
            best = r
    th = best.x; J = 2 * best.cost; df = len(TT) - (K + 1)
    Jm = np.column_stack([(rf(th + 1e-6 * np.eye(K + 1)[j]) - rf(th - 1e-6 * np.eye(K + 1)[j])) / 2e-6 for j in range(K + 1)])
    Vth = np.linalg.inv(Jm.T @ Jm)
    # separate first-order rates: pi_11 / (2 pi_20), pi_21 / (3 pi_30), delta method
    def ratio(i_num, i_den, c):
        g = pi[i_num] / (c * pi[i_den]); grad = np.zeros(len(pi)); grad[i_num] = 1 / (c * pi[i_den]); grad[i_den] = -pi[i_num] / (c * pi[i_den] ** 2)
        return [float(g / 10), float(np.sqrt(grad @ Vp @ grad) / 10)]
    out = {"n": int(len(s)), "N": int(s.iso_code.nunique()), "K": K, "year_fe": year_fe, "n_pi": len(TT), "df": df,
           "J": float(J), "p": float(chi2.sf(J, df)), "gamma_per_year": [float(th[K] / 10), float(np.sqrt(Vth[K, K]) / 10)],
           "gamma_from_slope_shift_x1": ratio(TT.index((1, 1)), TT.index((2, 0)), 2.0),
           "pi": {f"x{p}t{q}": [float(pi[i]), float(np.sqrt(Vp[i, i]))] for i, (p, q) in enumerate(TT)}}
    if K >= 3:
        out["gamma_from_slope_shift_x2"] = ratio(TT.index((2, 1)), TT.index((3, 0)), 1.5)
    # Wald test that all time interactions are zero (no movement of the surface beyond d_t)
    it = [i for i, (p, q) in enumerate(TT) if q > 0]
    w = pi[it] @ np.linalg.solve(Vp[np.ix_(it, it)], pi[it]); out["wald_no_shift"] = [float(w), len(it), float(chi2.sf(w, len(it)))]
    return out


res = {}
for yv in ["lnPy", "lnCI", "lnEI"]:
    for a in (1965, 1990):
        for K in (3, 4):
            key = f"{yv}_{a}_K{K}"
            res[key] = run(d0[d0.year >= a], yv, K)
            print(key, {k: res[key][k] for k in ("J", "df", "p", "gamma_per_year", "gamma_from_slope_shift_x1", "wald_no_shift")}, flush=True)
    res[f"{yv}_1965_K4_trend_only"] = run(d0, yv, 4, year_fe=False)
    print(yv, "trend only", {k: res[f"{yv}_1965_K4_trend_only"][k] for k in ("J", "df", "p", "gamma_per_year")}, flush=True)
json.dump(res, open(os.path.join(OUT, "v1461_surface.json"), "w"), indent=1)
