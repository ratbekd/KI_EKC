"""v14.60: does the flat part never come, or does it come at much higher income?

Model-consistent levels: ln I_it = a_i - L(u_it), u_it = ln y_it - mu + gamma*t, t = year-1990,
country effects, where L' = H is the elasticity of intensity with respect to income (the
returns of activities in use). Forms for H:
  logistic   H = theta*Lambda(u/tau)                  -> L = theta*tau*softplus(u/tau)   (flat part: H -> theta)
  power      H = b*kappa*u_+^(kappa-1)                -> L = b*u_+^kappa                 (no flat part if kappa>1)
  nested     H = b*u_+^(kappa-1) / (1+(u_+/c)^(kappa-1))  (power hinge for c -> infinity; ceiling b*c^(kappa-1),
             half reached at distance c, i.e. at income e^(mu - gamma*t + c))
Tests:
 1. Logistic midpoint profile: fix the 2022 midpoint income on a grid, fit gamma, tau, theta; SSR profile.
 2. Nested: profile SSR over c (c = inf is the power hinge).
 3. Country-cluster bootstrap (B draws) of the best midpoint (logistic) and best c (nested) on the grids,
    giving lower bounds on where the flat part can start.
 4. Out of sample: fit to years up to 2010, RMSE for 2011-2022, for the free logistic, logistic with
    the midpoint fixed at $50k, $100k, $200k, $500k (2022 dollars, thousands), the power hinge and the nested form.
Outcomes ln(P/y), ln CI, ln EI, 1965-2022. Writes output/v1460_flatten_test.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 50
d0 = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d0 = d0[d0.year >= 1965].reset_index(drop=True)
MID = [10, 20, 35, 50, 75, 100, 150, 200, 350, 500, 1000, 3000]          # 2022 midpoint income, $ thousand
CG = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, np.inf]                   # nested c grid (log points)


def sp(x):
    return np.logaddexp(0, x)


class Data:
    def __init__(self, s, yv):
        self.s = s.reset_index(drop=True)
        self.g = pd.factorize(self.s.iso_code)[0]
        self.cnt = np.bincount(self.g)
        self.y = self.s[yv].values.astype(float)
        self.t = self.s.t.values.astype(float)
        self.x = self.s.lny.values
        self.yd = self.dm(self.y)

    def dm(self, v):
        return v - (np.bincount(self.g, v) / self.cnt)[self.g]


def L_of(form, u, q):
    if form == "logistic":
        tau = q[0]; return tau * sp(u / tau)
    if form == "power":
        return np.maximum(u, 0) ** q[0]
    if form == "nested":
        kap, c = q
        if not np.isfinite(c):
            return np.maximum(u, 0) ** kap / kap
        um = max(float(np.max(u)), 0.0) + 1e-9
        grid = np.linspace(0, um, 4001)
        H = grid ** (kap - 1) / (1 + (grid / c) ** (kap - 1))
        Lg = np.concatenate([[0], np.cumsum((H[1:] + H[:-1]) / 2 * np.diff(grid))])
        return np.interp(np.maximum(u, 0), grid, Lg)


def ssr(D, form, mu, gam, q, full=False):
    u = D.x - mu + gam * D.t
    L = L_of(form, u, q)
    Ld = D.dm(L)
    den = Ld @ Ld
    if not np.isfinite(den) or den <= 0:
        return (np.inf, 0.0) if full else np.inf
    b = -(Ld @ D.yd) / den            # ln I = a_i - b*L, b should be >= 0
    r = D.yd + b * Ld
    return (float(r @ r), b) if full else float(r @ r)


def unpack(form, p, fixed):
    """p -> (mu, gam, q). fixed: dict with 'mid22' (logistic) or 'c' (nested)."""
    if form == "logistic":
        if "mid22" in fixed:
            gam, lt = p; mu = np.log(fixed["mid22"]) + 32 * gam
        else:
            mu, gam, lt = p
        return mu, gam, [np.exp(lt)]
    if form == "power":
        mu, gam, lk = p; return mu, gam, [np.exp(lk)]
    mu, gam, lk = p; return mu, gam, [1 + np.exp(lk), fixed["c"]]


def fit(D, form, fixed=None, starts=None):
    fixed = fixed or {}
    f = lambda p: ssr(D, form, *unpack(form, p, fixed))
    best = None
    for p0 in starts:
        r = minimize(f, p0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-5, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def default_starts(form, fixed):
    if form == "logistic" and "mid22" in fixed:
        return [[g, np.log(t)] for g in (0.01, 0.03, 0.06) for t in (0.3, 1.0, 2.0)]
    if form == "logistic":
        return [[np.log(m), g, np.log(t)] for m in (20, 100) for g in (0.01, 0.03, 0.06) for t in (0.4, 1.5)]
    if form == "power":
        return [[np.log(m), g, np.log(k)] for m in (0.5, 3, 10) for g in (0.02, 0.05) for k in (1.2, 2.0)]
    return [[np.log(m), g, np.log(k)] for m in (0.5, 3) for g in (0.02, 0.05) for k in (0.3, 1.0)]


def oos(s, yv, form, fixed, starts):
    tr, te = s[s.year <= 2010].reset_index(drop=True), s[s.year > 2010].reset_index(drop=True)
    Dt = Data(tr, yv)
    p, _ = fit(Dt, form, fixed, starts)
    mu, gam, q = unpack(form, p, fixed)
    _, b = ssr(Dt, form, mu, gam, q, full=True)
    Ltr = L_of(form, Dt.x - mu + gam * Dt.t, q)
    a = pd.Series(Dt.y + b * Ltr).groupby(tr.iso_code.values).mean()
    Lte = L_of(form, te.lny.values - mu + gam * te.t.values, q)
    yhat = a.reindex(te.iso_code).values - b * Lte
    r = te[yv].values - yhat
    r = r[np.isfinite(r)]
    return float(np.sqrt(np.mean(r ** 2)))


rng = np.random.default_rng(20261211)
res = {}
for yv in ["lnPy", "lnCI", "lnEI"]:
    s = d0[d0[yv].notna() & d0.lny.notna()].reset_index(drop=True)
    D = Data(s, yv)
    o = {"n": int(len(s)), "N": int(s.iso_code.nunique())}
    # free fits
    fits = {}
    for form in ["logistic", "power"]:
        p, f = fit(D, form, {}, default_starts(form, {}))
        mu, gam, q = unpack(form, p, {})
        _, b = ssr(D, form, mu, gam, q, full=True)
        u = D.x - mu + gam * D.t
        e = {"ssr": f, "b": float(b), "gamma": float(gam), "q": [float(v) for v in q], "loc_2022_k": float(np.exp(mu - 32 * gam)),
             "share_u_pos": float((u > 0).mean())}
        if form == "logistic":
            e["theta"] = float(b); e["mean_share_in_use"] = float((1 / (1 + np.exp(-u / q[0]))).mean())
            e["share_in_use_p90_obs"] = float(np.percentile(1 / (1 + np.exp(-u / q[0])), 90))
        fits[form] = (p, e)
        o[form] = e
    # 1. logistic midpoint profile
    prof = {}
    for m in MID:
        p, f = fit(D, "logistic", {"mid22": m}, default_starts("logistic", {"mid22": m}))
        mu, gam, q = unpack("logistic", p, {"mid22": m})
        _, b = ssr(D, "logistic", mu, gam, q, full=True)
        u = D.x - mu + gam * D.t
        prof[m] = {"ssr": f, "theta": float(b), "tau": float(q[0]), "gamma": float(gam),
                   "max_share_in_use_obs": float((1 / (1 + np.exp(-u / q[0]))).max()), "p": [float(v) for v in p]}
    o["logistic_midpoint_profile"] = prof
    # 2. nested profile over c
    nest = {}
    for c in CG:
        st = default_starts("nested", {"c": c}) if c == CG[0] else [nest_prev]
        p, f = fit(D, "nested", {"c": c}, default_starts("nested", {"c": c}))
        nest_prev = list(p)
        mu, gam, q = unpack("nested", p, {"c": c})
        _, b = ssr(D, "nested", mu, gam, q, full=True)
        u = D.x - mu + gam * D.t
        nest[str(c)] = {"ssr": f, "kappa": float(q[0]), "b": float(b), "loc_2022_k": float(np.exp(mu - 32 * gam)),
                        "half_ceiling_income_2022_k": float(np.exp(mu - 32 * gam + c)) if np.isfinite(c) else None,
                        "share_obs_beyond_c": float((u > c).mean()) if np.isfinite(c) else 0.0, "p": [float(v) for v in p]}
    o["nested_profile"] = nest
    print(yv, "free", json.dumps({k: o[k] for k in ["logistic", "power"]}), flush=True)
    print(yv, "midpoint profile", {m: round(v["ssr"], 2) for m, v in prof.items()}, flush=True)
    print(yv, "nested profile", {c: (round(v["ssr"], 2), round(v["kappa"], 2), v["half_ceiling_income_2022_k"] and round(v["half_ceiling_income_2022_k"], 1), round(v["share_obs_beyond_c"], 3)) for c, v in nest.items()}, flush=True)
    # 3. bootstrap of argmin on grids
    isos = s.iso_code.unique()
    by = {i: s[s.iso_code == i] for i in isos}
    am_mid, am_c = [], []
    for bdraw in range(B):
        pick = rng.choice(isos, len(isos), replace=True)
        sb = pd.concat([by[i].assign(iso_code=f"{i}_{k}") for k, i in enumerate(pick)], ignore_index=True)
        Db = Data(sb, yv)
        sm = [fit(Db, "logistic", {"mid22": m}, [prof[m]["p"]])[1] for m in MID]
        am_mid.append(MID[int(np.argmin(sm))])
        sc = [fit(Db, "nested", {"c": c}, [nest[str(c)]["p"]])[1] for c in CG]
        am_c.append(CG[int(np.argmin(sc))])
    o["boot_argmin_midpoint_2022_k"] = {str(m): int(np.sum(np.array(am_mid) == m)) for m in MID}
    o["boot_argmin_c"] = {str(c): int(np.sum(np.array(am_c) == c)) for c in CG}
    o["boot_midpoint_p05"] = float(np.percentile(am_mid, 5))
    o["boot_midpoint_p10"] = float(np.percentile(am_mid, 10))
    o["boot_share_c_inf"] = float(np.mean(np.isinf(am_c)))
    print(yv, "boot", o["boot_argmin_midpoint_2022_k"], o["boot_argmin_c"], flush=True)
    # 4. out of sample
    oo = {"logistic_free": oos(s, yv, "logistic", {}, default_starts("logistic", {})),
          "power": oos(s, yv, "power", {}, default_starts("power", {}))}
    for m in [50, 100, 200, 500]:
        oo[f"logistic_mid{m}k"] = oos(s, yv, "logistic", {"mid22": m}, default_starts("logistic", {"mid22": m}))
    for c in [1.0, 2.0, 4.0, np.inf]:
        oo[f"nested_c{c}"] = oos(s, yv, "nested", {"c": c}, default_starts("nested", {"c": c}))
    o["oos_rmse_2011_22"] = oo
    print(yv, "oos", {k: round(v, 4) for k, v in oo.items()}, flush=True)
    res[yv] = o
json.dump(res, open(os.path.join(OUT, "v1460_flatten_test.json"), "w"), indent=1, default=str)
