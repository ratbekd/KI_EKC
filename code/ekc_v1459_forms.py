"""v14.59 follow-up 3: which functional form fits the S-shape best?

For each outcome s_it:  s_it = a(_i) + delta*t + A*F(z_it) + e_it,  z_it = ln y_it - mu + gamma*t,
t = year - 1990, so the threshold m_t = mu - gamma*t moves down over time. Forms F:
  logistic     1/(1+exp(-z/tau))            symmetric S, flat part on both sides
  gompertz     exp(-exp(-z/tau))            asymmetric S, slow late approach to the ceiling
  hinge        max(z,0)                     zero below a threshold, linear above, no ceiling
  power        max(z,0)^kappa               hinge with curvature, no ceiling
  exponential  exp(z/tau)                   convex in distance, no ceiling (mu absorbed into A)
  linear       z (no threshold)             benchmark
Across countries: common constant. Within: country effects. Linear parameters are
concentrated out; nonlinear ones by Nelder-Mead from several starts.
Outcomes: ln(P/y) and ln CI (1965-2022); breadth (5 technologies at >=1% of electricity) and
low-carbon share of electricity (1985-2022).
Fit: AIC/BIC (treating obs as independent, so differences overstate precision),
out-of-sample RMSE for 2011-2022 from a fit on years up to 2010, and (across) 5-fold
country cross-validation. Flat part: 2022 income where F reaches 90% of its ceiling.
Writes output/v1459_forms.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
d0 = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
cols = ["low_carbon_share_elec", "nuclear_share_elec", "hydro_share_elec", "wind_share_elec", "solar_share_elec",
        "biofuel_share_elec", "other_renewables_share_elec"]
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year"] + cols]
d0 = d0.merge(e, on=["iso_code", "year"], how="left")
d0["bio_other"] = d0.biofuel_share_elec.fillna(0) + d0.other_renewables_share_elec.fillna(0)
d0["breadth"] = sum((d0[c].fillna(0) >= 1).astype(int) for c in
                    ["nuclear_share_elec", "hydro_share_elec", "wind_share_elec", "solar_share_elec", "bio_other"])
d0["lc"] = d0.low_carbon_share_elec
d0 = d0[d0.year >= 1965]

FORMS = {
    "logistic": (lambda z, q: 1 / (1 + np.exp(-np.clip(z / q[0], -50, 50))), 1),
    "gompertz": (lambda z, q: np.exp(-np.exp(-np.clip(z / q[0], -30, 50))), 1),
    "hinge": (lambda z, q: np.maximum(z, 0), 0),
    "power": (lambda z, q: np.maximum(z, 0) ** q[0], 1),
    "exponential": (lambda z, q: np.exp(np.clip(z / q[0], -50, 30)), 1),
    "linear": (lambda z, q: z, 0),
}


def unpack(form, p):
    if form == "linear":
        return 0.0, 0.0, []
    if form == "exponential":
        return 0.0, p[0], [np.exp(p[1])]
    q = [np.exp(p[2])] if FORMS[form][1] else []
    return p[0], p[1], q


def design(s, form, p):
    mu, gam, q = unpack(form, p)
    z = s.lny.values - mu + gam * s.t.values
    return FORMS[form][0](z, q)


class Fitter:
    def __init__(self, s, yv, within):
        self.s, self.yv, self.within = s.reset_index(drop=True), yv, within
        self.g = pd.factorize(self.s.iso_code)[0]
        self.cnt = np.bincount(self.g)
        self.y = self.s[yv].values.astype(float)
        self.t = self.s.t.values.astype(float)

    def dm(self, v):
        return v - (np.bincount(self.g, v) / self.cnt)[self.g]

    def ols(self, F):
        if self.within:
            X = np.column_stack([self.dm(self.t), self.dm(F)]); y = self.dm(self.y)
        else:
            X = np.column_stack([np.ones_like(F), self.t, F]); y = self.y
        if not np.all(np.isfinite(X)):
            return np.inf, None
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        return float(r @ r), b

    def ssr(self, form, p):
        return self.ols(design(self.s, form, p))[0]


def starts(form):
    mus = [np.log(m) for m in (3, 10, 30)]
    gs = [0.0, 0.03, 0.08]
    if form == "linear":
        return [None]
    if form == "hinge":
        return [[m, g] for m in mus for g in gs]
    if form == "exponential":
        return [[g, np.log(t)] for g in gs for t in (0.5, 1.0, 2.0)]
    if form == "power":
        return [[m, g, np.log(k)] for m in mus for g in gs for k in (0.5, 2.0)]
    return [[m, g, np.log(t)] for m in mus for g in gs for t in (0.3, 1.0)]


def fit(F, form, init=None):
    if form == "linear":
        return np.array([]), F.ssr(form, [])
    best = None
    for p0 in ([init] if init is not None else starts(form)):
        r = minimize(lambda p: F.ssr(form, p), p0, method="Nelder-Mead",
                     options={"maxiter": 3000, "xatol": 1e-5, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def predict(train, test, form, p, within):
    Ftr = Fitter(train, train.columns[0] if False else YV, within)
    ss, b = Ftr.ols(design(Ftr.s, form, p))
    Fte = design(test, form, p)
    if within:
        a = pd.Series(Ftr.y - b[0] * Ftr.t - b[1] * design(Ftr.s, form, p)).groupby(Ftr.s.iso_code.values).mean()
        keep = test.iso_code.isin(a.index).values
        yhat = a.reindex(test.iso_code).values + b[0] * test.t.values + b[1] * Fte
    else:
        keep = np.ones(len(test), bool)
        yhat = b[0] + b[1] * test.t.values + b[2] * Fte
    r = test[YV].values - yhat
    return r[keep]


def flat_point(form, p):
    """2022 income (k$) where F reaches 90% of its ceiling; None if no ceiling."""
    if form not in ("logistic", "gompertz"):
        return None
    mu, gam, q = unpack(form, p)
    z90 = q[0] * (np.log(9) if form == "logistic" else -np.log(-np.log(0.9)))
    return float(np.exp(mu - 32 * gam + z90)), float(np.exp(mu - 32 * gam)), z90


res = {}
rng = np.random.default_rng(20261211)
for YV, y0 in [("lnPy", 1965), ("lnCI", 1965), ("breadth", 1985), ("lc", 1985)]:
    s = d0[(d0.year >= y0) & d0[YV].notna() & d0.lny.notna()].copy()
    if YV in ("breadth", "lc"):
        s = s[s.low_carbon_share_elec.notna()]
    s = s.reset_index(drop=True)
    res[YV] = {"n": int(len(s)), "N": int(s.iso_code.nunique())}
    isos = s.iso_code.unique()
    fold = dict(zip(isos, rng.permutation(len(isos)) % 5))
    for within in (False, True):
        key = "within" if within else "across"
        F = Fitter(s, YV, within)
        n = len(s)
        nfe = s.iso_code.nunique() if within else 1
        out = {}
        for form in FORMS:
            p, ssr = fit(F, form)
            _, b = F.ols(design(F.s, form, p))
            k = len(p) + nfe + 2
            o = {"params": [float(x) for x in p], "A": float(b[-1]), "delta": float(b[-2]), "ssr": ssr, "k": int(k),
                 "aic": float(n * np.log(ssr / n) + 2 * k), "bic": float(n * np.log(ssr / n) + k * np.log(n))}
            if form != "linear":
                mu, gam, q = unpack(form, p)
                z = s.lny.values - mu + gam * s.t.values
                o.update({"gamma": float(gam), "threshold_2022_k": float(np.exp(mu - 32 * gam)) if form != "exponential" else None,
                          "share_above_threshold": float((z > 0).mean()) if form != "exponential" else None, "q": [float(x) for x in q]})
            fp = flat_point(form, p)
            if fp:
                z = s.lny.values - unpack(form, p)[0] + unpack(form, p)[1] * s.t.values
                o["flat90_2022_k"] = fp[0]
                o["share_obs_past_flat90"] = float((z > fp[2]).mean())
            # time holdout
            tr, te = s[s.year <= 2010], s[s.year > 2010]
            Ftr = Fitter(tr, YV, within)
            ptr, _ = fit(Ftr, form, init=list(p) if len(p) else None)
            r = predict(tr, te, form, ptr, within)
            o["rmse_2011_22"] = float(np.sqrt(np.mean(r ** 2)))
            if not within:
                rr = []
                for f in range(5):
                    trc = s[s.iso_code.map(fold) != f]; tec = s[s.iso_code.map(fold) == f]
                    pc, _ = fit(Fitter(trc, YV, False), form, init=list(p) if len(p) else None)
                    rr.append(predict(trc, tec, form, pc, False))
                o["rmse_country_cv"] = float(np.sqrt(np.mean(np.concatenate(rr) ** 2)))
            out[form] = o
            print(YV, key, form, {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in o.items() if k_ != "params"}, flush=True)
        res[YV][key] = out
json.dump(res, open(os.path.join(OUT, "v1459_forms.json"), "w"), indent=1)
