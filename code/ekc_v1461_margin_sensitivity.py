"""v14.61: the current margin across estimators, the waiting time as a scenario, the population share,
and the small-spending approximation (gap comments 3, 7, the population correction and request 5).

Part A  Current-margin sensitivity. For each specification: the income at which the current margin is zero
        in 2022 (g = 0.022), the share of countries with a positive margin in 2022, agreement of each country's
        sign with the headline (levels, tau free), the share of world population living in countries with a
        non-positive margin, and the wait of a $5,000 country growing at 2.2 per cent. 90 per cent intervals
        from 1,000 draws of the parameters from their estimated (country-clustered or robust) distribution.
        Specifications: levels tau free (headline); levels tau = 1; levels tau free with year effects (margin
        from the activation part, and adding the 1990-2022 trend of the estimated year effects); levels tau = 1
        with a common trend outside the activation function; power hinge; long differences tau = 1 without and
        with a common constant (net of the constant); levels tau free fitted to 1965-2009 only.
Part B  Waiting-time scenarios: wait of a $5,000 country (2022) by income growth (1, 2.2, 3, 4 per cent) and
        future threshold decline (0.5, 1, 1.5, 2 times the fitted gamma), with the same 1,000 parameter draws as Part A (median and
        90 per cent interval), for levels tau free and tau = 1.
Part C  Population: share of 2022 population in countries with M_i <= 0, and the emissions-weighted mean of
        n_i - M_i (growth of world emissions implied by the current margins and 2010-22 population growth).
Part D  Exact resource constraint: y = c + nu * Theta * E[(c - r)_+], log thresholds logistic(m_t, tau),
        thresholds held fixed as nu varies (costs scale with nu). nu is calibrated so that abatement spending is
        1, 2, 5 or 10 per cent of income at $40,000 in 2022. Recomputes the 2022 zero-margin income and the
        $5,000 wait with consumption in place of income.
Writes output/v1461_margin_sensitivity.json.
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares, brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_v1461_common import fit_levels, current_margin, wait_years, crossing_income, sp, lam, Demean, gamma_of

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
ND = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
GY = 0.022
rng = np.random.default_rng(14612)
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[d.year >= 1965].reset_index(drop=True)
s22 = d[d.year == 2022].reset_index(drop=True)
x22, t22, pop22 = s22.lny.values, 32.0, s22.population.values


def draws(p, V, n=ND):
    V = (V + V.T) / 2
    return rng.multivariate_normal(p, V, n, check_valid="ignore")


def year_effect_trend(s, spec, p):
    """1990-2022 slope of the year effects in the two-way model at parameters p (negative = falling)."""
    from ekc_v1461_common import model_fn
    f, _ = model_fn(spec); v = s.lnPy.values - f(p, s.lny.values, s.t.values.astype(float))
    g = pd.factorize(s.iso_code)[0]; h = pd.factorize(s.year)[0]; a = np.zeros(g.max() + 1); dt = np.zeros(h.max() + 1)
    for _ in range(300):
        a = np.bincount(g, v - dt[h]) / np.bincount(g); dt = np.bincount(h, v - a[g]) / np.bincount(h)
    yrs = pd.factorize(s.year)[1].values; m = yrs >= 1990
    return float(np.polyfit(yrs[m], dt[m], 1)[0])


# ---------------- long differences (tau = 1)
pm = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnPy"]].mean()
LD = pm(1990, 1994).join(pm(2018, 2022), lsuffix="1", rsuffix="2").dropna()
lhs, ly1, ly2 = (LD.lnPy2 - LD.lnPy1).values, LD.lny1.values, LD.lny2.values


def fit_ld(const):
    fq = lambda q: -q[0] * sp(ly2 - q[1] + q[2] * 30) + q[0] * sp(ly1 - q[1] + q[2] * 2) + (q[3] * 28 if const else 0)
    rq = lambda q: lhs - fq(q); bb = None
    for th0 in (0.8, 1.5, 2.5):
        for mu0 in (np.log(10), np.log(40)):
            r = least_squares(rq, [th0, mu0, 0.02] + ([0.0] if const else []), x_scale="jac", max_nfev=40000)
            if bb is None or r.cost < bb.cost: bb = r
    q = bb.x; e = rq(q); h = 1e-6 * np.maximum(1, np.abs(q))
    J = np.column_stack([(rq(q + h[k] * np.eye(len(q))[k]) - rq(q - h[k] * np.eye(len(q))[k])) / (2 * h[k]) for k in range(len(q))])
    Ai = np.linalg.pinv(J.T @ J); V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(q))
    return q, V


# A specification is (name, spec for margin functions, params, V, extra common decline function)
specs = []
F = {}
F["levels_free"] = fit_levels(d, "logit_free"); specs.append(("levels_free", "logit_free", F["levels_free"]["p"], F["levels_free"]["V"], None))
F["levels_tau1"] = fit_levels(d, "logit_tau1"); specs.append(("levels_tau1", "logit_tau1", F["levels_tau1"]["p"], F["levels_tau1"]["V"], None))
F["levels_free_yfe"] = fit_levels(d, "logit_free", year_fe=True)
specs.append(("levels_free_yfe_activation", "logit_free", F["levels_free_yfe"]["p"], F["levels_free_yfe"]["V"], None))
ye = year_effect_trend(d, "logit_free", F["levels_free_yfe"]["p"])
specs.append(("levels_free_yfe_plus_trend", "logit_free", F["levels_free_yfe"]["p"], F["levels_free_yfe"]["V"], -ye))
F["levels_tau1_trend"] = fit_levels(d, "logit_tau1_trend"); specs.append(("levels_tau1_common_trend", "logit_tau1_trend", F["levels_tau1_trend"]["p"], F["levels_tau1_trend"]["V"], None))
F["power"] = fit_levels(d, "power"); specs.append(("power_hinge", "power", F["power"]["p"], F["power"]["V"], None))
q0, V0 = fit_ld(False); specs.append(("ld_noconst", "logit_tau1", q0, V0, None))
q1, V1 = fit_ld(True); specs.append(("ld_const_net", "logit_tau1_trend", np.array([q1[0], q1[1], q1[2], q1[3]]), V1, None))
F["pre2010"] = fit_levels(d[d.year <= 2009], "logit_free"); specs.append(("levels_free_1965_2009", "logit_free", F["pre2010"]["p"], F["pre2010"]["V"], None))
# note: in logit_tau1_trend the common term enters as -delta*t, so the margin adds delta; for the LD constant
# (an upward drift +delta*28 in ln(P/y)) this is the same convention with delta = q1[3] -> margin adds -q1[3]
# handled below by flipping the sign of the fourth parameter.
specs[-2] = ("ld_const_net", "logit_tau1_trend", np.array([q1[0], q1[1], q1[2], -q1[3]]), V1, None)


def stats_for(spec, p, extra):
    M = current_margin(spec, p, x22, t22, GY) + (extra or 0.0)
    yy = np.exp(np.linspace(np.log(0.2), np.log(500), 4000))
    Mg = current_margin(spec, p, np.log(yy), 32.0, GY) + (extra or 0.0)
    pos = np.nonzero(Mg > 0)[0]; yts = float(yy[pos[0]]) if len(pos) else np.inf
    w = wait_extra(spec, p, extra)
    return M, yts, w


def wait_extra(spec, p, extra, y0=5.0, g=GY, k=1.0, horizon=300):
    gam = gamma_of(spec, p); gf = k * gam
    u0 = np.log(y0) - p[1] + gam * 32
    s = np.arange(0, horizon + 1e-9, 0.05); u = u0 + (g + gf) * s
    from ekc_v1461_common import H_of
    H, ex = H_of(spec, p, u)
    M = H * (g + gf) + ex + (extra or 0.0) - g
    pos = np.nonzero(M > 0)[0]
    return float(s[pos[0]]) if len(pos) else np.inf


res = {"A": {}, "fits": {k: {"p": [float(v) for v in F[k]["p"]], "se": [float(v) for v in np.sqrt(np.diag(F[k]["V"]))], "names": F[k]["names"]} for k in F},
       "ld": {"noconst": [float(v) for v in q0], "const": [float(v) for v in q1]}, "year_effect_trend": ye}
M_head = None
DRAWS = {}  # parameter draws of Part A, reused in Part B so that both report the same interval for the same wait
for name, spec, p, V, extra in specs:
    M, yts, w = stats_for(spec, p, extra)
    if M_head is None: M_head = M
    o = {"y_cross_2022": yts, "share_pos_2022": float((M > 0).mean()), "agree_with_headline": float(((M > 0) == (M_head > 0)).mean()),
         "pop_share_nonpos": float(pop22[M <= 0].sum() / pop22.sum()), "wait_5k": w, "popw_mean_M": float(np.average(M, weights=pop22))}
    DR = draws(p, V); DRAWS[name] = DR; Y, S, Wt = [], [], []
    for pp in DR:
        try:
            Mi, yi, wi = stats_for(spec, pp, extra)
        except Exception:
            continue
        Y.append(yi); S.append((Mi > 0).mean()); Wt.append(wi)
    q = lambda a: [float(np.nanpercentile(np.array(a, float), 5)), float(np.nanpercentile(np.array(a, float), 95))]
    o["ci90"] = {"y_cross_2022": q(Y), "share_pos_2022": q(S), "wait_5k": q(Wt)}
    res["A"][name] = o
    print(name, json.dumps(o), flush=True)

# ---------------- Part B: scenario grid
res["B"] = {}
for name, spec in [("levels_free", "logit_free"), ("levels_tau1", "logit_tau1")]:
    p, V = F[name]["p"], F[name]["V"]; DR = DRAWS[name]; grid = {}
    for g in (0.01, 0.022, 0.03, 0.04):
        for k in (0.5, 1.0, 1.5, 2.0):
            pt = wait_extra(spec, p, None, g=g, k=k)
            ws = np.array([wait_extra(spec, pp, None, g=g, k=k) for pp in DR])
            grid[f"g{g}_k{k}"] = {"point": pt, "median": float(np.median(ws)), "p05": float(np.percentile(ws, 5)), "p95": float(np.percentile(ws, 95)),
                                  "share_never_300": float(np.mean(~np.isfinite(ws)))}
    res["B"][name] = grid
    print(name, json.dumps({k: (v["point"], round(v["p05"], 1), round(v["p95"], 1)) for k, v in grid.items()}), flush=True)

# ---------------- Part C: population and the global-emissions condition
s10 = d[d.year == 2010].set_index("iso_code"); s22i = s22.set_index("iso_code")
n_i = (np.log(s22i.population) - np.log(s10.population.reindex(s22i.index))) / 12
co2_22 = s22i.co2
Mh = pd.Series(M_head, index=s22i.index)
ok = n_i.notna()
res["C"] = {"pop_share_M_nonpos": float(pop22[M_head <= 0].sum() / pop22.sum()),
            "popw_mean_M": float(np.average(M_head, weights=pop22)),
            "emissions_weighted_n_minus_M": float(np.average((n_i - Mh)[ok], weights=co2_22[ok])),
            "emissions_weighted_M": float(np.average(Mh[ok], weights=co2_22[ok])),
            "emissions_weighted_n": float(np.average(n_i[ok], weights=co2_22[ok]))}
print("C", res["C"], flush=True)

# ---------------- Part D: exact resource constraint
th, mu, tau, gam = F["levels_free"]["p"][0], F["levels_free"]["p"][1], np.exp(F["levels_free"]["p"][2]), F["levels_free"]["p"][3]
wgrid = np.linspace(-25, 25, 20001); dw = wgrid[1] - wgrid[0]


def spend_per_nu(c, m):
    """Theta * E[(c - r)_+] with ln r ~ logistic(m, tau); in thousand $."""
    z = (wgrid - m) / tau; f = np.exp(-z) / (tau * (1 + np.exp(-z)) ** 2)
    return th * np.sum(np.maximum(c - np.exp(wgrid), 0) * f) * dw


def cons(y, t, nu):
    m = mu - gam * t
    return y if nu == 0 else brentq(lambda c: c + nu * spend_per_nu(c, m) - y, 1e-9, y)


def lnI(c, t):
    return -th * tau * sp((np.log(c) - mu + gam * t) / tau)


def margin_exact(y, t, nu, g=GY, h=0.01):
    """-(d ln P/dt) along a path with income growing at g, central difference."""
    def lnP(s):
        yy = y * np.exp(g * s); return np.log(yy) + lnI(cons(yy, t + s, nu), t + s)
    return -(lnP(h) - lnP(-h)) / (2 * h)


res["D"] = {}
for share in (0.0, 0.01, 0.02, 0.05, 0.10):
    if share == 0:
        nu = 0.0
    else:
        nu = brentq(lambda v: (40 - cons(40, 32, v)) / 40 - share, 1e-8, 50)
    yy = np.exp(np.linspace(np.log(2), np.log(60), 400)); Mg = np.array([margin_exact(v, 32, nu) for v in yy])
    pos = np.nonzero(Mg > 0)[0]; yc = float(yy[pos[0]]) if len(pos) else np.inf
    # wait of a $5,000 country
    s_ = 0.0; wt = np.inf
    while s_ <= 120:
        if margin_exact(5 * np.exp(GY * s_), 32 + s_, nu) > 0: wt = s_; break
        s_ += 0.25
    sh5 = (5 - cons(5, 32, nu)) / 5
    res["D"][f"share_{share}"] = {"nu": float(nu), "y_cross_2022": yc, "wait_5k": float(wt), "spending_share_at_5k": float(sh5),
                                  "margin_at_40k": float(margin_exact(40, 32, nu)), "margin_at_10k": float(margin_exact(10, 32, nu))}
    print("D", share, res["D"][f"share_{share}"], flush=True)
json.dump(res, open(os.path.join(OUT, "v1461_margin_sensitivity.json"), "w"), indent=1, default=float)
