"""v14.61 referee round, supplement to ekc_v1461_referee2.py: rows for main Tables 3 and 4.
(a) 90 per cent intervals (1,000 draws from the robust covariance) for the 1990 median threshold of the long-difference fits;
(b) the cost-index estimator of ekc_v1461_referee2.py Part C with country-clustered draws, as in the other rows of Table 4,
    and its agreement with the headline sign of each country's margin. Reads output/v1461_referee2.json.
Writes output/v1461_referee2b.json."""
import sys, os, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_v1461_common import fit_levels, current_margin, sp, lam
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"; OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
rng = np.random.default_rng(146123); q90 = lambda a: [float(np.nanpercentile(a, 5)), float(np.nanpercentile(a, 95))]
d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv")); d = d[d.year >= 1965].reset_index(drop=True)
res = {}
pm = lambda a, b: d[(d.year >= a) & (d.year <= b)].groupby("iso_code")[["lny", "lnPy"]].mean()
LD = pm(1990, 1994).join(pm(2018, 2022), lsuffix="1", rsuffix="2").dropna()
lhs, ly1, ly2 = (LD.lnPy2 - LD.lnPy1).values, LD.lny1.values, LD.lny2.values
for const in (False, True):
    fq = lambda q: -q[0] * sp(ly2 - q[1] + q[2] * 30) + q[0] * sp(ly1 - q[1] + q[2] * 2) + (q[3] * 28 if const else 0)
    rq = lambda q: lhs - fq(q); bb = None
    for th0 in (0.8, 1.5, 2.5):
        for mu0 in (np.log(10), np.log(40)):
            r = least_squares(rq, [th0, mu0, 0.02] + ([0.0] if const else []), x_scale="jac", max_nfev=40000)
            if bb is None or r.cost < bb.cost: bb = r
    q = bb.x; e = rq(q); h = 1e-6 * np.maximum(1, np.abs(q))
    J = np.column_stack([(rq(q + h[k] * np.eye(len(q))[k]) - rq(q - h[k] * np.eye(len(q))[k])) / (2 * h[k]) for k in range(len(q))])
    Ai = np.linalg.pinv(J.T @ J); V = Ai @ (J.T * e ** 2) @ J @ Ai * len(e) / (len(e) - len(q))
    D = rng.multivariate_normal(q, (V + V.T) / 2, 1000)
    res["ld_const" if const else "ld_noconst"] = {"thr1990": float(np.exp(q[1])), "thr1990_ci90": q90(np.exp(D[:, 1]))}
R = json.load(open(os.path.join(OUT, "v1461_referee2.json"))); C = R["C"]; qc = np.array(C["p"])
# rebuild the country-clustered covariance from the reported standard errors is not possible; refit for the covariance
import openpyxl
wb = openpyxl.load_workbook(os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx"), read_only=True, data_only=True)
wind = {}
for r in wb["Fig 2.11"].iter_rows(values_only=True):
    r = [c for c in r if c is not None]
    if len(r) >= 2 and isinstance(r[0], (int, float)) and 1980 < r[0] < 2030 and isinstance(r[1], float): wind[int(r[0])] = float(r[1])
rows = [[c for c in r if c is not None] for r in wb["Fig 1.5"].iter_rows(values_only=True)]
pv = [r for r in rows if r and r[0] == "Solar photovoltaic"][2][1:]; solar = {2010 + i: float(v) for i, v in enumerate(pv)}
mod = pd.read_csv(os.path.join(DATA, "owid_solar_pv_module_costs.csv")); mod = mod[mod.Entity == "World"].set_index("Year")["Unit cost"]
for yr in range(1976, 2010): solar[yr] = solar[2010] * mod[yr] / mod[2010]
yrs = sorted(set(wind) & set(solar)); lnC = pd.Series({y: 0.5 * (np.log(wind[y]) + np.log(solar[y])) for y in yrs}); dlnC = lnC - lnC[1990]
sc = d[(d.year >= 1990) & (d.year <= 2022)].copy(); sc["c"] = sc.year.map(dlnC); sc = sc.dropna(subset=["c"]).reset_index(drop=True)
gi = pd.factorize(sc.iso_code)[0]; cg = np.bincount(gi); dm = lambda v: v - (np.bincount(gi, v) / cg)[gi]
yy = dm(sc.lnPy.values); xc, cc = sc.lny.values, sc.c.values
rc = lambda q: yy - dm(-q[0] * np.exp(q[2]) * sp((xc - q[1] - q[3] * cc) / np.exp(q[2])))
e = rc(qc); h = 1e-6 * np.maximum(1, np.abs(qc))
J = np.column_stack([(rc(qc + h[j] * np.eye(4)[j]) - rc(qc - h[j] * np.eye(4)[j])) / (2 * h[j]) for j in range(4)])
A = np.linalg.pinv(J.T @ J); Sg = np.column_stack([np.bincount(gi, J[:, j] * e) for j in range(4)]); G = cg.size
Vc = A @ (Sg.T @ Sg) @ A * G / (G - 1)
s22 = d[d.year == 2022].reset_index(drop=True); x22, pop = s22.lny.values, s22.population.values
Fh = fit_levels(d, "logit_free", se=False); Mh = current_margin("logit_free", Fh["p"], x22, 32.0, 0.022)
GY = 0.022


def stats(q, rate):
    tau = np.exp(q[2]); gam = q[3] * rate
    M = q[0] * lam((x22 - q[1] - q[3] * dlnC[2022]) / tau) * (GY + gam) - GY
    yg = np.exp(np.linspace(np.log(0.2), np.log(500), 4000)); Mg = q[0] * lam((np.log(yg) - q[1] - q[3] * dlnC[2022]) / tau) * (GY + gam) - GY
    pos = np.nonzero(Mg > 0)[0]; ycr = float(yg[pos[0]]) if len(pos) else np.inf
    s_ = np.arange(0, 300, 0.05); u = np.log(5.0) - q[1] - q[3] * dlnC[2022] + (GY + gam) * s_
    Mw = q[0] * lam(u / tau) * (GY + gam) - GY; pw = np.nonzero(Mw > 0)[0]
    return M, ycr, (float(s_[pw[0]]) if len(pw) else np.inf)


DR = rng.multivariate_normal(qc, (Vc + Vc.T) / 2, 1000)
for lab in ("rate9022", "rate1022"):
    rate = C["rate_cost_decline_1990_2022"] if lab == "rate9022" else C["rate_cost_decline_2010_2022"]
    M, ycr, w = stats(qc, rate); Y, S, W = [], [], []
    for pp in DR:
        Mi, yi, wi = stats(pp, rate); Y.append(yi); S.append((Mi > 0).mean()); W.append(wi)
    res["cost_" + lab] = {"y_cross": ycr, "share_pos": float((M > 0).mean()), "agree": float(((M > 0) == (Mh > 0)).mean()),
                          "pop_nonpos": float(pop[M <= 0].sum() / pop.sum()), "wait": w,
                          "ci90": {"y_cross": q90(Y), "share_pos": q90(S), "wait": q90(W)}, "se_country": list(map(float, np.sqrt(np.diag(Vc))))}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "v1461_referee2b.json"), "w"), indent=1)
