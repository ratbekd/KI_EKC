"""v14.60: power-hinge check with a country-cluster bootstrap (Online Appendix Table S15).
s_it = a_i + delta*t + A*max(z_it,0)^kappa,  z_it = ln y_it - mu + gamma*t,  t = year - 1990,
with country effects. kappa > 1: the decline is convex in distance to the moving threshold.
A ceiling within the data would push kappa below 1. Outcomes: ln(P/y), ln CI and ln EI (1965-2022),
breadth (1985-2022). 100 bootstrap draws over countries.
Writes output/v1460_power.json.
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 100
d0 = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
cols = ["low_carbon_share_elec", "nuclear_share_elec", "hydro_share_elec", "wind_share_elec", "solar_share_elec",
        "biofuel_share_elec", "other_renewables_share_elec"]
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))[["iso_code", "year"] + cols]
d0 = d0.merge(e, on=["iso_code", "year"], how="left")
d0["bio_other"] = d0.biofuel_share_elec.fillna(0) + d0.other_renewables_share_elec.fillna(0)
d0["breadth"] = sum((d0[c].fillna(0) >= 1).astype(int) for c in
                    ["nuclear_share_elec", "hydro_share_elec", "wind_share_elec", "solar_share_elec", "bio_other"])


def prep(s, yv):
    g = pd.factorize(s.iso_code)[0]
    return g, np.bincount(g), s[yv].values.astype(float), s.t.values.astype(float), s.lny.values


def ssr(p, g, cnt, y, t, x, full=False):
    mu, gam, lk = p
    F = np.maximum(x - mu + gam * t, 0) ** np.exp(lk)
    dm = lambda v: v - (np.bincount(g, v) / cnt)[g]
    X = np.column_stack([dm(t), dm(F)]); yy = dm(y)
    b, *_ = np.linalg.lstsq(X, yy, rcond=None)
    r = yy - X @ b
    return (float(r @ r), b) if full else float(r @ r)


def fit(args, starts):
    best = None
    for p0 in starts:
        r = minimize(ssr, p0, args=args, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


res = {}
rng = np.random.default_rng(20261211)
for yv, y0 in [("lnPy", 1965), ("lnCI", 1965), ("lnEI", 1965), ("breadth", 1985)]:
    s = d0[(d0.year >= y0) & d0[yv].notna() & d0.lny.notna()]
    if yv == "breadth":
        s = s[s.low_carbon_share_elec.notna()]
    s = s.reset_index(drop=True)
    args = prep(s, yv)
    starts = [[np.log(m), g, np.log(k)] for m in (1, 3, 10) for g in (0.02, 0.05) for k in (0.7, 2.0)]
    p = fit(args, starts)
    _, b = ssr(p, *args, full=True)
    z = s.lny.values - p[0] + p[1] * s.t.values
    o = {"n": int(len(s)), "N": int(s.iso_code.nunique()), "kappa": float(np.exp(p[2])), "gamma": float(p[1]),
         "threshold_1990_k": float(np.exp(p[0])), "threshold_2022_k": float(np.exp(p[0] - 32 * p[1])),
         "A": float(b[1]), "delta": float(b[0]), "share_above": float((z > 0).mean())}
    isos = s.iso_code.unique()
    by = {i: s[s.iso_code == i] for i in isos}
    D = []
    for _ in range(B):
        pick = rng.choice(isos, len(isos), replace=True)
        sb = pd.concat([by[i].assign(iso_code=f"{i}_{k}") for k, i in enumerate(pick)], ignore_index=True)
        pb = fit(prep(sb, yv), [list(p)])
        D.append([np.exp(pb[2]), np.exp(pb[0] - 32 * pb[1]), pb[1]])
    D = np.array(D)
    o["boot_se"] = {"kappa": float(D[:, 0].std()), "gamma": float(D[:, 2].std())}
    o["boot_p05_p95"] = {"kappa": [float(x) for x in np.percentile(D[:, 0], [5, 95])],
                         "threshold_2022_k": [float(x) for x in np.percentile(D[:, 1], [5, 95])]}
    o["share_kappa_gt1"] = float((D[:, 0] > 1).mean())
    res[yv] = o
    print(yv, json.dumps(o), flush=True)
json.dump(res, open(os.path.join(OUT, "v1460_power.json"), "w"), indent=1)
