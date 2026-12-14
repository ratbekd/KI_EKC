"""v14.42 checks: numbers added or confirmed in the consistency pass.

Usage: python3 ekc_v1442_checks.py <owid-co2-data.csv> [<prior_adoption_breadth_future_intensity.csv>]

1. Between-country slopes of mean log EI and CI on mean log income, all countries and
   high-income countries (median income > $15,000), as in ekc_estimation.py Panel B.
   Paper: 0.45 (0.04), -0.04 (0.02); high income EI 0.18 (0.20).
2. Annual first differences of ln(P/y) on d ln y with period constants (1966-89, 1990-2007,
   2008-22), standard errors clustered by country. Paper: -0.65 (0.20), drift +1.5% before 1990.
3. Benjamini-Hochberg q-values over the 18 breadth tests (optional second argument; the breadth
   table was cut from the paper, so run_all.sh skips this part).
"""
import sys
import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
d = d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")]
d = d.dropna(subset=["population", "gdp", "co2", "primary_energy_consumption"])
d = d[(d.co2 > 0) & (d.primary_energy_consumption > 0) & (d.year >= 1965)].copy()
d["y"] = d.gdp / d.population / 1000
d["lnEI"] = np.log(d.primary_energy_consumption / d.gdp)
d["lnCI"] = np.log(d.co2 / d.primary_energy_consumption)
d["lnPy"] = d.lnEI + d.lnCI
d = d.sort_values(["country", "year"])

print("1. Between-country slopes on mean ln y")
high = d[d.groupby("country").y.transform("median") > 15]
for name, df in [("All countries", d), ("High income", high)]:
    cm = df.groupby("country").agg(lnEI=("lnEI", "mean"), lnCI=("lnCI", "mean"),
                                   lny=("y", lambda v: np.log(v).mean()))
    for v in ["lnEI", "lnCI"]:
        X = np.column_stack([np.ones(len(cm)), cm.lny])
        b = np.linalg.lstsq(X, cm[v], rcond=None)[0]
        e = cm[v] - X @ b
        V = np.linalg.inv(X.T @ X) * (e @ e) / (len(cm) - 2)
        print(f"   {name} ({len(cm)} countries) {v}: {b[1]:.3f} ({np.sqrt(V[1, 1]):.3f})")

print("2. Annual first differences")
g = d.groupby("country")
d["dy"] = g.y.transform(lambda v: np.log(v).diff())
d["dp"] = g.lnPy.diff()
d["gap"] = g.year.diff()
x = d[d.gap == 1].dropna(subset=["dy", "dp"])
per = np.select([x.year <= 1989, x.year <= 2007], [0, 1], 2)
X = np.column_stack([x.dy, per == 0, per == 1, per == 2]).astype(float)
Y = x.dp.values
b = np.linalg.lstsq(X, Y, rcond=None)[0]
e = Y - X @ b
A = np.linalg.inv(X.T @ X)
M = np.zeros((4, 4))
for c in x.country.unique():
    m = (x.country == c).values
    s = X[m].T @ e[m]
    M += np.outer(s, s)
se = np.sqrt(np.diag(A @ M @ A))
for nm, bb, ss in zip(["d ln y", "drift 1966-89", "drift 1990-2007", "drift 2008-22"], b, se):
    print(f"   {nm}: {bb:.4f} ({ss:.4f})")

if len(sys.argv) > 2:
    print("3. BH over all 18 tests of Table S18")
    r = pd.read_csv(sys.argv[2])
    p = r.p.values
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for k in range(n - 1, -1, -1):
        prev = min(prev, p[o[k]] * n / (k + 1))
        q[o[k]] = prev
    r["q_all18"] = q
    print(r[["threshold_pct", "outcome", "horizon", "p", "q_all18"]].round(3).to_string(index=False))
