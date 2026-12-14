"""Online Appendix Table S21: income gradients under alternative renewable-electricity accounting.

Usage: python3 ekc_v1442_energy_accounting.py <owid-co2-data.csv> <owid-energy-data.csv> <output_dir>

Direct-equivalent adjustment: Q_adj(eta) = Q_sub - (1/eta - 1) * (hydro + wind + solar electricity), all in TWh,
where Q_sub is legacy substitution-method primary energy. Sample: 2000-2022, positive GDP, population, CO2 and
legacy energy, nonmissing hydro, wind and solar generation, and Q_adj > 0 for every eta (3,475 observations,
159 countries). Outcome ln(Q/GDP); regressor ln(GDP per person). Cross-country: pooled with year effects.
Within-country: country and year effects. Standard errors clustered by country.
Rebuilds reference_results/energy_accounting_sensitivity.csv of the author's v14.32 archive (no script was kept there).
"""
import sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

co2, energy, out = sys.argv[1], sys.argv[2], sys.argv[3]
c = pd.read_csv(co2)
c = c[c.iso_code.notna() & ~c.iso_code.astype(str).str.startswith("OWID")]
e = pd.read_csv(energy)[["iso_code", "year", "hydro_electricity", "wind_electricity", "solar_electricity"]]
d = c.merge(e, on=["iso_code", "year"], how="left")
d = d[(d.year >= 2000) & (d.year <= 2022)]
d = d.dropna(subset=["gdp", "population", "co2", "primary_energy_consumption",
                     "hydro_electricity", "wind_electricity", "solar_electricity"])
d = d[(d.gdp > 0) & (d.population > 0) & (d.co2 > 0) & (d.primary_energy_consumption > 0)].copy()
G = d.hydro_electricity + d.wind_electricity + d.solar_electricity
etas = [0.33, 0.38, 0.40, 0.45]
Q = {"Legacy substitution": d.primary_energy_consumption}
for eta in etas:
    Q[f"Direct equivalent {eta:.0%}"] = d.primary_energy_consumption - (1 / eta - 1) * G
d = d[np.column_stack([q > 0 for q in Q.values()]).all(axis=1)].copy()
d["ln_y"] = np.log(d.gdp / d.population)
rows = []
for name, q in Q.items():
    d["ln_EI"] = np.log(q.loc[d.index] * 1e9 / d.gdp)
    d["ln_CI"] = np.log(d.co2 / q.loc[d.index])
    d["ln_PGDP"] = np.log(d.co2 / d.gdp)
    for dep in ["ln_EI", "ln_CI", "ln_PGDP"]:
        for design, f in [("pooled_year_FE", f"{dep} ~ ln_y + C(year)"),
                          ("country_year_FE", f"{dep} ~ ln_y + C(year) + C(iso_code)")]:
            r = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.iso_code)[0]})
            rows.append(dict(energy_definition=name, outcome=dep, design=design, coefficient=r.params["ln_y"],
                             se=r.bse["ln_y"], p=r.pvalues["ln_y"], N=len(d), countries=d.iso_code.nunique()))
res = pd.DataFrame(rows)
res.to_csv(f"{out}/v1442_energy_accounting_sensitivity.csv", index=False)
print(res[res.outcome == "ln_EI"].round(3).to_string(index=False))
