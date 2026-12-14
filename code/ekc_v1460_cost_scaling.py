"""Do clean-power costs rise with national income? (v14.60, cost scaling xi)

The model lets the cost of an abatement activity scale with national income, g = g~ y^xi.
The adoption hazard implies xi - phi of 0.64 to 0.88. This script estimates xi directly from
IRENA (2024) country installed costs (2023 USD/kW):
  wind: Fig 2.5 (15 main markets, 1984-2023) and Fig 2.6 (smaller markets, 2010-2023)
  utility-scale solar PV: Fig 3.4 (2010-2023); cost components by country: Fig 3.7 (2018, 2023)
Regression: ln cost_it = b_t + xi ln y_it + e_it, year effects, SEs clustered by country.
Income y: OWID GDP per person (2011 int. $), the paper's income measure; years after 2022 use
the 2022 value. Costs are in US dollars at market rates; the PPP version divides by the PWT 10.01
price level of investment (pl_i), carried forward after 2019, so that cost and income are in the
same real units, as in the model.
Usage: python3 ekc_v1460_cost_scaling.py DATA_DIR OUT_DIR
"""
import sys, os, json
import numpy as np, pandas as pd, pycountry
import statsmodels.formula.api as smf

DATA, OUT = sys.argv[1], sys.argv[2]
XL = os.path.join(DATA, "IRENA-RenPwrGenCosts-2023.xlsx")
FIX = {"Republic of Korea": "KOR", "Russian Federation": "RUS", "Viet Nam": "VNM", "Turkey": "TUR",
       "Türkiye": "TUR", "Iran": "IRN", "United Kingdom": "GBR", "United States": "USA"}

def iso(n):
    n = str(n).strip()
    if n in FIX: return FIX[n]
    try: return pycountry.countries.lookup(n).alpha_3
    except LookupError: return pycountry.countries.search_fuzzy(n)[0].alpha_3

def block(sheet):
    x = pd.read_excel(XL, sheet_name=sheet, header=None)
    for r in range(len(x)):
        if pd.to_numeric(x.iloc[r], errors="coerce").between(1980, 2030).sum() >= 5: break
    yc = [c for c in x.columns if 1980 <= (pd.to_numeric(x.iloc[r, c], errors="coerce") or 0) <= 2030]
    nc = max(c for c in x.columns if c < yc[0] and x.iloc[r+1:, c].map(lambda v: isinstance(v, str)).any())
    rows = []
    for rr in range(r+1, len(x)):
        nm = x.iloc[rr, nc]
        if not isinstance(nm, str): continue
        for c in yc:
            v = pd.to_numeric(x.iloc[rr, c], errors="coerce")
            if pd.notna(v): rows.append((iso(nm), int(x.iloc[r, c]), float(v)))
    return pd.DataFrame(rows, columns=["iso", "year", "cost"])

# income and price level
co2 = pd.read_csv(os.path.join(DATA, "owid-co2-data.csv"), usecols=["iso_code", "year", "gdp", "population"])
co2 = co2[co2.iso_code.notna() & ~co2.iso_code.str.startswith("OWID")].dropna()
co2["lny"] = np.log(co2.gdp / co2.population / 1000)
inc = co2.rename(columns={"iso_code": "iso"})[["iso", "year", "lny"]]
last = inc[inc.year == inc.groupby("iso").year.transform("max")]
ext = pd.concat([last.assign(year=yy) for yy in range(2019, 2024)])
inc = pd.concat([inc, ext]).drop_duplicates(["iso", "year"], keep="first")
pwt = pd.read_csv(os.path.join(DATA, "pwt1001.csv"), usecols=["isocode", "year", "pl_i"]).dropna()
pwt = pwt.rename(columns={"isocode": "iso"})
pl19 = pwt[pwt.year == 2019]
pwt = pd.concat([pwt] + [pl19.assign(year=yy) for yy in range(2020, 2024)])

def prep(df):
    df = df.merge(inc, on=["iso", "year"]).merge(pwt, on=["iso", "year"], how="left")
    df["lnc"] = np.log(df.cost)
    df["lnc_ppp"] = df.lnc - np.log(df.pl_i)
    return df

def reg(df, dep, extra=""):
    d = df.dropna(subset=[dep, "lny"])
    m = smf.ols(f"{dep} ~ lny + C(year){extra}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.iso)[0]})
    return dict(b=round(m.params["lny"], 3), se=round(m.bse["lny"], 3), n=int(m.nobs), countries=int(d.iso.nunique()))

wind = pd.concat([block("Fig 2.5"), block("Fig 2.6")]).groupby(["iso", "year"], as_index=False).cost.mean()
wind = wind[(wind.cost > 300) & (wind.cost < 10000)]          # drops two obvious entry errors (-962, 50,375)
solar = block("Figure 3.4"); solar = solar[solar.cost > 0]
wind, solar = prep(wind[wind.year <= 2023]), prep(solar)
both = pd.concat([wind.assign(tech="wind"), solar.assign(tech="solar")])
both["ty"] = both.tech + both.year.astype(str)

res = {}
for name, df in [("wind", wind), ("solar", solar)]:
    res[name] = {"usd": reg(df, "lnc"), "ppp": reg(df, "lnc_ppp"),
                 "usd_2010on": reg(df[df.year >= 2010], "lnc"), "ppp_2010on": reg(df[df.year >= 2010], "lnc_ppp")}
d = both.dropna(subset=["lnc_ppp"])
for dep in ["lnc", "lnc_ppp"]:
    m = smf.ols(f"{dep} ~ lny + C(ty)", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.iso)[0]})
    res["pooled_" + dep] = dict(b=round(m.params["lny"], 3), se=round(m.bse["lny"], 3), n=int(m.nobs), countries=int(d.iso.nunique()))
# within-country (country and year effects)
for name, df in [("wind", wind), ("solar", solar)]:
    res[name]["usd_countryFE"] = reg(df, "lnc", " + C(iso)")

# components, utility-scale solar, Fig 3.7 (2018 and 2023)
x = pd.read_excel(XL, sheet_name="Fig. 3.7", header=None)
comp = {"module_inverter": (5, 6), "bos_hardware": (7, 8), "installation": (9, 10), "soft": (11, 12)}
rows = []
for r in range(7, len(x)):
    nm = x.iloc[r, 4]
    if not isinstance(nm, str): continue
    for k, (c18, c23) in comp.items():
        for yr, c in [(2018, c18), (2023, c23)]:
            v = pd.to_numeric(x.iloc[r, c], errors="coerce")
            if pd.notna(v) and v > 0: rows.append((iso(nm), yr, k, v))
cp = pd.DataFrame(rows, columns=["iso", "year", "comp", "cost"])
tot = cp.groupby(["iso", "year"], as_index=False).cost.sum().assign(comp="total")
nt = cp[cp.comp.isin(["installation", "soft"])].groupby(["iso", "year"], as_index=False).cost.sum().assign(comp="installation_soft")
cp = prep(pd.concat([cp, tot, nt]))
res["solar_components"] = {k: {"usd": reg(g, "lnc"), "ppp": reg(g, "lnc_ppp")} for k, g in cp.groupby("comp")}
res["solar_components_share_nontraded"] = round(float((nt.cost.sum()) / tot.cost.sum()), 3)

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "v1460_cost_scaling.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
