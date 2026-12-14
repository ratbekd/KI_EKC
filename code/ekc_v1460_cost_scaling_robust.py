"""Robustness of the cost-scaling estimate (v14.60): other cost measures, income in market
dollars, between vs within, sample splits. Reuses ekc_v1460_cost_scaling.py helpers.
Usage: python3 ekc_v1460_cost_scaling_robust.py SCRIPT_DIR DATA_DIR OUT_DIR
"""
import sys, os, json, runpy
import numpy as np, pandas as pd, statsmodels.formula.api as smf
SD, DATA, OUT = sys.argv[1:4]
sys.argv = ["x", DATA, OUT]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(SD, "ekc_v1460_cost_scaling.py"))
block, prep, reg, inc = g["block"], g["prep"], g["reg"], g["inc"]
pwt = pd.read_csv(os.path.join(DATA, "pwt1001.csv"), usecols=["isocode", "year", "pl_gdpo"]).dropna().rename(columns={"isocode": "iso"})
p19 = pwt[pwt.year == 2019]; pwt = pd.concat([pwt] + [p19.assign(year=y) for y in range(2020, 2024)])
res = {}
def full(df):
    df = df.merge(pwt, on=["iso", "year"], how="left")
    df["lny_mkt"] = df.lny + np.log(df.pl_gdpo)
    out = {"usd": reg(df, "lnc")}
    d = df.dropna(subset=["lny_mkt"])
    m = smf.ols("lnc ~ lny_mkt + C(year)", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.iso)[0]})
    out["usd_on_market_income"] = dict(b=round(m.params["lny_mkt"], 3), se=round(m.bse["lny_mkt"], 3), n=int(m.nobs))
    out["within_countryFE"] = reg(df, "lnc", " + C(iso)")
    # between: country means of year-demeaned cost on mean income
    df = df.copy(); df["r"] = df.lnc - df.groupby("year").lnc.transform("mean")
    b = df.groupby("iso").agg(r=("r", "mean"), lny=("lny", "mean")).reset_index()
    m = smf.ols("r ~ lny", b).fit(cov_type="HC1")
    out["between"] = dict(b=round(m.params["lny"], 3), se=round(m.bse["lny"], 3), n=int(len(b)))
    out["drop_CHN_IND"] = reg(df[~df.iso.isin(["CHN", "IND"])], "lnc")
    out["income_range_k"] = [round(float(np.exp(df.lny.min())), 1), round(float(np.exp(df.lny.max())), 1)]
    return out
w5 = block("Fig 2.5"); w6 = block("Fig 2.6")
wind = pd.concat([w5, w6]).groupby(["iso", "year"], as_index=False).cost.mean()
wind = prep(wind[(wind.cost > 300) & (wind.cost < 10000)])
res["wind_installed"] = full(wind)
res["wind_installed"]["main_markets_only"] = reg(prep(w5[(w5.cost > 300) & (w5.cost < 10000)]), "lnc")
res["wind_installed"]["smaller_markets_only"] = reg(prep(w6[(w6.cost > 300) & (w6.cost < 10000)]), "lnc")
res["solar_installed"] = full(prep(block("Figure 3.4").query("cost > 0")))
wl = pd.concat([block("Fig 2.12"), block("Fig 2.13")]).groupby(["iso", "year"], as_index=False).cost.mean()
res["wind_lcoe"] = full(prep(wl[(wl.cost > 0.01) & (wl.cost < 1)]))
res["solar_lcoe"] = full(prep(block("Fig. 3.11").query("cost > 0")))
cf = pd.concat([block("Fig 2.7"), block("Fig 2.8")]).groupby(["iso", "year"], as_index=False).cost.mean()
cf = prep(cf[(cf.cost > 0.05) & (cf.cost < 0.7)])
res["wind_capacity_factor"] = {"usd": reg(cf, "lnc")}
# coverage: income of IRENA countries vs all adoption-sample countries in 2015
allc = inc[inc.year == 2015]
cov = set(wind.iso) | set(res and prep(block("Figure 3.4")).iso)
res["coverage_2015"] = {"irena_median_income_k": round(float(np.exp(allc[allc.iso.isin(cov)].lny.median())), 1),
                        "all_median_income_k": round(float(np.exp(allc.lny.median())), 1),
                        "irena_countries": len(cov), "irena_below_5k": int((allc[allc.iso.isin(cov)].lny < np.log(5)).sum())}
json.dump(res, open(os.path.join(OUT, "v1460_cost_scaling_robust.json"), "w"), indent=1)
for k, v in res.items(): print(k, v)
