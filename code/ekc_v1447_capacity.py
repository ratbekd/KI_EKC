"""v14.47 check: does state capacity lower a fixed cost of adopting wind and solar?

Extension: adopting technology k needs a one-off fixed cost F (planning, permitting,
grid connection, finance). With a fixed cost, the benefit of adoption scales with the
size of the economy, so the adoption threshold is in total income, and capacity z
lowers F.  Adopt when  ln y + ln N > a_k + ln c_kt + ln F(z).
Predictions, in the first-adoption hazard of ekc_v1445_adoption.py:
  (1) capacity raises the hazard given income and cost (psi > 0);
  (2) larger economies adopt earlier given income per person (ln N > 0);
  (3) the capacity effect is weaker in large economies, where F is a smaller share of
      the benefit (capacity x ln N < 0), and weaker for modular solar than for
      utility-scale wind (capacity x solar < 0).
Fiscal capacity: V-Dem v2stfisccap, standardised; same-year value and 1988-92 mean.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"

# re-use the adoption risk set
import runpy
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
  ns = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ekc_v1445_adoption.py"),
                      run_name="adoption_lib")
p, risk_set = ns["p"], ns["risk_set"]

v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
OTH = ["v2x_polyarchy", "v2x_rule", "v2x_corr", "v2stcritrecadm", "v2xcs_ccsi"]
v = v[["iso_code", "year", "v2stfisccap"] + OTH]
fc90 = v[(v.year >= 1988) & (v.year <= 1992)].groupby("iso_code").v2stfisccap.mean().rename("fc90")


def fit(q, X):
    Xm = sm.add_constant(q[X].astype(float), has_constant="add")
    r = sm.Logit(q.adopt, Xm).fit(disp=0, cov_type="cluster",
                                  cov_kwds={"groups": pd.factorize(q.iso_code)[0]}, maxiter=300)
    return {n: [float(r.params[n]), float(r.bse[n]), float(r.pvalues[n])] for n in X if n != "solar" and not n.startswith("yr")}


res = {}
for cut in [1.0, 0.5, 3.0]:
    q = risk_set(p, cut).merge(v, on=["iso_code", "year"], how="left").merge(fc90, on="iso_code", how="left")
    q = q.dropna(subset=["v2stfisccap", "fc90"]).copy()
    for c in ["v2stfisccap", "fc90"]:
        q[c] = (q[c] - q[c].mean()) / q[c].std()
    q["lnN"] = q.lnpop - q.lnpop.mean()
    q["fc_N"] = q.v2stfisccap * q.lnN
    q["fc_solar"] = q.v2stfisccap * q.solar
    q["fc_cost"] = q.v2stfisccap * (q.lncost - q.lncost.mean())
    ev = q.groupby("year").adopt.sum()
    yd = pd.get_dummies(q.year.where(q.year.map(ev) > 0, 0), prefix="yr", drop_first=True).astype(float)
    q = pd.concat([q, yd], axis=1)
    yrs = list(yd.columns)
    base = ["lny", "lncost", "solar", "t"]
    out = {"n": int(len(q)), "adoptions": int(q.adopt.sum()), "countries": int(q.iso_code.nunique())}
    out["A_base"] = fit(q, base)
    out["B_cap"] = fit(q, base + ["v2stfisccap"])
    out["B90_cap1990"] = fit(q, base + ["fc90"])
    out["C_cap_size"] = fit(q, base + ["v2stfisccap", "lnN"])
    out["D_cap_x_size"] = fit(q, base + ["v2stfisccap", "lnN", "fc_N"])
    out["E_cap_x_solar"] = fit(q, base + ["v2stfisccap", "lnN", "fc_solar"])
    out["F_cap_x_cost"] = fit(q, base + ["v2stfisccap", "lnN", "fc_cost"])
    for c in OTH:
        q[c] = (q[c] - q[c].mean()) / q[c].std()
    qq = q.dropna(subset=OTH)
    out["H_horse_race"] = fit(qq, base + ["v2stfisccap", "lnN"] + OTH)
    out["H_n"] = int(len(qq))
    lp = ns["lpm_fe"](q, ["lny", "lncost", "v2stfisccap"], ["iso_code", "year"])[0]
    out["I_lpm_country_year_FE"] = {k: v_ + [None] for k, v_ in lp.items()}
    out["G_yearFE_cap_size"] = fit(q, ["lny", "lncost", "solar"] + yrs + ["v2stfisccap", "lnN"])
    res[f"cut_{cut}"] = out

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "v1447_capacity.json"), "w") as f:
    json.dump(res, f, indent=1)
for cut, out in res.items():
    print("==", cut, out["n"], out["adoptions"], out["countries"])
    for k, vv in out.items():
        if isinstance(vv, dict):
            print(" ", k, {a: [round(x, 4) for x in b if x is not None] for a, b in vv.items()})
