"""v14.51: rebuild of three diagnostics first reported in v14.50 (Online Appendix).

The original code for these tables was not in the project. This script rebuilds them
from the descriptions in the v14.50 text, using the same OWID legacy panel (ekc_data.py)
and V-Dem state fiscal capacity (v2stfisccap).

  A. tab:accel_new        change in annualised growth between adjacent five-year blocks
  B. app:tech_entry_new   sustained generation-share crossings (solar, wind, hydro, nuclear)
  C. tab:gate_prediction  conditional held-out predictions of five-year intensity changes

Usage: python ekc_v1451_diagnostics.py [data_dir] [output_dir]
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
os.makedirs(OUT, exist_ok=True)
RES = {}

d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
VARS = ["lny", "lnPy", "lnEI", "lnCI", "lnP"]

v = pd.read_csv(os.path.join(DATA, "vdem_core.csv.gz")).rename(columns={"country_text_id": "iso_code"})
v = v[["iso_code", "year", "v2stfisccap"]].dropna()
pre = v[(v.year >= 1985) & (v.year <= 1989)].groupby("iso_code").v2stfisccap.agg(["mean", "count"])
FC = pre.loc[pre["count"] >= 3, "mean"].rename("fc")

# ---------------------------------------------------------------- A. five-year blocks
blocks = list(range(1990, 2016, 5))                       # 1990-94 ... 2015-19
b = d[(d.year >= 1990) & (d.year <= 2019)].copy()
b["blk"] = (b.year - 1990) // 5 * 5 + 1990
cnt = b.groupby(["iso_code", "blk"]).year.count()
m = b.groupby(["iso_code", "blk"])[VARS].mean()[cnt == 5].reset_index()
rows = []
for iso, s in m.groupby("iso_code"):
    s = s.set_index("blk")
    for b0 in blocks[:-2]:
        if all(x in s.index for x in (b0, b0 + 5, b0 + 10)):
            g1 = (s.loc[b0 + 5, VARS] - s.loc[b0, VARS]) / 5
            g2 = (s.loc[b0 + 10, VARS] - s.loc[b0 + 5, VARS]) / 5
            r = {"iso_code": iso, "b0": b0}
            r.update({f"g1_{k}": g1[k] for k in VARS})
            r.update({f"g2_{k}": g2[k] for k in VARS})
            r.update({f"dg_{k}": g2[k] - g1[k] for k in VARS})
            rows.append(r)
seq = pd.DataFrame(rows)
grow = seq[(seq.g1_lny > 0) & (seq.g2_lny > 0)]
nosl = grow[grow.g2_lny >= grow.g1_lny]
rev = nosl[(nosl.g1_lnP > 0) & (nosl.g2_lnP < 0)]
rev5 = nosl[(nosl.g1_lnP > 0.005) & (nosl.g2_lnP < -0.005)]


def boot_mean(s, col, B=1999, seed=1):
    rng = np.random.default_rng(seed)
    g = {k: x[col].values for k, x in s.groupby("iso_code")}
    keys = list(g)
    out = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys))
        out.append(np.concatenate([g[keys[i]] for i in pick]).mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


A = {}
for name, s in [("all_growing", grow), ("no_slowdown", nosl)]:
    A[name] = {k: float(s[f"dg_{k}"].mean()) for k in ["lnPy", "lnEI", "lnCI", "lnP"]}
    A[name]["ci_lnPy"] = boot_mean(s, "dg_lnPy")
    A[name]["sequences"] = int(len(s))
    A[name]["countries"] = int(s.iso_code.nunique())
A["reversals"] = int(len(rev)); A["reversal_countries"] = int(rev.iso_code.nunique())
A["reversals_0.5pp"] = int(len(rev5))
A["all_sequences"] = int(len(seq))
RES["A_accel"] = A

# ---------------------------------------------------------------- B. technology entry
e = pd.read_csv(os.path.join(DATA, "owid-energy-data.csv"))
e = e[e.iso_code.notna() & ~e.iso_code.astype(str).str.startswith("OWID")]
y0 = d[(d.year >= 1990) & (d.year <= 1994)].groupby("iso_code").agg(lny0=("lny", "mean"), ny=("lny", "count"))
y0 = y0[y0.ny == 5].drop(columns="ny")          # complete initial income, 1990-94
pop0 = e[(e.year >= 1990) & (e.year <= 1994)].groupby("iso_code").population.mean()
y0["lnpop0"] = np.log(pop0.reindex(y0.index))
B = {}
for tech in ["solar", "wind", "hydro", "nuclear"]:
    B[tech] = {}
    for cut in [1.0, 0.5]:
        col = f"{tech}_share_elec"
        sh = e.pivot_table(index="iso_code", columns="year", values=col)
        base = sh.reindex(columns=range(1990, 1995))
        ok = base.notna().all(axis=1) & (base < cut).all(axis=1)
        recs = []
        for iso in sh.index[ok]:
            if iso not in y0.index or iso not in FC.index or y0.loc[iso].isna().any():
                continue
            s = sh.loc[iso]
            for yr in range(1995, 2021):
                w = [s.get(yr + k, np.nan) for k in range(3)]
                if any(pd.isna(x) for x in w):
                    break
                ent = all(x >= cut for x in w)
                recs.append({"iso_code": iso, "year": yr, "enter": int(ent)})
                if ent:
                    break
        q = pd.DataFrame(recs)
        if q.empty:
            B[tech][str(cut)] = {"countries": 0, "events": 0}
            continue
        q = q.merge(y0, left_on="iso_code", right_index=True).merge(FC, left_on="iso_code", right_index=True)
        cs = q.drop_duplicates("iso_code")
        q["yc"] = q.lny0 - cs.lny0.mean()
        q["z"] = (q.fc - FC.mean()) / FC.std()   # standardised across all countries with pre-1990 capacity
        q["yz"] = q.yc * q.z
        out = {"countries": int(q.iso_code.nunique()), "events": int(q.enter.sum()),
               "country_years": int(len(q))}
        if q.enter.sum() >= 5:
            X = pd.concat([q[["yc", "z", "yz", "lnpop0"]],
                           pd.get_dummies(q.year, prefix="yr", drop_first=True).astype(float)], axis=1)
            r = sm.OLS(q.enter.astype(float), sm.add_constant(X)).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(q.iso_code)[0]})
            for n in ["yc", "z", "yz", "lnpop0"]:
                out[n] = [float(r.params[n]), float(r.bse[n]), float(r.pvalues[n])]
        B[tech][str(cut)] = out
RES["B_tech_entry"] = B

# ---------------------------------------------------------------- C. held-out predictions
ends = list(range(1990, 2021, 5))
pv = d[d.year.isin(ends)].set_index(["iso_code", "year"])[["lny", "lnPy", "lnCI", "lnEI"]]
iv = []
for iso in pv.index.get_level_values(0).unique():
    s = pv.loc[iso]
    for t0 in ends[:-1]:
        if t0 in s.index and t0 + 5 in s.index:
            r = {"iso_code": iso, "t0": t0, "lny0": s.loc[t0, "lny"], "lny1": s.loc[t0 + 5, "lny"]}
            for k in ["lnPy", "lnCI", "lnEI"]:
                r[f"{k}0"] = s.loc[t0, k]
                r[f"dy_{k}"] = (s.loc[t0 + 5, k] - s.loc[t0, k]) / 5
            iv.append(r)
iv = pd.DataFrame(iv).merge(FC, left_on="iso_code", right_index=True)
iv["gy"] = (iv.lny1 - iv.lny0) / 5
iv["trend"] = (iv.t0 - 1990) / 5
LOCS, SCALES, SHIFTS, BCOEF = [1, 2, 3, 4, 5, 6], [0.5, 1.0, 1.5], [0, 0.025, 0.05, 0.1], [0.5, 1.0, 2.0]


def softplus_int(x, loc, sc):
    """Integral of the logistic CDF with location loc and scale sc, up to x."""
    return sc * np.logaddexp(0, (x - loc) / sc)


def design(q, k, kind):
    X = pd.DataFrame({"const": 1.0}, index=q.index)
    if kind == "const":
        return X
    X["I0"] = q[f"{k}0"]; X["y0"] = q.lny0; X["y02"] = q.lny0 ** 2; X["gy"] = q.gy; X["trend"] = q.trend
    if kind == "conv":
        return X
    X["z"] = q.zs; X["z2"] = q.zs ** 2; X["zt"] = q.zs * q.trend; X["yt"] = q.lny0 * q.trend; X["yz"] = q.lny0 * q.zs
    return X


def act_term(q, loc, sc, sh, bz, kind):
    shift0 = sh * (q.t0 - 1990)
    shift1 = sh * (q.t0 + 5 - 1990)
    add = bz * q.zs if kind == "shift" else 0.0
    a0 = softplus_int(q.lny0 + shift0 + add, loc, sc)
    a1 = softplus_int(q.lny1 + shift1 + add, loc, sc)
    a = -(a1 - a0) / 5
    if kind == "gate":
        a = a / (1 + np.exp(-bz * q.zs))
    return a


def fit_predict(tr, te, k, model):
    ycol = f"dy_{k}"
    base = {"const": "const", "conv": "conv"}.get(model, "flex")
    Xtr, Xte = design(tr, k, base), design(te, k, base)
    if model in ("const", "conv", "flex"):
        beta = np.linalg.lstsq(Xtr.values, tr[ycol].values, rcond=None)[0]
        return Xte.values @ beta
    kind = {"act": "none", "gate": "gate", "shift": "shift"}[model]
    best = None
    for loc in LOCS:
        for sc in SCALES:
            for sh in SHIFTS:
                for bz in (BCOEF if kind != "none" else [0.0]):
                    a_tr = act_term(tr, loc, sc, sh, bz, kind)
                    X = np.column_stack([Xtr.values, a_tr])
                    beta = np.linalg.lstsq(X, tr[ycol].values, rcond=None)[0]
                    if beta[-1] < 0:          # non-negative activation coefficient
                        beta = np.append(np.linalg.lstsq(Xtr.values, tr[ycol].values, rcond=None)[0], 0.0)
                    sse = float(((tr[ycol].values - X @ beta) ** 2).sum())
                    if best is None or sse < best[0]:
                        best = (sse, loc, sc, sh, bz, beta)
    _, loc, sc, sh, bz, beta = best
    a_te = act_term(te, loc, sc, sh, bz, kind)
    return np.column_stack([Xte.values, a_te]) @ beta


def standardise(tr, te):
    cs = tr.drop_duplicates("iso_code")
    mu, sd = cs.fc.mean(), cs.fc.std()
    return tr.assign(zs=(tr.fc - mu) / sd), te.assign(zs=(te.fc - mu) / sd)


MODELS = ["const", "conv", "flex", "act", "gate", "shift"]
C = {"intervals": int(len(iv)), "countries": int(iv.iso_code.nunique())}
pred = {}
rng = np.random.default_rng(20261208)
isos = iv.iso_code.unique().copy(); rng.shuffle(isos)
fold = {c: i % 5 for i, c in enumerate(isos)}
iv["fold"] = iv.iso_code.map(fold)
for k in ["lnPy", "lnCI", "lnEI"]:
    for design_name in ["country", "time"]:
        P = {mm: pd.Series(np.nan, index=iv.index) for mm in MODELS}
        if design_name == "country":
            splits = [(iv[iv.fold != f], iv[iv.fold == f]) for f in range(5)]
        else:
            splits = [(iv[iv.t0 < 2005], iv[iv.t0 >= 2005])]
        for tr, te in splits:
            tr, te = standardise(tr, te)
            for mm in MODELS:
                P[mm].loc[te.index] = fit_predict(tr, te, k, mm)
        ev = P["const"].dropna().index
        y = iv.loc[ev, f"dy_{k}"]
        C[f"{design_name}_{k}"] = {mm: float(np.sqrt(((y - P[mm].loc[ev]) ** 2).mean())) for mm in MODELS}
        C[f"{design_name}_{k}"]["n"] = int(len(ev))
        pred[(design_name, k)] = (y, P, ev)


def paired_ci(design_name, k, a, bmod, B=1999, seed=7):
    """Country-resampling interval for MSE(a) - MSE(b), on fixed predictions."""
    y, P, ev = pred[(design_name, k)]
    dlt = (y - P[a].loc[ev]) ** 2 - (y - P[bmod].loc[ev]) ** 2
    g = dlt.groupby(iv.loc[ev, "iso_code"])
    arr = [x.values for _, x in g]
    r = np.random.default_rng(seed)
    out = [np.concatenate([arr[i] for i in r.choice(len(arr), len(arr))]).mean() for _ in range(B)]
    return [float(dlt.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


C["time_lnCI_flex_minus_act"] = paired_ci("time", "lnCI", "flex", "act")
C["time_lnPy_flex_minus_act"] = paired_ci("time", "lnPy", "flex", "act")
C["country_lnCI_flex_minus_act"] = paired_ci("country", "lnCI", "flex", "act")
RES["C_prediction"] = C

with open(os.path.join(OUT, "v1451_diagnostics.json"), "w") as f:
    json.dump(RES, f, indent=1)
print(json.dumps(RES, indent=1))
