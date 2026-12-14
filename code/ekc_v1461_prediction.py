"""v14.61: integrated (endpoint) held-out prediction and a frozen rolling-origin benchmark.

Gap comments 4-5. For each origin o in {1986, 1992, 1998, 2004, 2010} and horizon T = 12:
  * Fit the levels equation (tau free, country effects) to 1965..o-1 only.
  * Model prediction of the mean yearly fall in ln P over [o, o+T], using realised income at o and o+T:
        D_i = -g_i + (Theta*tau/T) * [S(z_i,o+T) - S(z_i,o)],  z_it = (ln y_it - mu + gamma*(t-1990))/tau,
    which follows from the fitted intensity equation without assuming a constant path between endpoints.
    The intensity part, (Theta*tau/T)*[...], is compared with the realised fall in ln(P/y) as well, because
    -g_i appears on both sides of the emissions comparison.
  * Initial-margin predictor (v14.60): M_i,o = Theta*Lambda(z_i,o)*(g_i+gamma) - g_i.
  * Benchmarks with the same information (realised g_i over the window and ln y_i,o), all coefficients
    estimated on 12-year windows that end before o (windows start every year from 1965; pooled):
        B0 constant progress: -dlnP = -g + c (c = mean intensity decline in training windows);
        B1 linear: -dlnP = a + b1 g + b2 ln y0;
        B2 nonlinear: B1 + ln y0^2 + ln y0^3 + g*ln y0.
  * Losses: RMSE, MAE, sign agreement; paired squared-error differences (model minus benchmark).
  * Uncertainty: country-cluster bootstrap (499 draws) that resamples countries once per draw and reuses the
    draw at every origin, refitting both the training stage (model and benchmarks) and the evaluation stage.
    Common year shocks are held at their realised values; the spread across origins is reported separately.
Writes output/v1461_prediction.json and output/v1461_prediction_countries.csv.
"""
import sys, os, json
import numpy as np, pandas as pd
import statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_data import load_panel
from ekc_v1461_common import fit_levels, sp, lam

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 499
T = int(os.environ.get("EKC_T", 12))
ORIGINS = [int(v) for v in os.environ.get("EKC_ORIGINS", "1986,1992,1998,2004,2010").split(",")]
NONOVERLAP = list(ORIGINS)   # pooled over all origins (same bootstrap draw at each); key name kept for compatibility
# v14.61 referee round: STRICT keeps only test windows that do not overlap (1986, 1998, 2010 for T = 12)
_s = [ORIGINS[0]]
for o in ORIGINS[1:]:
    if o - _s[-1] >= T: _s.append(o)
STRICT = _s
SUFFIX = os.environ.get("EKC_SUFFIX", "")

d = load_panel(os.path.join(DATA, "owid-co2-data.csv"), os.path.join(DATA, "owid-energy-data.csv"))
d = d[d.year >= 1965][["iso_code", "year", "t", "lny", "lnPy", "lnP", "population"]].reset_index(drop=True)
W = d.set_index(["iso_code", "year"])


def window(panel_idx, a, b):
    A = panel_idx.xs(a, level="year"); Bq = panel_idx.xs(b, level="year")
    j = A.join(Bq, lsuffix="0", rsuffix="1", how="inner")
    return pd.DataFrame({"dP": (j.lnP1 - j.lnP0) / (b - a), "dPy": (j.lnPy1 - j.lnPy0) / (b - a), "gy": (j.lny1 - j.lny0) / (b - a),
                         "lny0": j.lny0, "lny1": j.lny1, "t0": a - 1990, "t1": b - 1990})


def train_windows(panel_idx, o):
    out = [window(panel_idx, s, s + T).assign(s=s) for s in range(1965, o - T) if s + T <= o - 1]
    return pd.concat(out)


def bench_X(df, kind):
    if kind == "B1":
        X = df[["gy", "lny0"]].copy()
    else:
        X = pd.DataFrame({"gy": df.gy, "lny0": df.lny0, "lny0_2": df.lny0 ** 2, "lny0_3": df.lny0 ** 3, "g_lny0": df.gy * df.lny0})
    return sm.add_constant(X, has_constant="add")


def one_origin(panel, o, start=None):
    """panel: long data frame (iso_code may be bootstrap ids). Returns per-country predictions for window [o, o+T]."""
    tr = panel[panel.year <= o - 1]
    fit = fit_levels(tr, "logit_free", start=start, se=(start is None))
    th, mu, tau, gam = fit["p"][0], fit["p"][1], np.exp(fit["p"][2]), fit["p"][3]
    idx = panel.set_index(["iso_code", "year"])
    te = window(idx, o, o + T)
    z0 = (te.lny0 - mu + gam * te.t0) / tau; z1 = (te.lny1 - mu + gam * te.t1) / tau
    te["int_pred"] = th * tau * (sp(z1) - sp(z0)) / T          # predicted fall in ln(P/y)
    te["D"] = -te.gy + te.int_pred                              # integrated prediction, fall in ln P
    te["M0"] = th * lam(z0) * (te.gy + gam) - te.gy             # initial instantaneous margin
    tw = train_windows(idx, o)
    te["B0"] = -te.gy + float((-tw.dPy).mean())
    for k in ("B1", "B2"):
        ols = sm.OLS(-tw.dP, bench_X(tw, k)).fit()
        te[k] = ols.predict(bench_X(te, k))
    te["y"] = -te.dP
    return te, fit


def summarise(te):
    e = {k: te.y - te[k] for k in ("D", "M0", "B0", "B1", "B2")}
    o = {"n": int(len(te))}
    for k, v in e.items():
        o[k] = {"rmse": float(np.sqrt((v ** 2).mean())), "mae": float(v.abs().mean()), "bias": float(v.mean()),
                "sign": float(((te[k] > 0) == (te.y > 0)).mean())}
    for k in ("B0", "B1", "B2", "M0"):
        o["dmse_D_minus_" + k] = float((e["D"] ** 2 - e[k] ** 2).mean())
        o["dmae_D_minus_" + k] = float((e["D"].abs() - e[k].abs()).mean())
    return o


def calib(te):
    out = {}
    for name, yv, xv in [("D", "y", "D"), ("M0", "y", "M0"), ("intensity", None, "int_pred")]:
        yy = te.y if yv else -te.dPy
        r = sm.OLS(yy, sm.add_constant(te[xv])).fit(cov_type="HC1")
        out[name] = {"slope": [float(r.params.iloc[1]), float(r.bse.iloc[1])], "const": [float(r.params.iloc[0]), float(r.bse.iloc[0])],
                     "r2": float(r.rsquared)}
        R = np.eye(2); q = np.array([0.0, 1.0]); b = r.params.values; V = r.cov_params().values
        from scipy.stats import chi2
        try:
            w = (R @ b - q) @ np.linalg.solve(R @ V @ R.T, R @ b - q); out[name]["p_joint_slope1_const0"] = float(chi2.sf(w, 2))
        except np.linalg.LinAlgError:
            out[name]["p_joint_slope1_const0"] = float("nan")
    # encompassing with income growth and initial income (the v14.60 Panel C regression, now with D)
    for xv in ("D", "M0"):
        r = sm.OLS(te.y, sm.add_constant(te[[xv, "gy", "lny0"]])).fit(cov_type="HC1")
        out["encompass_" + xv] = {"coef": [float(r.params[xv]), float(r.bse[xv])], "r2": float(r.rsquared)}
    r = sm.OLS(te.y, sm.add_constant(te[["gy", "lny0"]])).fit(); out["growth_lny0_r2"] = float(r.rsquared)
    return out


res = {"T": T, "origins": ORIGINS, "B": B}
point, fits, starts, frames = {}, {}, {}, []
for o in ORIGINS:
    te, fit = one_origin(d, o)
    starts[o] = fit["p"]
    fits[o] = {"theta": float(fit["p"][0]), "mu_k": float(np.exp(fit["p"][1])), "tau": float(np.exp(fit["p"][2])), "gamma": float(fit["p"][3]),
               "se": [float(v) for v in np.sqrt(np.diag(fit["V"]))], "n_train": fit["n"]}
    point[o] = {"loss": summarise(te), "calibration": calib(te)}
    frames.append(te.assign(origin=o).reset_index())
    print(o, json.dumps(fits[o]), json.dumps(point[o]["loss"]), flush=True)
allte = pd.concat(frames)
allte.to_csv(os.path.join(OUT, "v1461_prediction_countries%s.csv" % SUFFIX), index=False)
res["fits"] = fits; res["point"] = point
nov = allte[allte.origin.isin(NONOVERLAP)].set_index("iso_code")
res["pooled"] = {"loss": summarise(nov), "calibration": calib(nov)}
st = allte[allte.origin.isin(STRICT)].set_index("iso_code")
res["strict_origins"] = STRICT
res["pooled_strict"] = {"loss": summarise(st), "calibration": calib(st)}
res["pooled_all"] = {"loss": summarise(allte.set_index("iso_code")), "calibration": calib(allte.set_index("iso_code"))}

# bootstrap: resample countries, same draw at every origin
rng = np.random.default_rng(14611)
isos = d.iso_code.unique(); groups = {k: v for k, v in d.groupby("iso_code")}
keys = ["dmse_D_minus_B0", "dmse_D_minus_B1", "dmse_D_minus_B2", "dmse_D_minus_M0", "dmae_D_minus_B1", "dmae_D_minus_B2"]
boot = {o: {k: [] for k in keys + ["slope_D", "slope_int"]} for o in ORIGINS + ["nonoverlap", "strict"]}
for b in range(B):
    draw = rng.choice(isos, len(isos), replace=True)
    pb = pd.concat([groups[c].assign(iso_code=f"{c}_{i}") for i, c in enumerate(draw)], ignore_index=True)
    tes = []
    for o in ORIGINS:
        try:
            te, _ = one_origin(pb, o, start=starts[o])
            s = summarise(te); c = calib(te)
        except Exception:
            continue
        for k in keys: boot[o][k].append(s[k])
        boot[o]["slope_D"].append(c["D"]["slope"][0]); boot[o]["slope_int"].append(c["intensity"]["slope"][0])
        if o in NONOVERLAP: tes.append(te.assign(origin=o))
    tn = pd.concat(tes); s = summarise(tn); c = calib(tn)
    ts_ = tn[tn.origin.isin(STRICT)]; s2 = summarise(ts_); c2 = calib(ts_)
    for k in keys: boot["strict"][k].append(s2[k])
    boot["strict"]["slope_D"].append(c2["D"]["slope"][0]); boot["strict"]["slope_int"].append(c2["intensity"]["slope"][0])
    for k in keys: boot["nonoverlap"][k].append(s[k])
    boot["nonoverlap"]["slope_D"].append(c["D"]["slope"][0]); boot["nonoverlap"]["slope_int"].append(c["intensity"]["slope"][0])
    if b % 50 == 0: print("boot", b, flush=True)
res["bootstrap"] = {}
for o, dd in boot.items():
    res["bootstrap"][str(o)] = {k: {"se": float(np.std(v, ddof=1)), "ci90": [float(np.percentile(v, 5)), float(np.percentile(v, 95))],
                                    "share_below_0": float(np.mean(np.array(v) < 0))} for k, v in dd.items() if len(v) > 10}
# spread across non-overlapping origins
res["across_origins"] = {k: [point[o]["loss"][k] for o in NONOVERLAP] for k in keys}
json.dump(res, open(os.path.join(OUT, "v1461_prediction%s.json" % SUFFIX), "w"), indent=1, default=float)
print(json.dumps(res["pooled"], indent=1))
print(json.dumps(res.get("bootstrap", {}).get("nonoverlap", {}), indent=1))
print("strict", json.dumps(res["pooled_strict"]["loss"]))
