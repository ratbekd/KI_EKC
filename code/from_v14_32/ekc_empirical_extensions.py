#!/usr/bin/env python3
"""Supplementary empirical checks for KI_EKC_v14_18.

Uses the exact legacy OWID CO2 panel supplied in ekc_replication.zip.
The script deliberately labels the coal-CO2 exposure as a proxy, not as
fossil-electricity exposure. It estimates: (i) repeated long differences,
(ii) a pre-1990 coal-emissions exposure event study, (iii) territorial vs
consumption-based emissions/trade balance, and (iv) an energy-accounting
identity check. Outputs are written to --outdir.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2
import matplotlib.pyplot as plt

EXPECTED_SHA256 = "300fb68fe6b0d514ed7f5cf773df77d7e24a495438d84b76e2f39eba1584a0f7"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prep(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    need = ["country", "iso_code", "year", "population", "gdp", "co2", "primary_energy_consumption"]
    missing = [x for x in need if x not in d]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")].copy()
    d = d.dropna(subset=["population", "gdp", "co2", "primary_energy_consumption"])
    d = d[(d.year >= 1965) & (d.year <= 2022) & (d.population > 0) & (d.gdp > 0)
          & (d.co2 > 0) & (d.primary_energy_consumption > 0)].copy()
    d["y"] = d.gdp / d.population / 1000.0
    d["lny"] = np.log(d.y)
    d["lnEI"] = np.log(d.primary_energy_consumption / d.gdp)
    d["lnCI"] = np.log(d.co2 / d.primary_energy_consumption)
    d["lnPy"] = d.lnEI + d.lnCI
    d["lnPterr"] = np.log(d.co2 * 1e6 / d.population)
    d["t"] = d.year - 1990.0
    return d.sort_values(["iso_code", "year"]).reset_index(drop=True)


def twoway_resid(v: np.ndarray, country: np.ndarray, year: np.ndarray, tol=1e-10, max_iter=1000):
    """Alternating-projection residualisation for an unbalanced two-way FE panel."""
    z = np.asarray(v, float).copy()
    if z.ndim == 1: z = z[:, None]
    for _ in range(max_iter):
        old = z.copy()
        for codes in (country, year):
            codes, inv = np.unique(codes, return_inverse=True)
            sums = np.zeros((len(codes), z.shape[1]))
            counts = np.bincount(inv, minlength=len(codes)).astype(float)
            np.add.at(sums, inv, z)
            z -= (sums / counts[:, None])[inv]
        if np.max(np.abs(z-old)) < tol: break
    return z if v.ndim == 2 else z[:, 0]


def cluster_ols(y, X, clusters):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    bread = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    for c in uniq:
        m = cl == c
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(uniq); N, K = X.shape
    V = bread @ meat @ bread * (G/(G-1)) * ((N-1)/(N-K))
    return b, V, e


def run_energy_accounting(d: pd.DataFrame, out: Path):
    z = d.dropna(subset=["energy_per_gdp"]).copy()
    # OWID's energy_per_gdp is kWh/$; TWh/$ * 1e9 is the same unit.
    calc = z.primary_energy_consumption * 1e9 / z.gdp
    logdiff = np.log(z.energy_per_gdp) - np.log(calc)
    stats = {
        "n": int(len(z)), "countries": int(z.iso_code.nunique()),
        "corr_reported_vs_reconstructed": float(np.corrcoef(z.energy_per_gdp, calc)[0,1]),
        "median_abs_log_difference": float(np.median(np.abs(logdiff))),
        "p95_abs_log_difference": float(np.quantile(np.abs(logdiff), .95)),
        "max_abs_log_difference": float(np.max(np.abs(logdiff))),
        "interpretation": "internal consistency check; not an independent energy-accounting method"
    }
    pd.DataFrame([stats]).to_csv(out/"energy_accounting_identity.csv", index=False)
    return stats


def fit_longdiff_one(d: pd.DataFrame, h: int):
    """Fit differenced equation (19), with start-year effects absorbed.

    Δ_h ln(P/y) = -Theta*gamma*h - Theta*Δ_h ln(y + gbar exp(-gamma*t)) + Δ_h error.
    Uses all exact h-year pairs; country-clustered inference handles overlapping
    windows within country. Start-year effects are removed by within transform.
    """
    records=[]
    for c, g in d.groupby("iso_code", sort=False):
        gg = g.set_index("year")
        for y0 in gg.index:
            y1 = y0 + h
            if y1 not in gg.index: continue
            a, b = gg.loc[y0], gg.loc[y1]
            records.append((c, int(y0), float(a.y), float(b.y), float(a.lnPy), float(b.lnPy), float(y0-1990)))
    q = pd.DataFrame(records, columns=["country","start_year","y0","y1","p0","p1","t0"])
    if len(q) < 150: raise ValueError(f"Too few exact {h}-year pairs")
    q["dy"] = q.p1 - q.p0
    t0=q.t0.to_numpy(); t1=t0+h; y0=q.y0.to_numpy(); y1=q.y1.to_numpy(); dy=q.dy.to_numpy()
    starts=q.start_year.to_numpy(); ctry=q.country.to_numpy()

    # Integer codes for start-year fixed effects, used to demean residuals and Jacobian.
    _, yr_codes=np.unique(starts, return_inverse=True)
    nyr=yr_codes.max()+1
    def demean_start(v):
        v=np.asarray(v,float)
        if v.ndim==1:
            sums=np.bincount(yr_codes,weights=v,minlength=nyr); cnt=np.bincount(yr_codes,minlength=nyr)
            return v-(sums/cnt)[yr_codes]
        out=np.empty_like(v)
        cnt=np.bincount(yr_codes,minlength=nyr).astype(float)
        for j in range(v.shape[1]):
            sums=np.bincount(yr_codes,weights=v[:,j],minlength=nyr)
            out[:,j]=v[:,j]-(sums/cnt)[yr_codes]
        return out
    def pred_and_jac(p):
        theta, lgbar, gamma = p
        gb=np.exp(lgbar)
        a1=gb*np.exp(-gamma*t1); a0=gb*np.exp(-gamma*t0)
        den1=y1+a1; den0=y0+a0
        A=np.log(den1)-np.log(den0)
        pred=-theta*gamma*h-theta*A
        jac=np.column_stack([
            -gamma*h-A,
            -theta*(a1/den1-a0/den0),
            -theta*h-theta*((-t1*a1/den1)-(-t0*a0/den0))
        ])
        return pred,jac
    def resid(p):
        pred,_=pred_and_jac(p)
        return demean_start(dy-pred)
    def jac_resid(p):
        _,jac=pred_and_jac(p)
        return demean_start(-jac)
    starts0=np.array([1.3,np.log(40),.02])
    res=least_squares(resid, starts0, jac=jac_resid,
                      bounds=([0.05,np.log(.1),0.0],[4.0,np.log(1000),.20]),
                      x_scale="jac", max_nfev=1000, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    r=res.fun; J=res.jac; bread=np.linalg.pinv(J.T@J); meat=np.zeros((3,3))
    # Cluster scores by country (residuals are ordered by country in q).
    for c in np.unique(ctry):
        m=ctry==c; sc=J[m].T@r[m]; meat+=np.outer(sc,sc)
    G=len(np.unique(ctry)); V=bread@meat@bread*G/(G-1)
    theta, lgbar, gamma=res.x; gbar=np.exp(lgbar)
    # Sample average of country-specific income trends.
    gy = d.groupby("iso_code").apply(lambda x: np.polyfit(x.t, x.lny, 1)[0] if len(x)>8 else np.nan, include_groups=False).mean()
    margin=theta*(gy+gamma)-gy
    grad=np.array([gy+gamma, 0.0, theta])
    se_margin=float(np.sqrt(max(0,grad@V@grad)))
    yts=gy*gbar*np.exp(-gamma*32)/margin if margin>0 else np.nan
    # Delta-method on threshold; gradient wrt theta, log gbar, gamma.
    if np.isfinite(yts):
        grad_y=np.array([-yts*(gy+gamma)/margin,
                         yts,
                         yts*(-32+(gy/margin))])
        se_y=float(np.sqrt(max(0,grad_y@V@grad_y)))
    else: se_y=np.nan
    return {"window_years":h,"pairs":len(q),"countries":q.country.nunique(),"Theta":theta,
            "se_Theta":np.sqrt(max(0,V[0,0])),"gbar_1990":gbar,"gamma":gamma,
            "se_gamma":np.sqrt(max(0,V[2,2])),"gy":gy,"time_series_margin":margin,
            "se_margin":se_margin,"threshold_2022":yts,"se_threshold_delta":se_y,
            "SSR_with_start_year_FE":float(r@r),"optimizer_success":bool(res.success)}



def bootstrap_longdiff(d: pd.DataFrame, h: int, B: int = 99, seed: int = 20261128):
    """Country-cluster percentile bootstrap for long-difference parameters.
    Resampled copies of the same country are treated as distinct clusters.
    """
    rng=np.random.default_rng(seed+h)
    countries=d.iso_code.unique()
    groups={c:g.copy() for c,g in d.groupby("iso_code",sort=False)}
    draws=[]; failures=0
    for b in range(B):
        picked=rng.choice(countries,size=len(countries),replace=True)
        frames=[]
        for j,c in enumerate(picked):
            g=groups[c].copy(); g["iso_code"]=f"{c}__boot{j}"
            frames.append(g)
        sample=pd.concat(frames,ignore_index=True)
        try:
            r=fit_longdiff_one(sample,h)
            vals=[r["Theta"],r["gamma"],r["time_series_margin"],r["threshold_2022"]]
            if np.all(np.isfinite(vals)): draws.append(vals)
            else: failures+=1
        except Exception:
            failures+=1
    arr=np.asarray(draws)
    if len(arr)==0:
        raise RuntimeError(f"All bootstrap draws failed for h={h}")
    names=["Theta","gamma","time_series_margin","threshold_2022"]
    result={"window_years":h,"requested_draws":B,"successful_draws":len(arr),"failed_draws":failures}
    for j,nm in enumerate(names):
        result[nm+"_lo95"]=float(np.nanquantile(arr[:,j],.025))
        result[nm+"_median"]=float(np.nanquantile(arr[:,j],.5))
        result[nm+"_hi95"]=float(np.nanquantile(arr[:,j],.975))
    return result

def run_longdiff(d, out, bootstrap=99):
    rows=[fit_longdiff_one(d,h) for h in (10,15,20)]
    tab=pd.DataFrame(rows)
    tab.to_csv(out/"multiple_long_difference_windows.csv", index=False)
    if bootstrap > 0:
        boots=[bootstrap_longdiff(d,h,B=bootstrap) for h in (10,15,20)]
        pd.DataFrame(boots).to_csv(out/"multiple_long_difference_bootstrap.csv",index=False)
    return tab


def run_coal_proxy_event(d, out):
    # This is explicitly a proxy for national coal dependence, not electricity exposure.
    base=d[(d.year>=1985)&(d.year<=1989)].groupby("iso_code").agg(
        coal_base=("coal_co2", "mean"), co2_base=("co2","mean"), lnCI0=("lnCI","mean"), lnEI0=("lnEI","mean"),
        nbase=("coal_co2","count")).reset_index()
    base["coal_exposure"] = base.coal_base/base.co2_base
    base=base.loc[base.nbase>=3, ["iso_code","coal_exposure","lnCI0","lnEI0"]].dropna()
    z=d.merge(base,on="iso_code",how="inner").copy()
    z=z[(z.year>=1965)&(z.year<=2022)].copy()
    z["exposure"]=(z.coal_exposure-z.coal_exposure.mean())/z.coal_exposure.std()
    # Five-year groups; 1985-89 is reference. 2020-22 is a short terminal bin.
    bins=[1965,1970,1975,1980,1985,1990,1995,2000,2005,2010,2015,2020,2023]
    labels=[f"{a}-{min(a+4,2022)}" for a in bins[:-1]]
    z["period"]=pd.cut(z.year,bins=bins,right=False,labels=labels)
    z["lny2"]=z.lny**2
    z["trend0"]=(z.year-1990)/10
    z["initCItrend"]=z.lnCI0*z.trend0
    z["initEItrend"]=z.lnEI0*z.trend0
    outs=[]; pretests=[]
    for dep in ["lnCI","lnEI","lnPy"]:
        use=z.dropna(subset=[dep,"period","exposure","lny","initCItrend"]).copy()
        per_levels=list(labels)
        ref="1985-1989"
        cols=[]; names=[]
        for lab in per_levels:
            if lab==ref: continue
            name="expo_"+lab.replace("-","_")
            use[name]=use.exposure*(use.period.astype(str)==lab).astype(float)
            cols.append(name); names.append(lab)
        controls=["lny","lny2","initCItrend"]
        X=use[cols+controls].to_numpy(float)
        yr=use.year.to_numpy(); co=use.iso_code.to_numpy()
        y=use[dep].to_numpy(float)
        yrX=twoway_resid(X,co,yr); yrY=twoway_resid(y,co,yr)
        b,V,e=cluster_ols(yrY,yrX,co)
        for j,lab in enumerate(names):
            outs.append({"outcome":dep,"period":lab,"coef":b[j],"se":np.sqrt(max(0,V[j,j])),
                         "lo95":b[j]-1.96*np.sqrt(max(0,V[j,j])),"hi95":b[j]+1.96*np.sqrt(max(0,V[j,j])),
                         "N":len(use),"countries":use.iso_code.nunique()})
        # Joint pre-period interactions: 1965-69 to 1980-84.
        pre_idx=[names.index(x) for x in ["1965-1969","1970-1974","1975-1979","1980-1984"] if x in names]
        if pre_idx:
            bb=b[pre_idx]; VV=V[np.ix_(pre_idx,pre_idx)]
            w=float(bb@np.linalg.pinv(VV)@bb); pval=float(1-chi2.cdf(w,len(pre_idx)))
        else: w,pval=np.nan,np.nan
        pretests.append({"outcome":dep,"pretrend_joint_chi2":w,"df":len(pre_idx),"p_value":pval,
                         "exposure_definition":"1985-1989 mean coal CO2 / total territorial CO2; standardized"})
    outtab=pd.DataFrame(outs); outtab.to_csv(out/"coal_emissions_exposure_event_study.csv",index=False)
    pd.DataFrame(pretests).to_csv(out/"coal_emissions_exposure_pretrend_tests.csv",index=False)
    # Plot event-study coefficients for lnCI.
    p=outtab[outtab.outcome=="lnCI"].copy()
    xx=np.arange(len(p))
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    ax.axhline(0,color="black",lw=0.8); ax.axvline(3.5,color="grey",ls="--",lw=0.8)
    ax.errorbar(xx,p.coef,yerr=1.96*p.se,fmt="o-",capsize=3)
    ax.set_xticks(xx,p.period,rotation=35,ha="right"); ax.set_ylabel("Coefficient on baseline coal exposure")
    ax.set_xlabel("Five-year period (1985--89 omitted)")
    ax.set_title("Carbon-intensity event study: pre-period coal-emissions exposure")
    fig.tight_layout(); fig.savefig(out/"coal_emissions_exposure_event_study.png",dpi=180); plt.close(fig)
    return outtab,pd.DataFrame(pretests)


def run_trade_accounting(d, out):
    req=["consumption_co2","trade_co2"]
    miss=[x for x in req if x not in d]
    if miss: return None
    z=d.dropna(subset=["co2","consumption_co2","trade_co2","population","gdp"]).copy()
    z=z[(z.year>=1990)&(z.year<=2022)&(z.co2>0)&(z.consumption_co2>0)&(z.population>0)&(z.gdp>0)]
    z["trade_balance"] = z.consumption_co2-z.co2
    z["trade_identity_error"] = z.trade_co2-z.trade_balance
    z["lnP_cons"] = np.log(z.consumption_co2*1e6/z.population)
    z["lnP_terr"] = np.log(z.co2*1e6/z.population)
    z["net_import_share"] = z.trade_balance/z.co2
    z["lny"] = np.log(z.gdp/z.population/1000)
    z["lny2"] = z.lny**2
    # Harmonised common sample: separate territorial and consumption equations.
    country=z.iso_code.to_numpy(); year=z.year.to_numpy()
    rows=[]
    for dep in ["lnP_terr","lnP_cons"]:
        X=np.column_stack([z.lny,z.lny2])
        Xr=twoway_resid(X,country,year); yr=twoway_resid(z[dep].to_numpy(),country,year)
        b,V,e=cluster_ols(yr,Xr,country)
        rows.append({"outcome":dep,"income_linear":b[0],"se_linear":np.sqrt(V[0,0]),
                     "income_quadratic":b[1],"se_quadratic":np.sqrt(V[1,1]),
                     "N":len(z),"countries":z.iso_code.nunique()})
    pd.DataFrame(rows).to_csv(out/"territorial_consumption_income_slopes.csv",index=False)
    # Country 5-year endpoint changes, with identical country sample and periods.
    z["period5"]=(z.year//5)*5
    q=z[z.year.between(1990,1994)|z.year.between(2018,2022)].groupby(["iso_code","period5"]).agg(
        terr=("lnP_terr","mean"), cons=("lnP_cons","mean"), netimport=("net_import_share","mean"), y=("lny","mean"), n=("year","count")).reset_index()
    # Exact period means 1990-94 and 2018-22.
    q["period"]=np.where(q.period5.between(1990,1994),"initial",np.where(q.period5.between(2018,2022),"final","other"))
    w=q[q.period.isin(["initial","final"])].pivot(index="iso_code",columns="period",values=["terr","cons","netimport","y"])
    w=w.dropna()
    dif=pd.DataFrame({"iso_code":w.index,"d_terr":w[("terr","final")]-w[("terr","initial")],
                      "d_cons":w[("cons","final")]-w[("cons","initial")],
                      "d_netimport_share":w[("netimport","final")]-w[("netimport","initial")],
                      "initial_lny":w[("y","initial")]})
    dif["cons_minus_terr_change"]=dif.d_cons-dif.d_terr
    dif.to_csv(out/"trade_embodied_country_changes.csv",index=False)
    # Summary by income quartile.
    dif["income_quartile"]=pd.qcut(dif.initial_lny,4,labels=["Q1","Q2","Q3","Q4"])
    summary=dif.groupby("income_quartile",observed=True).agg(countries=("iso_code","count"),
        territorial_log_change=("d_terr","mean"),consumption_log_change=("d_cons","mean"),
        cons_minus_terr=("cons_minus_terr_change","mean"),net_import_share_change=("d_netimport_share","mean")).reset_index()
    summary.to_csv(out/"trade_embodied_income_quartiles.csv",index=False)
    # Country bootstrap for the overall difference in long changes.
    rng=np.random.default_rng(20261128); B=999
    vals=dif[["d_terr","d_cons","cons_minus_terr_change","d_netimport_share"]].to_numpy()
    draws=np.empty((B,4))
    for b in range(B):
        pick=rng.integers(0,len(vals),len(vals)); draws[b]=np.nanmean(vals[pick],axis=0)
    overall=[]
    for j,name in enumerate(["territorial_log_change","consumption_log_change","cons_minus_terr_change","net_import_share_change"]):
        overall.append({"measure":name,"mean":float(vals[:,j].mean()),"bootstrap_se":float(draws[:,j].std(ddof=1)),
                        "lo95":float(np.quantile(draws[:,j],.025)),"hi95":float(np.quantile(draws[:,j],.975)),"N_countries":len(vals)})
    pd.DataFrame(overall).to_csv(out/"trade_embodied_overall_bootstrap.csv",index=False)
    identity={"N":len(z),"countries":z.iso_code.nunique(),
              "corr_trade_balance":float(np.corrcoef(z.trade_co2,z.trade_balance)[0,1]),
              "max_abs_trade_identity_error_Mt":float(np.max(np.abs(z.trade_identity_error))),
              "mean_trade_balance_share":float(z.net_import_share.mean()),
              "median_trade_balance_share":float(z.net_import_share.median()),
              "country_changes_n":len(dif)}
    pd.DataFrame([identity]).to_csv(out/"trade_embodied_identity_check.csv",index=False)
    return pd.DataFrame(rows),summary,identity


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("--outdir",type=Path,default=Path("output_empirical_extensions"))
    ap.add_argument("--bootstrap",type=int,default=0,help="optional country-cluster bootstrap draws per long-difference window; use 499 or more for final inference")
    args=ap.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    h=sha256(args.data)
    d=prep(args.data)
    print(f"Input SHA256: {h}")
    print(f"Core sample: {len(d):,} observations, {d.iso_code.nunique()} countries, {d.year.min()}--{d.year.max()}")
    if h != EXPECTED_SHA256:
        print("WARNING: data checksum differs from the archived legacy data; results may differ.")
    print("\n1) Energy accounting identity check")
    ea=run_energy_accounting(d,args.outdir); print(json.dumps(ea,indent=2))
    print("\n2) Repeated long-difference windows")
    ld=run_longdiff(d,args.outdir,bootstrap=args.bootstrap); print(ld.to_string(index=False))
    if args.bootstrap>0:
        print(pd.read_csv(args.outdir/"multiple_long_difference_bootstrap.csv").to_string(index=False))
    print("\n3) Baseline coal-emissions exposure event study (proxy, not electricity exposure)")
    ev,pre=run_coal_proxy_event(d,args.outdir); print(pre.to_string(index=False))
    print(ev[ev.outcome=="lnCI"].to_string(index=False))
    print("\n4) Territorial vs consumption-based emissions and trade balance")
    tr=run_trade_accounting(d,args.outdir)
    if tr is not None:
        rows,summary,identity=tr
        print(rows.to_string(index=False)); print(summary.to_string(index=False)); print(json.dumps(identity,indent=2))
    print(f"\nOutputs written to {args.outdir.resolve()}")

if __name__=="__main__": main()
