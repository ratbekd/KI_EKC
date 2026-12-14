#!/usr/bin/env python3
"""Test whether the energy-efficiency and fuel-switching equations need different
activation-income dispersions in the v14_18 logistic-activation framework.

Equation for j in {EI, CI}:
  ln I_j,it = a_ij - theta_j * tau_j * softplus((ln y_it - mu_j + gamma_j*t)/tau_j) + u_j,it.
Country effects are absorbed. Compare a common tau restriction with separate
(tau_E, tau_C). Country-clustered covariance allows arbitrary dependence across
the two equations within each country.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2


def demean(v, codes, n):
    v=np.asarray(v,float); sums=np.bincount(codes,weights=v,minlength=n); cnt=np.bincount(codes,minlength=n)
    return v-(sums/cnt)[codes]


def make_arrays(df):
    codes, uniq=pd.factorize(df.iso_code)
    return {"codes":codes,"n":len(uniq),"x":np.log(df.y.to_numpy()),"t":df.t.to_numpy(float),
            "YE":demean(df.lnEI.to_numpy(),codes,len(uniq)),
            "YC":demean(df.lnCI.to_numpy(),codes,len(uniq)),"countries":np.array(uniq)}


def fit_system(df, separate_tau=True, starts=5):
    a=make_arrays(df); x,t,codes,n=a["x"],a["t"],a["codes"],a["n"]
    Y=np.r_[a["YE"],a["YC"]]
    def unpack(p):
        if separate_tau:
            thE,muE,gE,ltE,thC,muC,gC,ltC=p
            tauE,tauC=np.exp(ltE),np.exp(ltC)
        else:
            thE,muE,gE,thC,muC,gC,lt=p
            tauE=tauC=np.exp(lt)
        return thE,muE,gE,tauE,thC,muC,gC,tauC
    def raw_fit(th,mu,gam,tau):
        z=(x-mu+gam*t)/tau
        # tau * softplus(z), with numerical stability.
        return -th*tau*np.logaddexp(0.0,z)
    def resid(p):
        thE,muE,gE,tauE,thC,muC,gC,tauC=unpack(p)
        fE=demean(raw_fit(thE,muE,gE,tauE),codes,n)
        fC=demean(raw_fit(thC,muC,gC,tauC),codes,n)
        return np.r_[a["YE"]-fE,a["YC"]-fC]
    if separate_tau:
        lb=np.array([0.001,-5,0.0,np.log(.12),0.001,-5,0.0,np.log(.12)])
        ub=np.array([4,10,.20,np.log(3.0),4,10,.20,np.log(3.0)])
        initlist=[
          [1.0,4.4,.005,np.log(.5),.10,4.4,.09,np.log(.5)],
          [1.2,4.0,.01,np.log(.7),.12,4.8,.07,np.log(.7)],
          [.8,4.8,.0,np.log(.4),.08,4.2,.11,np.log(.4)],
          [1.5,4.2,.015,np.log(1.),.15,4.5,.06,np.log(1.)],
          [1.0,4.5,.03,np.log(.3),.1,4.5,.03,np.log(1.2)],
        ][:starts]
    else:
        lb=np.array([0.001,-5,0.0,0.001,-5,0.0,np.log(.12)])
        ub=np.array([4,10,.20,4,10,.20,np.log(3.0)])
        initlist=[
          [1.0,4.4,.005,.10,4.4,.09,np.log(.5)],
          [1.2,4.0,.01,.12,4.8,.07,np.log(.7)],
          [.8,4.8,.0,.08,4.2,.11,np.log(.4)],
          [1.5,4.2,.015,.15,4.5,.06,np.log(1.)],
          [1.0,4.5,.03,.1,4.5,.03,np.log(.7)],
        ][:starts]
    best=None
    for p0 in initlist:
        r=least_squares(resid,np.array(p0),bounds=(lb,ub),x_scale="jac",max_nfev=25000,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        if best is None or r.cost<best.cost: best=r
    # country-cluster sandwich. Rows are stacked EI then CI.
    J,e=best.jac,best.fun; bread=np.linalg.pinv(J.T@J); meat=np.zeros((len(best.x),len(best.x)))
    # Stack country codes for the two equations.
    cl=np.r_[codes,codes]
    for cc in np.unique(cl):
        m=cl==cc; sc=J[m].T@e[m]; meat+=np.outer(sc,sc)
    G=n; V=bread@meat@bread*G/(G-1)
    thE,muE,gE,tauE,thC,muC,gC,tauC=unpack(best.x)
    return {"params":best.x,"V":V,"success":best.success,"cost":best.cost,"nfev":best.nfev,
            "thetaE":thE,"muE":muE,"gammaE":gE,"tauE":tauE,
            "thetaC":thC,"muC":muC,"gammaC":gC,"tauC":tauC,"countries":n,"observations":len(df)}



def fit_fixed_tau(df, tau_fixed=1.0):
    a=make_arrays(df); x,t,codes,n=a["x"],a["t"],a["codes"],a["n"]
    def one_fit(y, start):
        def raw(p):
            th,mu,gam=p
            return -th*tau_fixed*np.logaddexp(0.0,(x-mu+gam*t)/tau_fixed)
        def resid(p): return y-demean(raw(p),codes,n)
        r=least_squares(resid,np.array(start),bounds=([.001,-5,0.0],[4,10,.2]),x_scale="jac",max_nfev=25000)
        J,e=r.jac,r.fun; bread=np.linalg.pinv(J.T@J); meat=np.zeros((3,3))
        for cc in range(n):
            m=codes==cc; sc=J[m].T@e[m]; meat+=np.outer(sc,sc)
        V=bread@meat@bread*n/(n-1)
        return r.x,V,r.cost,r.success
    e=one_fit(a["YE"],[1.0,4.5,.005]); c=one_fit(a["YC"],[.1,4.5,.09])
    return {"tau":tau_fixed,"thetaE":e[0][0],"muE":e[0][1],"gammaE":e[0][2],"se_thetaE":np.sqrt(e[1][0,0]),"se_gammaE":np.sqrt(e[1][2,2]),
            "thetaC":c[0][0],"muC":c[0][1],"gammaC":c[0][2],"se_thetaC":np.sqrt(c[1][0,0]),"se_gammaC":np.sqrt(c[1][2,2]),
            "SSR":2*(e[2]+c[2]),"success":e[3] and c[3],"observations":len(df),"countries":df.iso_code.nunique()}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("data",type=Path); ap.add_argument("--outdir",type=Path,default=Path("output_system_dispersion"))
    args=ap.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.data)
    d=d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")].copy()
    d=d.dropna(subset=["population","gdp","primary_energy_consumption","co2"])
    d=d[(d.year>=1965)&(d.year<=2022)&(d.gdp>0)&(d.population>0)&(d.primary_energy_consumption>0)&(d.co2>0)].copy()
    d["y"]=d.gdp/d.population/1000; d["lnEI"]=np.log(d.primary_energy_consumption/d.gdp); d["lnCI"]=np.log(d.co2/d.primary_energy_consumption); d["t"]=d.year-1990
    print(f"Sample: {len(d)} obs, {d.iso_code.nunique()} countries")
    fixed=fit_fixed_tau(d,1.0)
    sep=fit_system(d,True); com=fit_system(d,False)
    # Wald test tauE=tauC, in log-parameter space: delta = logtauE-logtauC.
    p=sep["params"]; V=sep["V"]
    # In unrestricted vector [thE,muE,gE,logtauE,thC,muC,gC,logtauC].
    delta=p[3]-p[7]; grad=np.zeros(8); grad[3]=1; grad[7]=-1
    var=float(grad@V@grad); wald=delta**2/var if var>0 else np.nan; pv=float(1-chi2.cdf(wald,1))
    # SSR reduction, using residual sums (parameters differ by one).
    out=[{"specification":"fixed_tau_1","SSR":fixed["SSR"],"N":fixed["observations"],"countries":fixed["countries"],"success":fixed["success"],**{k:v for k,v in fixed.items() if k not in ["SSR","N","countries","success"]}}]
    for label,r in [("common_tau_free",com),("separate_tau_free",sep)]:
        se=np.sqrt(np.maximum(0,np.diag(r["V"])))
        if label=="common_tau_free":
            values={"tau_common":r["tauE"],"thetaE":r["thetaE"],"muE":r["muE"],"gammaE":r["gammaE"],"thetaC":r["thetaC"],"muC":r["muC"],"gammaC":r["gammaC"]}
            ses={"se_tau_common":r["tauE"]*se[6],"se_thetaE":se[0],"se_gammaE":se[2],"se_thetaC":se[3],"se_gammaC":se[5]}
        else:
            values={"tauE":r["tauE"],"thetaE":r["thetaE"],"muE":r["muE"],"gammaE":r["gammaE"],"tauC":r["tauC"],"thetaC":r["thetaC"],"muC":r["muC"],"gammaC":r["gammaC"]}
            ses={"se_tauE":r["tauE"]*se[3],"se_thetaE":se[0],"se_gammaE":se[2],"se_tauC":r["tauC"]*se[7],"se_thetaC":se[4],"se_gammaC":se[6]}
        out.append({"specification":label,"SSR":2*r["cost"],"N":r["observations"],"countries":r["countries"],"success":r["success"],**values,**ses})
    tab=pd.DataFrame(out); tab.to_csv(args.outdir/"activity_specific_dispersion_estimates.csv",index=False)
    test=pd.DataFrame([{"null":"tau_E = tau_C","log_tau_difference":delta,"se_log_difference":np.sqrt(var),"Wald_chi2":wald,"p_value":pv,
                        "SSR_common_tau":2*com["cost"],"SSR_separate_tau":2*sep["cost"],"SSR_reduction":2*(com["cost"]-sep["cost"])}])
    test.to_csv(args.outdir/"activity_specific_dispersion_test.csv",index=False)
    print(tab.to_string(index=False)); print(test.to_string(index=False))
    # Save reproducible parameters and fitted activation shares.
    a=make_arrays(d); tt=d[["iso_code","country","year","y","lnEI","lnCI"]].copy()
    for key,fit in [("E",sep)]:
        tau=fit["tauE"]; tt["Lambda_E"]=1/(1+np.exp(-np.clip((np.log(tt.y)-fit["muE"]+fit["gammaE"]*(tt.year-1990))/tau,-40,40)))
        tau=fit["tauC"]; tt["Lambda_C"]=1/(1+np.exp(-np.clip((np.log(tt.y)-fit["muC"]+fit["gammaC"]*(tt.year-1990))/tau,-40,40)))
    tt.to_csv(args.outdir/"fitted_activity_activation_shares.csv",index=False)

if __name__=="__main__": main()
