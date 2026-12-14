#!/usr/bin/env python3
"""Independent electricity-adoption checks for KI_EKC.

Data:
  * OWID Energy country-year electricity generation shares.
  * Model-implied Lambda_C from the legacy CO2/primary-energy intensity fit.
  * Legacy OWID CO2 data for subsequent whole-economy EI and CI changes.

The script separates (i) contemporaneous convergent-validity associations,
(ii) full-sample lead associations, (iii) a strict pre-2000 temporal holdout,
and (iv) whether realised prior electricity adoption predicts later EI/CI.
No regression is interpreted causally. Electricity shares validate fuel-switching
only, not industrial or household energy-efficiency adoption.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

ENERGY_REQUIRED=["iso_code","year","low_carbon_share_elec","coal_share_elec","nuclear_share_elec",
                 "hydro_share_elec","wind_share_elec","solar_share_elec"]


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def demean_group(v, groups):
    x=np.asarray(v,float); one=x.ndim==1
    if one:x=x[:,None]
    _,inv=np.unique(groups,return_inverse=True); n=inv.max()+1
    cnt=np.bincount(inv,minlength=n).astype(float)
    out=np.empty_like(x)
    for j in range(x.shape[1]):
        sm=np.bincount(inv,weights=x[:,j],minlength=n)
        out[:,j]=x[:,j]-(sm/np.maximum(cnt,1))[inv]
    return out[:,0] if one else out


def twoway_demean(v,country,year,tol=1e-10,max_iter=2000):
    x=np.asarray(v,float); one=x.ndim==1
    if one:x=x[:,None]
    z=x.copy()
    for _ in range(max_iter):
        old=z.copy()
        z=demean_group(z,country)
        z=demean_group(z,year)
        if np.max(np.abs(z-old))<tol:break
    return z[:,0] if one else z


def fe_cluster_ols(df,outcome,regressors):
    d=df.dropna(subset=[outcome]+regressors+['iso_code','year']).copy()
    if d.empty:raise ValueError(f"No usable observations for {outcome}")
    y=twoway_demean(d[outcome].to_numpy(float),d.iso_code.to_numpy(),d.year.to_numpy())
    X=twoway_demean(d[regressors].to_numpy(float),d.iso_code.to_numpy(),d.year.to_numpy())
    b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b
    bread=np.linalg.pinv(X.T@X); meat=np.zeros((len(regressors),len(regressors)))
    cl=d.iso_code.to_numpy()
    for c in np.unique(cl):
        m=cl==c; sc=X[m].T@e[m]; meat+=np.outer(sc,sc)
    G=d.iso_code.nunique(); n=len(d); k=len(regressors)
    correction=(G/max(G-1,1))*((n-1)/max(n-k-1,1))
    V=correction*bread@meat@bread
    se=np.sqrt(np.maximum(np.diag(V),0)); p=2*norm.sf(np.abs(b/np.maximum(se,1e-15)))
    ssr=float(e@e); tss=float(y@y)
    return {'N':n,'countries':G,'coef':b,'se':se,'p':p,'cov':V,'SSR':ssr,
            'within_R2':1-ssr/tss if tss else np.nan,'data':d}


def prepare_energy(path):
    e=pd.read_csv(path,low_memory=False)
    miss=[c for c in ENERGY_REQUIRED if c not in e]
    if miss:raise ValueError(f"OWID Energy CSV missing: {miss}")
    extras=[c for c in ['country','gdp','population','carbon_intensity_elec','energy_per_gdp'] if c in e]
    e=e[list(dict.fromkeys(ENERGY_REQUIRED+extras))].copy()
    e=e[e.iso_code.notna()&~e.iso_code.astype(str).str.startswith('OWID_')].copy()
    e['year']=pd.to_numeric(e.year,errors='coerce')
    for c in ENERGY_REQUIRED[2:]+[c for c in ['gdp','population','carbon_intensity_elec','energy_per_gdp'] if c in e]:
        e[c]=pd.to_numeric(e[c],errors='coerce')
    e=e[e.year.between(1980,2022)].copy()
    for c in ENERGY_REQUIRED[2:]:e.loc[(e[c]<0)|(e[c]>100),c]=np.nan
    if {'gdp','population'}.issubset(e.columns):
        e['ln_gdp_pc']=np.log((e.gdp/e.population).where((e.gdp>0)&(e.population>0)))
        e['ln_gdp_pc2']=e.ln_gdp_pc**2;e['ln_gdp_pc3']=e.ln_gdp_pc**3
    return e.sort_values(['iso_code','year']).drop_duplicates(['iso_code','year'],keep='last')


def add_income_polynomials(d):
    if 'ln_gdp_pc' not in d:
        d['ln_gdp_pc']=np.log((d.gdp/d.population).where((d.gdp>0)&(d.population>0)))
        d['ln_gdp_pc2']=d.ln_gdp_pc**2;d['ln_gdp_pc3']=d.ln_gdp_pc**3
    return d


def merge_full_activation(e,a):
    z=e.merge(a[['iso_code','year','Lambda_C','Lambda_E']],on=['iso_code','year'],how='inner')
    return add_income_polynomials(z)


def add_future_shares(d,h,predictor):
    cols=['iso_code','year','low_carbon_share_elec','coal_share_elec','nuclear_share_elec',
          'hydro_share_elec','wind_share_elec','solar_share_elec']
    f=d[cols].copy();f['year']=f.year-h
    f=f.rename(columns={c:f'{c}_future' for c in cols if c not in ['iso_code','year']})
    z=d.merge(f,on=['iso_code','year'],how='inner')
    z=z[z.year<=2022-h].copy()
    z[f'd_lowcarbon_{h}']=z.low_carbon_share_elec_future-z.low_carbon_share_elec
    z[f'coal_reduction_{h}']=z.coal_share_elec-z.coal_share_elec_future
    for tech in ['nuclear','hydro','wind','solar']:
        z[f'd_{tech}_{h}']=z[f'{tech}_share_elec_future']-z[f'{tech}_share_elec']
    return z


def estimate_level_validation(z,pred_col,label):
    rows=[];controls=['ln_gdp_pc','ln_gdp_pc2','ln_gdp_pc3']
    outcomes=['low_carbon_share_elec','coal_share_elec','nuclear_share_elec','hydro_share_elec','wind_share_elec','solar_share_elec']
    if 'carbon_intensity_elec' in z.columns: outcomes.append('carbon_intensity_elec')
    for out in outcomes:
        if out=='carbon_intensity_elec': z=z[z.carbon_intensity_elec>0].copy()
        for model,regs in [('flexible_income_only',controls),('plus_activation_share',controls+[pred_col])]:
            r=fe_cluster_ols(z,out,regs)
            k=regs.index(pred_col) if pred_col in regs else None
            rows.append({'predictor_sample':label,'outcome':out,'model':model,'N':r['N'],'countries':r['countries'],
                         'within_R2':r['within_R2'],'SSR':r['SSR'],
                         'activation_coef_pp':r['coef'][k] if k is not None else np.nan,
                         'activation_se':r['se'][k] if k is not None else np.nan,
                         'activation_p':r['p'][k] if k is not None else np.nan})
    out=pd.DataFrame(rows)
    mask=(out.model=='plus_activation_share')
    out.loc[mask,'activation_q_BH']=multipletests(out.loc[mask,'activation_p'],method='fdr_bh')[1]
    return out


def estimate_lead_validation(z,h,pred_col,label,start_min=None,start_max=None):
    z=add_future_shares(z,h,pred_col)
    if start_min is not None:z=z[z.year>=start_min]
    if start_max is not None:z=z[z.year<=start_max]
    controls=['low_carbon_share_elec','coal_share_elec','ln_gdp_pc','ln_gdp_pc2','ln_gdp_pc3']
    rows=[]
    for out in [f'd_lowcarbon_{h}',f'coal_reduction_{h}',f'd_nuclear_{h}',f'd_hydro_{h}',f'd_wind_{h}',f'd_solar_{h}']:
        for model,regs in [('flexible_income_and_initial_mix',controls),('plus_activation_share',controls+[pred_col])]:
            r=fe_cluster_ols(z,out,regs);k=regs.index(pred_col) if pred_col in regs else None
            rows.append({'predictor_sample':label,'horizon_years':h,'outcome':out,'model':model,'N':r['N'],
                         'countries':r['countries'],'within_R2':r['within_R2'],'SSR':r['SSR'],
                         'activation_coef_pp':r['coef'][k] if k is not None else np.nan,
                         'activation_se':r['se'][k] if k is not None else np.nan,
                         'activation_p':r['p'][k] if k is not None else np.nan})
    out=pd.DataFrame(rows);mask=(out.model=='plus_activation_share')
    out.loc[mask,'activation_q_BH']=multipletests(out.loc[mask,'activation_p'],method='fdr_bh')[1]
    return out,z


def fit_preperiod_activation(co2,train_end=1999,tau_fixed=1.0):
    d=co2[co2.iso_code.notna()&~co2.iso_code.astype(str).str.startswith('OWID_')].copy()
    d=d.dropna(subset=['gdp','population','co2','primary_energy_consumption'])
    d=d[(d.year>=1965)&(d.year<=train_end)&(d.gdp>0)&(d.population>0)&(d.co2>0)&(d.primary_energy_consumption>0)].copy()
    d['y']=d.gdp/d.population/1000.0;d['x']=np.log(d.y);d['t']=d.year-1990
    d['lnCI']=np.log(d.co2/d.primary_energy_consumption)
    codes,ids=pd.factorize(d.iso_code);ng=len(ids);obs=d.lnCI.to_numpy(float)
    obs_dm=demean_group(obs,codes)
    def model(p):
        theta,mu,gamma=p
        q=(d.x.to_numpy()-mu+gamma*d.t.to_numpy())/tau_fixed
        return -theta*tau_fixed*np.logaddexp(0.0,q)
    def fun(p):return obs_dm-demean_group(model(p),codes)
    starts=[[.17,3.8,.12],[.3,4.0,.08],[.1,3.0,.05],[.5,4.5,.1]]
    best=None
    for x0 in starts:
        r=least_squares(fun,np.asarray(x0),bounds=([.001,-5,0.0],[4.0,10.0,.2]),x_scale='jac',
                        max_nfev=15000,ftol=1e-11,xtol=1e-11,gtol=1e-9)
        if best is None or r.cost<best.cost:best=r
    resid=best.fun;J=best.jac;bread=np.linalg.pinv(J.T@J);meat=np.zeros((3,3))
    for g in range(ng):
        m=codes==g;sc=J[m].T@resid[m];meat+=np.outer(sc,sc)
    G=ng;n=len(d);k=3;V=(G/(G-1))*((n-1)/(n-k-1))*bread@meat@bread
    se=np.sqrt(np.maximum(np.diag(V),0))
    out={'train_start':1965,'train_end':train_end,'N':n,'countries':ng,'tau_fixed':tau_fixed,
         'theta_C':float(best.x[0]),'mu_C':float(best.x[1]),'gamma_C':float(best.x[2]),
         'se_theta_C':float(se[0]),'se_mu_C':float(se[1]),'se_gamma_C':float(se[2]),
         'SSR':float(2*best.cost),'success':bool(best.success),'optimizer_message':str(best.message)}
    return out


def add_frozen_activation(e,co2,params):
    d=co2[co2.iso_code.notna()&~co2.iso_code.astype(str).str.startswith('OWID_')].copy()
    d=d.dropna(subset=['gdp','population']);d=d[(d.gdp>0)&(d.population>0)]
    d['y_co2']=d.gdp/d.population/1000.0
    th,mu,gam,tau=params['theta_C'],params['mu_C'],params['gamma_C'],params['tau_fixed']
    z=(np.log(d.y_co2)-mu+gam*(d.year-1990))/tau
    d['Lambda_C_preperiod']=1/(1+np.exp(-np.clip(z,-40,40)))
    return e.merge(d[['iso_code','year','Lambda_C_preperiod','y_co2']],on=['iso_code','year'],how='inner')


def prior_adoption_future_intensity(e,co2,h=5):
    keys=['iso_code','year']
    p=e[['iso_code','year','low_carbon_share_elec','coal_share_elec']].copy();p['year']=p.year+h
    p=p.rename(columns={'low_carbon_share_elec':'lowcarbon_past','coal_share_elec':'coal_past'})
    z=e.merge(p,on=keys,how='inner')
    z['prior_clean_adoption']=z.low_carbon_share_elec-z.lowcarbon_past
    z['prior_coal_reduction']=z.coal_past-z.coal_share_elec
    c=co2[co2.iso_code.notna()&~co2.iso_code.astype(str).str.startswith('OWID_')][['iso_code','year','co2','primary_energy_consumption','gdp','population']].copy()
    c=c.dropna(subset=['co2','primary_energy_consumption','gdp','population'])
    c=c[(c.co2>0)&(c.primary_energy_consumption>0)&(c.gdp>0)&(c.population>0)]
    c['lnCI']=np.log(c.co2/c.primary_energy_consumption);c['lnEI']=np.log(c.primary_energy_consumption/c.gdp)
    for var in ['lnCI','lnEI']:
        cur=c[['iso_code','year',var]].copy();f=cur.copy();f['year']=f.year-h
        f=f.rename(columns={var:f'{var}_future'})
        z=z.merge(cur,on=keys,how='left').merge(f,on=keys,how='left')
        z[f'd_{var}_future']=z[f'{var}_future']-z[var]
    # electricity CI in the OWID Energy file: prior clean adoption predicts future change.
    if 'carbon_intensity_elec' in e:
        cur=e[['iso_code','year','carbon_intensity_elec']].copy();f=cur.copy();f['year']=f.year-h
        f=f.rename(columns={'carbon_intensity_elec':'carbon_intensity_elec_future'})
        z=z.merge(f,on=keys,how='left')
        z['d_lnCI_electricity_future']=np.log(z.carbon_intensity_elec_future.where(z.carbon_intensity_elec_future>0))-np.log(z.carbon_intensity_elec.where(z.carbon_intensity_elec>0))
    z=add_income_polynomials(z)
    rows=[]
    for outcome,initial in [('d_lnCI_future','lnCI'),('d_lnEI_future','lnEI'),('d_lnCI_electricity_future','carbon_intensity_elec')]:
        if outcome not in z:continue
        controls=[initial,'low_carbon_share_elec','coal_share_elec','ln_gdp_pc','ln_gdp_pc2','ln_gdp_pc3']
        for model,regs in [('baseline',controls),('plus_prior_clean_adoption',controls+['prior_clean_adoption']),
                           ('plus_prior_coal_reduction',controls+['prior_coal_reduction'])]:
            d=z.dropna(subset=[outcome]+regs).copy()
            if outcome=='d_lnCI_electricity_future':d=d[d.carbon_intensity_elec>0]
            r=fe_cluster_ols(d,outcome,regs)
            for reg in ['prior_clean_adoption','prior_coal_reduction']:
                if reg in regs:
                    k=regs.index(reg)
                    rows.append({'outcome':outcome,'model':model,'regressor':reg,'coef':r['coef'][k],
                                 'se':r['se'][k],'p':r['p'][k],'N':r['N'],'countries':r['countries'],
                                 'within_R2':r['within_R2'],'SSR':r['SSR']})
    return pd.DataFrame(rows),z



def partial_binned_relation(df, outcome, predictor, controls, bins=20):
    d=df.dropna(subset=[outcome,predictor]+controls+['iso_code','year']).copy()
    y=twoway_demean(d[outcome].to_numpy(float),d.iso_code.to_numpy(),d.year.to_numpy())
    X=twoway_demean(d[controls].to_numpy(float),d.iso_code.to_numpy(),d.year.to_numpy())
    x=twoway_demean(d[predictor].to_numpy(float),d.iso_code.to_numpy(),d.year.to_numpy())
    by=np.linalg.lstsq(X,y,rcond=None)[0]; bx=np.linalg.lstsq(X,x,rcond=None)[0]
    ry=y-X@by; rx=x-X@bx
    q=pd.qcut(pd.Series(rx),q=bins,labels=False,duplicates='drop')
    z=pd.DataFrame({'x':rx,'y':ry,'bin':q}).dropna()
    return z.groupby('bin').agg(x=('x','mean'),y=('y','mean'),n=('y','size')).reset_index()


def make_partial_plot(full, holdout, outpath):
    controls=['ln_gdp_pc','ln_gdp_pc2','ln_gdp_pc3']
    fig,axs=plt.subplots(2,2,figsize=(10.5,7.2))
    specs=[(full,'Lambda_C','low_carbon_share_elec','Full-sample fit: low-carbon share'),
           (full,'Lambda_C','coal_share_elec','Full-sample fit: coal share'),
           (holdout,'Lambda_C_preperiod','low_carbon_share_elec','Pre-2000 frozen fit: low-carbon share'),
           (holdout,'Lambda_C_preperiod','coal_share_elec','Pre-2000 frozen fit: coal share')]
    for ax,(d,pred,out,title) in zip(axs.ravel(),specs):
        b=partial_binned_relation(d,out,pred,controls)
        ax.plot(b.x,b.y,marker='o',linewidth=1.5)
        ax.axhline(0,linewidth=.8,linestyle=':');ax.axvline(0,linewidth=.8,linestyle=':')
        ax.set_title(title,fontsize=10);ax.set_xlabel('Residualised activation share');ax.set_ylabel('Residualised electricity share (pp)')
    fig.suptitle('Activation share and observed electricity mix',fontsize=13)
    fig.text(.5,.01,'Binned partial relationships after country and year effects and cubic log-income controls.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.035,1,.95]);fig.savefig(outpath,dpi=200);plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--energy',type=Path,required=True);ap.add_argument('--activation',type=Path,required=True)
    ap.add_argument('--co2',type=Path,required=True);ap.add_argument('--outdir',type=Path,default=Path('adoption_validation_results'))
    ap.add_argument('--horizons',type=int,nargs='+',default=[5,10]);ap.add_argument('--preperiod-end',type=int,default=1999)
    args=ap.parse_args();args.outdir.mkdir(parents=True,exist_ok=True)
    e=prepare_energy(args.energy);a=pd.read_csv(args.activation);co2=pd.read_csv(args.co2,low_memory=False)
    a=a[['iso_code','year','Lambda_C','Lambda_E']].copy();a['year']=pd.to_numeric(a.year,errors='coerce')
    full=merge_full_activation(e,a)
    # Focus the independent electricity-mix comparison on the modern transition period.
    full=full[full.year>=1990].copy()
    # Contemporaneous independent outcome levels.
    levels=estimate_level_validation(full,'Lambda_C','full_sample_fit_1965_2022_1990_onward')
    levels.to_csv(args.outdir/'activation_vs_current_electricity_mix.csv',index=False)
    # Full-sample lead associations: independent electricity outcomes, but not a temporal holdout.
    lead_rows=[];lead_panels=[]
    for h in args.horizons:
        rr,pp=estimate_lead_validation(full,h,'Lambda_C','full_sample_fit_1965_2022_1990_onward',start_min=1990,start_max=2022-h)
        lead_rows.append(rr);lead_panels.append(pp)
    leads=pd.concat(lead_rows,ignore_index=True);leads.to_csv(args.outdir/'full_sample_activation_vs_future_adoption.csv',index=False)
    # Strict time split. Parameters estimated only through preperiod_end; frozen thereafter.
    pars=fit_preperiod_activation(co2,args.preperiod_end,tau_fixed=1.0)
    frozen=add_frozen_activation(e,co2,pars)
    hold=frozen[frozen.year>=args.preperiod_end+1].copy()
    hold=add_income_polynomials(hold)
    hold=hold[hold.year>=2000].copy()
    hold_levels=estimate_level_validation(hold,'Lambda_C_preperiod',f'preperiod_fit_through_{args.preperiod_end}')
    hold_levels.to_csv(args.outdir/'preperiod_holdout_current_adoption.csv',index=False)
    hold_leads=[]
    for h in args.horizons:
        rr,_=estimate_lead_validation(hold,h,'Lambda_C_preperiod',f'preperiod_fit_through_{args.preperiod_end}',
                                      start_min=args.preperiod_end+1,start_max=2022-h)
        hold_leads.append(rr)
    hold_leads=pd.concat(hold_leads,ignore_index=True);hold_leads.to_csv(args.outdir/'preperiod_holdout_future_adoption.csv',index=False)
    (args.outdir/'preperiod_activation_parameters.json').write_text(json.dumps(pars,indent=2))
    make_partial_plot(full,hold,args.outdir/'activation_vs_observed_mix_partial.png')
    # Actual prior technology adoption and subsequent whole-economy/electricity intensity changes.
    prior,prior_panel=prior_adoption_future_intensity(e,co2,h=5)
    prior.to_csv(args.outdir/'prior_actual_adoption_vs_future_intensity.csv',index=False)
    prior_panel.to_csv(args.outdir/'prior_actual_adoption_intensity_panel.csv',index=False)
    # Store compact analysis sample, data hashes and method choices.
    full.to_csv(args.outdir/'activation_electricity_overlap_panel.csv',index=False)
    meta={'energy_file':str(args.energy),'energy_sha256':sha256(args.energy),'activation_file':str(args.activation),
          'activation_sha256':sha256(args.activation),'legacy_co2_file':str(args.co2),'legacy_co2_sha256':sha256(args.co2),
          'energy_rows_1980_2022':len(e),'energy_activation_overlap_rows':len(full),'overlap_countries':int(full.iso_code.nunique()),
          'energy_years':[int(e.year.min()),int(e.year.max())],'lead_horizons':args.horizons,'preperiod_training_end':args.preperiod_end,
          'preperiod_tau_fixed':1.0,'shares_unit':'percentage points 0-100',
          'all_regressions':'country and year fixed effects; country-clustered SE; cubic log income controls',
          'interpretation':'descriptive/predictive associations only; no causal interpretation'}
    (args.outdir/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    print('\nContemporaneous current technology mix:')
    print(levels[(levels.model=='plus_activation_share')][['outcome','N','countries','activation_coef_pp','activation_se','activation_p','activation_q_BH']].to_string(index=False))
    print('\nFull-sample Lambda_C and future adoption:')
    print(leads[(leads.model=='plus_activation_share')][['horizon_years','outcome','N','activation_coef_pp','activation_se','activation_p','activation_q_BH']].to_string(index=False))
    print('\nStrict pre-period holdout current technology mix:')
    print(hold_levels[(hold_levels.model=='plus_activation_share')][['outcome','N','activation_coef_pp','activation_se','activation_p','activation_q_BH']].to_string(index=False))
    print('\nStrict pre-period holdout future adoption:')
    print(hold_leads[(hold_leads.model=='plus_activation_share')][['horizon_years','outcome','N','activation_coef_pp','activation_se','activation_p','activation_q_BH']].to_string(index=False))
    print('\nActual prior adoption and subsequent intensity:')
    print(prior.to_string(index=False))
    print('\nPre-period parameters:',json.dumps(pars,indent=2))
    print('\nRun metadata:',json.dumps(meta,indent=2))

if __name__=='__main__':main()
