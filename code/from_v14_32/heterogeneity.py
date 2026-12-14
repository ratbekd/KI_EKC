import pandas as pd, numpy as np, statsmodels.formula.api as smf
from pathlib import Path
import sys
# Usage: python3 v1432_heterogeneity.py <tes_matched_panel.csv> <owid_energy_official_TES.csv> <output_dir>
out=Path(sys.argv[3]); out.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(sys.argv[1]); e=pd.read_csv(sys.argv[2],usecols=['iso_code','year','fossil_fuels_electricity_share_pct'])
a=a.merge(e,on=['iso_code','year'],how='left')
a=a[(a.year>=2000)&(a.year<=2022)].copy()
a['ln_EI_TES']=np.log(a.energy_tes_twh*1e9/a.gdp)
a['ln_EI_legacy']=np.log(a.energy_legacy_twh*1e9/a.gdp)
a['ln_CI_TES']=np.log(a.co2_mt/a.energy_tes_twh)
a['ln_CI_legacy']=np.log(a.co2_mt/a.energy_legacy_twh)
base=a[a.year.between(2000,2004)].groupby('iso_code').agg(y0=('ln_y','mean'),fossil0=('fossil_fuels_electricity_share_pct','mean'),ci0=('ln_CI_TES','mean'),ei0=('ln_EI_TES','mean'),n0=('ln_y','count'))
base=base[base.n0>=3]; base['income_q']=pd.qcut(base.y0,4,labels=['Q1','Q2','Q3','Q4']);base['fossil_high']=(base.fossil0>=base.fossil0.median()).astype(float)
a=a.merge(base[['y0','fossil0','ci0','ei0','income_q','fossil_high']],left_on='iso_code',right_index=True,how='inner')
a['time']=(a.year-2000)/10
res=[]
for dep in ['ln_EI_TES','ln_EI_legacy','ln_CI_TES','ln_CI_legacy']:
 d=a.dropna(subset=[dep,'ln_y','fossil0','ci0','ei0']).copy()
 # country FE + year FE + initial-income group x trend and fossil exposure x trend; year FE absorbs common trend
 form=f'{dep} ~ C(iso_code)+C(year)+ ln_y + I(ln_y**2) + time:C(income_q) + time:fossil0 + time:ci0 + time:ei0'
 fit=smf.ols(form,d).fit(cov_type='cluster',cov_kwds={'groups':d.iso_code})
 for term in fit.params.index:
  if 'time:' in term:
   res.append(dict(outcome=dep,term=term,coef=fit.params[term],se=fit.bse[term],p=fit.pvalues[term],n=len(d),countries=d.iso_code.nunique()))
 # long differences 2000-04 to 2018-22, annualized
 b=d[d.year.between(2000,2004)].groupby('iso_code').agg(initial=(dep,'mean'),init_y=('ln_y','mean'),init_fossil=('fossil0','mean'))
 z=d[d.year.between(2018,2022)].groupby('iso_code').agg(final=(dep,'mean'),final_y=('ln_y','mean'))
 l=b.join(z,how='inner').dropna();l['growth']=(l.final-l.initial)/18;l['income_growth']=(l.final_y-l.init_y)/18
 l=l.join(base[['income_q']],how='left');l=l.reset_index()
 if len(l)>50:
  fit2=smf.ols('growth ~ C(income_q) + income_growth + initial + init_fossil',l).fit(cov_type='HC3')
  for term in fit2.params.index:
   if 'income_q' in term or term=='init_fossil':res.append(dict(outcome=dep+'_longdiff',term=term,coef=fit2.params[term],se=fit2.bse[term],p=fit2.pvalues[term],n=len(l),countries=len(l)))
  l.to_csv(out/f'longdiff_{dep}.csv',index=False)
a.to_csv(out/'heterogeneity_panel.csv',index=False)
pd.DataFrame(res).to_csv(out/'heterogeneity_results.csv',index=False)
print(pd.DataFrame(res).to_string(index=False))
