#!/usr/bin/env python3
"""Matched-country-year legacy substitution vs official OWID TES regression.

Does not approximate TES from legacy values. Requires actual official TES CSV.
All intensity measures use TWh energy / GDP; log coefficient invariant to fixed unit conversions.
"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

p=argparse.ArgumentParser()
p.add_argument('--tes',required=True,help='Official OWID Energy CSV (September 2026 release)')
p.add_argument('--co2',default='/mnt/data/owid-co2-data.csv')
p.add_argument('--legacy',default='/mnt/data/owid-energy-data.csv')
p.add_argument('--out',default='/mnt/data/tes_comparison')
p.add_argument('--tes-column',default='',help='Explicit column for total energy supply, if autodetection fails')
p.add_argument('--start',type=int,default=2000)
p.add_argument('--end',type=int,default=2022)
a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
for x in [a.tes,a.co2,a.legacy]:
 if not Path(x).is_file():raise FileNotFoundError(x)
co2=pd.read_csv(a.co2,low_memory=False)
legacy=pd.read_csv(a.legacy,low_memory=False)
tes=pd.read_csv(a.tes,low_memory=False)
for name,df in [('CO2',co2),('legacy',legacy),('TES',tes)]:
 if not {'iso_code','year'}.issubset(df):raise ValueError(f'{name} missing iso_code/year')
print('TES candidate columns:',[c for c in tes if 'energy' in c.lower() or 'supply' in c.lower()][:90])
candidates=[a.tes_column] if a.tes_column else ['total_energy_twh','total_energy_supply','total_energy_supply_twh','tes','tes_twh']
found=[c for c in candidates if c in tes]
if not found:raise ValueError('No unambiguous official TES level column found. Specify --tes-column after checking units. Do NOT use energy_per_gdp or a percentage share.')
col=found[0]
if any(k in col.lower() for k in ['per_capita','per_gdp','share','pct','change']):raise ValueError('TES column must be a total level, not a rate/share')
if col in ['tes','total_energy_supply']:
 print('WARNING: Verify the TES unit in official metadata: it must be TWh, matching primary_energy_consumption.')
co2=co2[['iso_code','year','co2','gdp','population']].rename(columns={'co2':'co2_mt'})
if 'primary_energy_consumption' not in legacy:raise ValueError('Missing legacy primary_energy_consumption')
legacy=legacy[['iso_code','year','primary_energy_consumption']].rename(columns={'primary_energy_consumption':'energy_legacy_twh'})
tes=tes[['iso_code','year',col]].rename(columns={col:'energy_tes_twh'})
for df in [co2,legacy,tes]:
 df.dropna(subset=['iso_code','year'],inplace=True)
 df.drop(df[df.iso_code.astype(str).str.startswith('OWID_')].index,inplace=True)
 df.drop(df[~df.year.between(a.start,a.end)].index,inplace=True)
 if df.duplicated(['iso_code','year']).any():raise ValueError('Duplicate country-years in input')
d=co2.merge(legacy,on=['iso_code','year'],validate='one_to_one').merge(tes,on=['iso_code','year'],validate='one_to_one')
for c in ['co2_mt','gdp','population','energy_legacy_twh','energy_tes_twh']:
 d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna(subset=['co2_mt','gdp','population','energy_legacy_twh','energy_tes_twh'])
d=d[(d[['co2_mt','gdp','population','energy_legacy_twh','energy_tes_twh']]>0).all(axis=1)].copy()
d['ln_y']=np.log(d.gdp/d.population)
d['tes_legacy_ratio']=d.energy_tes_twh/d.energy_legacy_twh
if len(d)<100:raise ValueError(f'Only {len(d)} valid observations; check TES units/coverage')
rows=[]
for typ,energy in [('legacy','energy_legacy_twh'),('official_TES','energy_tes_twh')]:
 d['ln_EI']=np.log(d[energy]/d.gdp)
 d['ln_CI']=np.log(d.co2_mt/d[energy])
 for outcome in ['ln_EI','ln_CI']:
  for design,formula in [('pooled_year_FE',f'{outcome} ~ ln_y + C(year)'),('country_year_FE',f'{outcome} ~ ln_y + C(year) + C(iso_code)')]:
   fit=smf.ols(formula,data=d).fit(cov_type='cluster',cov_kwds={'groups':d.iso_code})
   rows.append(dict(energy_definition=typ,outcome=outcome,design=design,coefficient=fit.params['ln_y'],se=fit.bse['ln_y'],p=fit.pvalues['ln_y'],N=len(d),countries=d.iso_code.nunique(),start=int(d.year.min()),end=int(d.year.max())))
results=pd.DataFrame(rows)
results.to_csv(out/'tes_matched_regressions.csv',index=False)
d.to_csv(out/'tes_matched_panel.csv',index=False)
manifest={'official_tes_column':col,'official_tes_units':'VERIFY TWh against official metadata','sample_n':len(d),'countries':int(d.iso_code.nunique()),'start':int(d.year.min()),'end':int(d.year.max()),'tes_legacy_ratio_median':float(d.tes_legacy_ratio.median()),'sha256':{str(Path(x).name):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in [a.tes,a.co2,a.legacy]}}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(results.to_string(index=False));print(json.dumps(manifest,indent=2))
