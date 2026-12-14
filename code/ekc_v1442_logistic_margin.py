# v14.42 streamlining: time-series margin and delta-method s.e. for the group-specific logistic system.
# Usage: python3 ekc_v1442_logistic_margin.py <owid-co2-data.csv>; needs ekc_system_dispersion.py (repo legacy_core/code/empirical) saved as sysdisp.py next to this file.
# Output: common tau margin 0.0209 (0.0185); separate tau margin 0.0206 (0.0128); theta_E share 0.765 / 0.769.
import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sysdisp import fit_system
d=pd.read_csv(sys.argv[1])
d=d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")].copy()
d=d.dropna(subset=["population","gdp","primary_energy_consumption","co2"])
d=d[(d.year>=1965)&(d.year<=2022)&(d.gdp>0)&(d.population>0)&(d.primary_energy_consumption>0)&(d.co2>0)].copy()
d["y"]=d.gdp/d.population/1000; d["lnEI"]=np.log(d.primary_energy_consumption/d.gdp); d["lnCI"]=np.log(d.co2/d.primary_energy_consumption); d["t"]=d.year-1990
gy=0.022112505550356452
for sep in [False, True]:
    r=fit_system(d,sep); p=r["params"]; V=r["V"]
    if sep: iE,igE,iC,igC=0,2,4,6
    else: iE,igE,iC,igC=0,2,3,5
    m=p[iE]*(gy+p[igE])+p[iC]*(gy+p[igC])-gy
    g=np.zeros(len(p)); g[iE]=gy+p[igE]; g[igE]=p[iE]; g[iC]=gy+p[igC]; g[igC]=p[iC]
    print('separate' if sep else 'common', 'SSR',2*r['cost'], 'thE',p[iE],'thC',p[iC],'gE',p[igE],'gC',p[igC],'share',p[iE]/(p[iE]+p[iC]),'margin',m,'se',np.sqrt(g@V@g), flush=True)
