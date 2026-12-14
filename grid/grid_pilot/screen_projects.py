"""Conditional project screening, not a causal estimator or a dispatch model.
All monetary inputs must be in a common real-dollar year. Each row is one
independent project; shared upgrades must not be counted as independent costs.
"""
import argparse
import csv
import math
from pathlib import Path

FIELDS = ['project_id','mw_ac','capacity_factor','life_years','discount_rate',
          'delay_years','capex_usd_kw','noncapital_cost_usd_mwh','market_value_usd_mwh',
          'residual_co2_t_mwh','residual_carbon_value_usd_t','incremental_grid_usd_kw',
          'real_capex_reduction_fraction']


def screen(row):
    p = {k:float(row[k]) for k in FIELDS[1:]}
    if not all(math.isfinite(v) for v in p.values()): raise ValueError('nonfinite input')
    if p['mw_ac']<=0 or not 0<p['capacity_factor']<=1 or p['life_years']<=0 or p['discount_rate']<0 or p['delay_years']<0:
        raise ValueError('invalid size, capacity factor, lifetime, discount rate or delay')
    for k in ['capex_usd_kw','noncapital_cost_usd_mwh','incremental_grid_usd_kw']:
        if p[k]<0: raise ValueError('negative cost')
    if not 0<=p['real_capex_reduction_fraction']<=1: raise ValueError('invalid reduction fraction')
    r=p['discount_rate']; t=p['life_years']; d=(1+r)**(-p['delay_years'])
    ann=t if r==0 else (1-(1+r)**(-t))/r
    # Generation capex is incurred at commissioning. Incremental grid cost is incurred today.
    e=8.76*p['capacity_factor']*ann  # lifetime discounted MWh per kW
    v=p['market_value_usd_mwh'] + p['residual_co2_t_mwh']*p['residual_carbon_value_usd_t'] - p['noncapital_cost_usd_mwh']
    k=p['capex_usd_kw']; n=p['incremental_grid_usd_kw']; f=p['real_capex_reduction_fraction']
    base=d*(v*e-k)-n
    cheap=base+d*f*k
    threshold=max(0,-base/(d*k)) if k>0 else (0 if base>=0 else math.inf)
    size=p['mw_ac']*1000
    return dict(project_id=row['project_id'],base_npv_usd_kw=base,cheap_npv_usd_kw=cheap,
      base_grid_budget_usd_kw=d*(v*e-k),cheap_grid_budget_usd_kw=d*(v*e-(1-f)*k),
      required_capex_reduction_fraction=threshold,viable_at_base=int(base>=0),
      viable_after_reduction=int(cheap>=0),newly_viable=int(base<0<=cheap),
      capacity_mw=p['mw_ac'],incremental_option_value_usd=(max(cheap,0)-max(base,0))*size,
      discounted_avoided_co2_t=d*e*size*p['residual_co2_t_mwh'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with args.input.open(newline='') as f:
        reader=csv.DictReader(f)
        missing=set(FIELDS)-set(reader.fieldnames or [])
        if missing: raise ValueError(f'missing required columns: {sorted(missing)}')
        rows=list(reader)
    if not rows: raise ValueError('no input rows')
    ids=[x['project_id'] for x in rows]
    if len(set(ids))!=len(ids): raise ValueError('duplicate project IDs; resolve study revisions first')
    res=[screen(x) for x in rows]
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(res[0])); writer.writeheader(); writer.writerows(res)
    print(f'Projects/scenarios: {len(res)}; newly viable: {sum(x["newly_viable"] for x in res)}')

if __name__=='__main__': main()
