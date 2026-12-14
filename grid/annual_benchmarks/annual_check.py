"""Reprice the fixed v47 samples using five historical solar benchmarks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'grid_pilot'))
from run_pilot import rows, SOLAR, finite, identifier, write_csv
from screen_projects import screen, FIELDS

YEARS = range(2020, 2025)
REGIONS = ('West (non-ISO)', 'Southeast (non-ISO)', 'PJM')


def read(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def main(raw, pilot, extension, out):
    out.mkdir(parents=True, exist_ok=True)
    plants = rows(raw, SOLAR, 'Individual_Project_Data')
    fleet = [p for p in plants if p['Solar Tech Main'] == 'PV' and not p['Hybrid?']
             and finite(p['Solar COD Year']) and 2015 <= p['Solar COD Year'] <= 2019
             and finite(p['Solar Capacity MW-AC']) and p['Solar Capacity MW-AC'] > 0
             and all(finite(p[f'{y} Capacity Factor']) and 0 < p[f'{y} Capacity Factor'] <= 1 for y in YEARS)]
    values = {(r['BA'],r['Year']):r['Total Value ($ 2024/MWh)'] for r in
              rows(raw,SOLAR,'Energy+Capacity Value (PV only)',44)}
    weights = rows(raw,SOLAR,'PV Capacity&Generation by BA',32)
    locations = [(region,region,None,None) for region in REGIONS] + [
        ('Florida','Southeast (non-ISO)','FL','FPC'),
        ('North Carolina','Southeast (non-ISO)','NC','DUK'),
        ('South Carolina','Southeast (non-ISO)','SC','DUK')]
    benchmarks = {}
    for location,region,state,ba in locations:
        sample = [p for p in fleet if p['Region']==region and (not state or p['State']==state)]
        cap = sum(p['Solar Capacity MW-AC'] for p in sample)
        for year in YEARS:
            group = [r for r in weights if r['Region']==region and r['Year']==year
                     and (not ba or r['BA']==ba) and finite(r['UPV Delivered Generation'])
                     and r['UPV Delivered Generation']>0]
            used = [r for r in group if finite(values.get((r['BA'],year)))]
            gen = sum(r['UPV Delivered Generation'] for r in used)
            value = sum(r['UPV Delivered Generation']*values[r['BA'],year] for r in used)/gen
            cf = sum(p['Solar Capacity MW-AC']*p[f'{year} Capacity Factor'] for p in sample)/cap
            benchmarks[location,str(year)] = dict(location=location,period=str(year),plants=len(sample),
                donor_mw=cap,capacity_factor=cf,market_value=value,ba_count=len(used),
                generation_coverage=gen/sum(r['UPV Delivered Generation'] for r in group))
        periods = [('five_year',list(YEARS))] + [(f'without_{omit}',[y for y in YEARS if y != omit]) for omit in YEARS]
        for period,years in periods:
            seq=[benchmarks[location,str(y)] for y in years]
            cf=mean(r['capacity_factor'] for r in seq)
            value=mean(r['capacity_factor']*r['market_value'] for r in seq)/cf
            benchmarks[location,period]=dict(location=location,period=period,plants=len(sample),donor_mw=cap,
                capacity_factor=cf,market_value=value,ba_count='',generation_coverage='')
    projects=[]
    regions={'BPA':REGIONS[0],'PAC':REGIONS[0],'DEF':REGIONS[1],'DEC':REGIONS[1],'PJM':'PJM'}
    states=defaultdict(set)
    for r in rows(raw,'ba_costs_2024_clean_data.xlsx','Project Cost Data'):
        states[r['BA'],identifier(r['Project # in Queued Up'])].add(r['State'])
    for path, pjm in [(pilot/'solar_screen.csv',False),(extension/'pjm_project_screen.csv',True)]:
        for r in read(path):
            if r['grid_cost_scope']!='total' or float(r['delay_years'])!=2 or float(r['residual_carbon_value_usd_t'])!=25:
                continue
            source='PJM' if pjm else r['source']
            loc=regions[source]
            p={k:r[k] if k=='project_id' else float(r[k]) for k in FIELDS}
            projects.append(('regional',source,loc,p))
            if source in ('DEF','DEC'):
                state,=states[source,p['project_id'].split(':',1)[1]]
                local={'FL':'Florida','SC':'South Carolina','NC':'North Carolina'}[state]
                projects.append(('Duke local',source,local,p))
    results=[]
    for design,source,location,p in projects:
        for period in [*map(str,YEARS),'five_year',*[f'without_{y}' for y in YEARS]]:
            b=benchmarks[location,period]
            res=screen(p|dict(capacity_factor=b['capacity_factor'],market_value_usd_mwh=b['market_value']))
            results.append(dict(design=design,source=source,location=location,period=period,project=p['project_id'],
                mw=p['mw_ac'],grid_cost=p['incremental_grid_usd_kw'],budget_before=res['base_grid_budget_usd_kw'],
                budget_after=res['cheap_grid_budget_usd_kw'],base=res['viable_at_base'],
                new=res['newly_viable'],after=res['viable_after_reduction']))
    groups=defaultdict(list)
    for r in results:groups[r['design'],r['source'],r['period']].append(r)
    summary=[]
    for (design,source,period),g in groups.items():
        assert len({r['project'] for r in g})==len(g)
        assert all(r['base']+r['new']==r['after'] and r['after']==(r['budget_after']>=r['grid_cost']) for r in g)
        summary.append(dict(design=design,source=source,period=period,requests=len(g),base=sum(r['base'] for r in g),
                            new=sum(r['new'] for r in g),after=sum(r['after'] for r in g),
                            newly_viable_mw=sum(r['mw'] for r in g if r['new'])))
    for name,data in [('benchmarks',list(benchmarks.values())),('project_results',results),('summary',summary)]:
        write_csv(out,name+'.csv',data)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('raw','pilot','extension','out'):parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.raw,args.pilot,args.extension,args.out)
