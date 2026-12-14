"""Reproduce the main-text table and the PJM sensitivity threshold."""
import csv
from pathlib import Path
from statistics import median

folder = Path(__file__).resolve().parent
with (folder / 'summary.csv').open() as f:
    summary = [r for r in csv.DictReader(f) if r['design']=='regional' and r['period']=='five_year']
lines = []
for region, operators in [('West', ('BPA','PAC')), ('Southeast', ('DEC','DEF')), ('PJM', ('PJM',))]:
    rows = [r for r in summary if r['source'] in operators]
    counts = [sum(int(r[k]) for r in rows) for k in ('requests','base','new','after')]
    assert counts[1]+counts[2]==counts[3]
    lines.append(' & '.join([region,*map(str,counts)]) + r'\\')
(folder.parent/'manuscript'/'grid_viability_rows.tex').write_text('\n'.join(lines)+r'\bottomrule'+'\n')
with (folder/'project_results.csv').open() as f:
    projects = [r for r in csv.DictReader(f) if r['source']=='PJM']
def budget(period):
    values = {float(r['budget_after']) for r in projects if r['period']==period}
    value, = values
    return value
cost = median(float(r['grid_cost']) for r in projects if r['period']=='five_year')
low, high = budget('without_2022'), budget('2022')
weight = (cost-low)/(high-low)
assert abs(.2*high+.8*low-budget('five_year'))<1e-8
print(f'Median connection cost {cost:.4f}; budgets {low:.4f} and {high:.4f}; implied weight {100*weight:.4f}%')
