"""Link the uploaded Berkeley Lab files and run the 2024-dollar non-ISO screen."""
import argparse
import csv
import io
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import openpyxl

from screen_projects import screen


BA_KEYS = {
    'BPA': ('BPA', None),
    'PAC': ('PacifiCorp', None),
    'DEC': ('Duke', 'Duke Energy Carolinas'),
    'DEF': ('Duke', 'Duke Energy Florida'),
    'DEP': ('Duke', 'Duke Energy Progress'),
}
SOLAR = '2025_utility-scale_solar_data_update.xlsx'
CUTOFF = datetime(2025, 12, 31)


def rows(folder, filename, sheet, header=1, max_col=None):
    workbook = openpyxl.load_workbook(folder / filename, read_only=True, data_only=True)
    try:
        selected = workbook[sheet]
        records = selected.iter_rows(min_row=header, max_col=max_col, values_only=True)
        fields = next(records)
        return [dict(zip(fields, row)) for row in records if row[0] is not None]
    finally:
        workbook.close()


def identifier(value):
    if value is None:
        return ''
    value = str(value).strip().upper()
    if value.isascii() and value.isdecimal():
        return str(int(value))
    return value


def single_id(value):
    return bool(value) and ',' not in value and value not in {
        'NOT ASSIGNED', 'UNKNOWN', 'N/A', 'NA', '-'
    }


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def write_csv(folder, name, records):
    with (folder / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def calibrate(folder):
    plants = rows(folder, SOLAR, 'Individual_Project_Data')
    capex = rows(folder, SOLAR, 'CapEx Trend (PV-only)', header=28, max_col=7)
    national = next(row for row in capex if row['Solar COD'] == 2023)
    records = []
    for region in ('West', 'Southeast'):
        sample = [
            p for p in plants
            if p['Region'] == f'{region} (non-ISO)' and p['Solar Tech Main'] == 'PV'
            and not p['Hybrid?'] and finite(p['Solar COD Year'])
            and 2019 <= p['Solar COD Year'] <= 2023
            and finite(p['Solar Capacity MW-AC']) and p['Solar Capacity MW-AC'] > 0
        ]
        cf = '2024 Capacity Factor'
        en, ca = '2024 Energy Value ($/MWh)', '2024 Capacity Value ($/MWh)'
        sample = [p for p in sample if finite(p[cf]) and 0 < p[cf] <= 1
                  and finite(p[en]) and finite(p[ca])]
        mw = sum(p['Solar Capacity MW-AC'] for p in sample)
        generation = sum(p['Solar Capacity MW-AC'] * p[cf] for p in sample)
        records.append(dict(
            region=region, benchmark_plants=len(sample), benchmark_mw_ac=mw,
            capacity_factor=generation / mw,
            market_value_usd_mwh=sum(
                p['Solar Capacity MW-AC'] * p[cf] * (p[en] + p[ca]) for p in sample
            ) / generation, capex_usd_kw=1000 * national['All \nCapacity-Weighted Mean'],
        ))
    return records


def match(row, is_pjm, queue_index):
    ba = 'PJM' if is_pjm else row['BA']
    source_id = identifier(row['Project #'])
    queue_id = source_id if is_pjm else identifier(row['Project # in Queued Up'])
    entity, utility = ('PJM', None) if is_pjm else BA_KEYS[ba]
    result = dict(source=ba, source_id=source_id, queue_id=queue_id, fuel=row['Fuel'],
                  cost_request_status=row['Request Status'], study_date=row['Study Date'],
                  study_type=row['Study Type'], queue_status='', queue_date='', event_date='',
                  timing_status='', queue_mw='', region='')
    if not single_id(source_id) or not single_id(queue_id):
        return result | {'linkage': 'missing_or_grouped_id'}
    candidates = queue_index.get((entity, queue_id), [])
    if utility is not None:
        candidates = [item for item in candidates if item['utility'] == utility]
    if not candidates:
        return result | {'linkage': 'ID_not_found'}
    if len(candidates) != 1:
        return result | {'linkage': 'ambiguous_ID'}
    item = candidates[0]
    size = row['Nameplate MW']
    queue_size = sum(item[k] for k in ('mw_1', 'mw_2', 'mw_3') if finite(item[k]))
    conflicts = []
    if item['state'] and row['State'] and item['state'] != row['State']:
        conflicts.append('state')
    if item['q_date'] and row['Queue Date'] and item['q_date'] != row['Queue Date']:
        conflicts.append('queue_date')
    if row['Fuel'] == 'Solar' and item['type_clean'] != 'Solar':
        conflicts.append('solar_type')
    if row['Fuel'] == 'Solar' and (not finite(size) or abs(size - queue_size) > max(1, 0.01 * size)):
        conflicts.append('solar_MW')
    if conflicts:
        return result | {'linkage': 'conflicting_fields', 'conflicts': ','.join(conflicts)}
    status = item['q_status']
    event = {'operational': item['on_date'], 'withdrawn': item['wd_date'],
             'active': CUTOFF, 'suspended': CUTOFF}.get(status)
    study = row['Study Date']
    if not isinstance(event, datetime) or not isinstance(study, datetime):
        timing = 'missing_event_or_study_date'
    elif not isinstance(item['q_date'], datetime) or study < item['q_date'] or event < study or event > CUTOFF:
        timing = 'inconsistent_dates'
    else:
        timing = 'dated_event_or_censoring'
    return result | dict(linkage='matched', queue_status=status, queue_date=item['q_date'],
                         event_date=event, queue_mw=queue_size, region=item['region'],
                         timing_status=timing, queue_project_type=item['project_type'])


def main(folder, output):
    queue = rows(folder, 'lbnl_ix_queue_data_file_thru2025.xlsx', '03. Complete Queue Data', 2)
    queue_index = defaultdict(list)
    for item in queue:
        queue_index[item['entity'], identifier(item['q_id'])].append(item)
    pjm = rows(folder, 'pjm_costs_2022_clean_data.xlsx', 'data')
    ba = rows(folder, 'ba_costs_2024_clean_data.xlsx', 'Project Cost Data')
    audit = []
    eligible = defaultdict(list)
    for data, is_pjm in ((pjm, True), (ba, False)):
        for row in data:
            link = match(row, is_pjm, queue_index)
            audit.append(link)
            reason = eligibility(row, link, is_pjm)
            link['screen_status'] = reason
            if reason == 'eligible_study':
                eligible[link['source'], link['queue_id']].append((row, link))

    selected = []
    for studies in eligible.values():
        earliest = min(row['Study Date'] for row, _ in studies)
        first = [(row, link) for row, link in studies if row['Study Date'] == earliest]
        if len({(row['Nameplate MW'], row['$2024 Network Cost/kW'], row['$2024 Total Cost/kW'])
                for row, _ in first}) > 1:
            for _, link in studies:
                link['screen_status'] = 'conflicting_first_studies'
            continue
        for _, link in studies:
            link['screen_status'] = 'other_study'
        first[0][1]['screen_status'] = 'selected_study'
        selected.append(first[0])

    benchmarks = calibrate(folder)
    regional = {entry['region']: entry for entry in benchmarks}
    detail = []
    for row, link in selected:
        benchmark = regional[link['region']]
        for scope, cost in [('total', row['$2024 Total Cost/kW']),
                            ('network_only', row['$2024 Network Cost/kW'])]:
            for delay in (0, 2, 4):
                for net_carbon in (0, 10, 20):
                    inputs = dict(project_id=f"{link['source']}:{link['queue_id']}",
                                  mw_ac=row['Nameplate MW'], life_years=25,
                                  discount_rate=.05, delay_years=delay,
                                  capacity_factor=benchmark['capacity_factor'],
                                  capex_usd_kw=benchmark['capex_usd_kw'], noncapital_cost_usd_mwh=5,
                                  market_value_usd_mwh=benchmark['market_value_usd_mwh'],
                                  residual_co2_t_mwh=.4,
                                  residual_carbon_value_usd_t=net_carbon / .4,
                                  incremental_grid_usd_kw=cost, real_capex_reduction_fraction=.20)
                    result = screen(inputs)
                    detail.append(dict(inputs, source=link['source'], region=link['region'],
                                       status=link['queue_status'], grid_cost_scope=scope,
                                       carbon_benefit_usd_mwh=net_carbon,
                                       base_npv_usd_kw=result['base_npv_usd_kw'],
                                       cheap_npv_usd_kw=result['cheap_npv_usd_kw'],
                                       required_reduction=result['required_capex_reduction_fraction'],
                                       viable_at_base=result['viable_at_base'],
                                       newly_viable=result['newly_viable'],
                                       viable_after_reduction=result['viable_after_reduction']))
    assert detail and len({r['project_id'] for r in detail}) == len(selected)
    assert len(detail) == len(selected) * 18
    assert all(r['viable_after_reduction'] == r['viable_at_base'] + r['newly_viable'] for r in detail)
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in audit for key in row))
    write_csv(output, 'study_audit.csv', [{key: row.get(key, '') for key in fields} for row in audit])
    write_csv(output, 'solar_benchmarks.csv', benchmarks)
    write_csv(output, 'solar_screen.csv', detail)
    write_csv(output, 'scenario_summary.csv', summarize(detail))
    write_csv(output, 'linkage_summary.csv', [
        dict(source=k[0], technology=k[1], source_status=k[2], linkage=k[3], queue_status=k[4],
             study_rows=count)
        for k, count in Counter((r['source'], r['fuel'], r['cost_request_status'],
                                 r['linkage'], r['queue_status']) for r in audit).most_common()
    ])
    with ZipFile(folder / 'pjm-data-and-code-for-posting.zip') as archive:
        with archive.open('pjm_main_data_for_public.csv') as stream:
            research = list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))
    pjm_ids = {identifier(row['Project #']) for row in pjm}
    research_ids = {identifier(row['queue_number']) for row in research}
    print('Raw queue rows, PJM cost rows, non-ISO study rows:', len(queue), len(pjm), len(ba))
    print('PJM research archive study rows, unique project IDs, overlap with PJM cost workbook:',
          len(research), len(research_ids), len(pjm_ids & research_ids))
    for source in ('PJM', *BA_KEYS):
        print(source, Counter(x['linkage'] for x in audit if x['source'] == source),
              Counter(x['screen_status'] for x in audit if x['source'] == source and x['fuel'] == 'Solar'))
    print('Selected status:', Counter(x['queue_status'] for _, x in selected))
    print('Selected timing:', Counter(x['timing_status'] for _, x in selected))
    print(benchmarks)


def eligibility(row, link, is_pjm):
    if is_pjm:
        return 'PJM_linkage_only'
    if row['Fuel'] != 'Solar':
        return 'non_standalone_solar'
    if link['linkage'] != 'matched':
        return 'linkage_excluded'
    if (link['queue_project_type'] != 'Generation' or row['Upgrade of Existing Generator'] != 'N'
            or link['region'] not in ('West', 'Southeast')):
        return 'generation_or_region_excluded'
    study, queue = row['Study Date'], link['queue_date']
    terminal_event = link['event_date'] if link['queue_status'] in ('withdrawn', 'operational') else None
    if (not isinstance(study, datetime) or not isinstance(queue, datetime)
            or not queue <= study <= CUTOFF or isinstance(terminal_event, datetime) and study > terminal_event
            or row['Restudy'] != 'N' or row['Revision of Study'] != 'N'):
        return 'study_date_or_revision_excluded'
    costs = [row[f'$2024 {part} Cost/kW'] for part in ('POI', 'Network', 'Total')]
    if (not all(finite(cost) and cost >= 0 for cost in costs)
            or not math.isclose(costs[0] + costs[1], costs[2], abs_tol=.02)
            or not finite(row['Nameplate MW']) or row['Nameplate MW'] <= 0):
        return 'cost_or_capacity_excluded'
    return 'eligible_study'


def summarize(detail):
    groups = defaultdict(list)
    for item in detail:
        for region in (item['region'], 'pooled'):
            key = region, item['grid_cost_scope'], item['delay_years'], item['carbon_benefit_usd_mwh']
            groups[key].append(item)
    records = []
    for (region, scope, delay, carbon), items in sorted(groups.items()):
        ordered = sorted(row['required_reduction'] for row in items)
        n = len(items)
        base_count = sum(row['viable_at_base'] for row in items)
        new_count = sum(row['newly_viable'] for row in items)
        records.append(dict(region=region, grid_cost_scope=scope, delay_years=delay,
                            carbon_benefit_usd_mwh=carbon, projects=n,
                            mw=sum(row['mw_ac'] for row in items), viable_at_base=base_count,
                            newly_viable=new_count, viable_after_reduction=base_count + new_count,
                            newly_viable_mw=sum(row['mw_ac'] for row in items if row['newly_viable']),
                            median_required_reduction=(ordered[(n-1)//2] + ordered[n//2]) / 2,
                            required_reduction_above_100pct=sum(value > 1 for value in ordered)))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.input, args.output)
