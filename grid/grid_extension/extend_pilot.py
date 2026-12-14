"""Operator benchmark swaps, PJM replication, and a documented shared upgrade."""
import argparse
import csv
import io
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'grid_pilot'))
from portfolio import solve_fixed, solve_welfare
from run_pilot import SOLAR, finite, identifier, rows, write_csv
from screen_projects import FIELDS, screen

# BEA annual GDP implicit price deflator, A191RD3A086NBEA, retrieved 2026-12-08.
GDP_DEFLATOR = {2016: 98.241, 2022: 118.026, 2024: 125.587}
CURRITUCK_QUEUES = {'AA1-049', 'AA1-132'}
UPGRADE_COSTS = {'n4717': 5_559_841, 'n4718': 2_245_530, 'n4719': 251_402}
ATTACHMENT_COST = 649_972
DOLLARS_TO_MILLIONS = 1_000_000
OPERATOR = {'BPA': 'Bonneville', 'PAC': 'PacifiCorp', 'DEC': 'Duke Energy Carolinas',
            'DEF': 'Duke Energy Florida', 'PJM': 'PJM'}


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def adjust_dollars(amount, old_year):
    return amount * GDP_DEFLATOR[2024] / GDP_DEFLATOR[old_year]


def inputs(row):
    return {key: row[key] if key == 'project_id' else float(row[key]) for key in FIELDS}


def output_row(values):
    result = screen(values)
    return values | {key: result[key] for key in (
        'base_npv_usd_kw', 'cheap_npv_usd_kw', 'viable_at_base', 'newly_viable',
        'viable_after_reduction', 'required_capex_reduction_fraction'
    )}


def operator_swap(pilot):
    benchmark_rows = csv_rows(pilot / 'solar_benchmarks.csv')
    benchmarks = {row['region']: row for row in benchmark_rows}
    result = []
    for row in csv_rows(pilot / 'solar_screen.csv'):
        if float(row['delay_years']) != 2 or float(row['carbon_benefit_usd_mwh']) != 10:
            continue
        for cf_region, cf_benchmark in benchmarks.items():
            for value_region, value_benchmark in benchmarks.items():
                p = inputs(row)
                p.update(capacity_factor=float(cf_benchmark['capacity_factor']),
                         market_value_usd_mwh=float(value_benchmark['market_value_usd_mwh']))
                name = cf_region if cf_region == value_region else f'{cf_region} CF, {value_region} value'
                result.append(dict(source=row['source'], local_region=row['region'],
                                   assigned_benchmark=name, grid_cost_scope=row['grid_cost_scope'],
                                   **output_row(p)))
    return result


def pjm_benchmark(folder):
    plants = rows(folder, SOLAR, 'Individual_Project_Data')
    records = []
    for p in plants:
        if (p['Region'] != 'PJM' or p['Solar Tech Main'] != 'PV' or p['Hybrid?']
                or not finite(p['Solar COD Year']) or not 2019 <= p['Solar COD Year'] <= 2023):
            continue
        cf = p['2024 Capacity Factor']
        en, ca = p['2024 Energy Value ($/MWh)'], p['2024 Capacity Value ($/MWh)']
        mw = p['Solar Capacity MW-AC']
        if all(finite(v) for v in (cf, en, ca, mw)) and mw > 0 and 0 < cf <= 1:
            records.append((mw, cf, en + ca))
    capacity = sum(mw for mw, _, _ in records)
    generation = sum(mw * cf for mw, cf, _ in records)
    capex = next(r for r in rows(folder, SOLAR, 'CapEx Trend (PV-only)', 28, max_col=7)
                 if r['Solar COD'] == 2023)
    return dict(region='PJM', benchmark_plants=len(records), benchmark_mw_ac=capacity,
                capacity_factor=generation / capacity,
                market_value_usd_mwh=sum(mw * cf * value for mw, cf, value in records) / generation,
                capex_usd_kw=1000 * capex['All \nCapacity-Weighted Mean'])


def pjm_replicate(folder, pilot, archive, benchmark):
    linked = {r['queue_id']: r for r in csv_rows(pilot / 'study_audit.csv')
              if r['source'] == 'PJM' and r['fuel'] == 'Solar' and r['linkage'] == 'matched'}
    archive_by_id = defaultdict(list)
    for row in archive:
        archive_by_id[identifier(row['queue_number'])].append(row)

    result, audit = [], []
    for row in rows(folder, 'pjm_costs_2022_clean_data.xlsx', 'data'):
        project = identifier(row['Project #'])
        if project not in linked:
            continue
        study_date = row['Study Date']
        q_date = row['Queue Date']
        cost_columns = [row[f'$2022 {part} Cost/kW'] for part in ('POI', 'Network', 'Total')]
        records = archive_by_id[project]
        study_month = study_date.strftime('%Y-%m') if isinstance(study_date, datetime) else ''
        stages = {'System Impact': ('Imp', 'FeaImp', 'ImpFac', 'FeaImpFac'),
                  'Facilities': ('Fac', 'ImpFac', 'FeaImpFac'),
                  'Feasibility': ('Fea', 'FeaImp', 'FeaImpFac')}
        same_month_stage = [r for r in records if r['issue_date'] == study_month
                            and r['study'] in stages.get(row['Study Type'], ())]
        dates = sorted({r['issue_date'] for r in records if r['issue_date']})
        use = (linked[project]['queue_project_type'] == 'Generation'
               and finite(row['Nameplate MW']) and row['Nameplate MW'] > 0
               and isinstance(study_date, datetime) and isinstance(q_date, datetime) and study_date >= q_date
               and all(finite(c) and c >= 0 for c in cost_columns)
               and math.isclose(cost_columns[0] + cost_columns[1], cost_columns[2], abs_tol=.02))
        audit.append(dict(project_id=project, study_date=study_date, study_type=row['Study Type'],
                          queue_status=linked[project]['queue_status'], study_selected=int(use),
                          archive_studies=len(records), earliest_archive_month=dates[0] if dates else '',
                          latest_archive_month=dates[-1] if dates else '',
                          same_month_compatible_archive_stages='|'.join(r['study'] for r in same_month_stage),
                          same_month_compatible_archive_versions='|'.join(r['version'] for r in same_month_stage)))
        if not use:
            continue
        for scope, cost in (('total', cost_columns[2]), ('network_only', cost_columns[1])):
            for delay in (0, 1, 2, 4):
                for carbon in (0, 25, 50):
                    p = base_inputs(f'PJM:{project}', row['Nameplate MW'], benchmark, delay, carbon,
                                    adjust_dollars(cost, 2022))
                    result.append(dict(study_type=row['Study Type'], study_date=study_date,
                                       queue_status=linked[project]['queue_status'], grid_cost_scope=scope,
                                       **output_row(p)))
    assert len(audit) == len(linked) == len({r['project_id'] for r in audit})
    assert len(result) == sum(r['study_selected'] for r in audit) * 24
    return result, audit


def base_inputs(project, mw, benchmark, delay, carbon, grid_cost):
    return dict(project_id=project, mw_ac=mw, capacity_factor=benchmark['capacity_factor'],
                life_years=25, discount_rate=.05, delay_years=delay,
                capex_usd_kw=benchmark['capex_usd_kw'], noncapital_cost_usd_mwh=5,
                market_value_usd_mwh=benchmark['market_value_usd_mwh'], residual_co2_t_mwh=.4,
                residual_carbon_value_usd_t=carbon, incremental_grid_usd_kw=grid_cost,
                real_capex_reduction_fraction=.2)


def quartiles(values):
    return quantiles(values, method='inclusive') if len(values) > 1 else values * 3


def summarize(records, key_columns):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in key_columns)].append(row)
    results = []
    for key, block in sorted(groups.items()):
        grid_q1, _, grid_q3 = quartiles([r['incremental_grid_usd_kw'] for r in block])
        cut_q1, _, cut_q3 = quartiles([r['required_capex_reduction_fraction'] for r in block])
        results.append(dict(zip(key_columns, key)) | dict(
            requests=len(block), requested_mw=sum(r['mw_ac'] for r in block),
            q1_grid_cost_usd_kw=grid_q1, q3_grid_cost_usd_kw=grid_q3,
            q1_required_reduction=cut_q1, q3_required_reduction=cut_q3,
            median_grid_cost_usd_kw=median(r['incremental_grid_usd_kw'] for r in block),
            median_required_reduction=median(r['required_capex_reduction_fraction'] for r in block),
            viable_at_base=sum(r['viable_at_base'] for r in block),
            newly_viable=sum(r['newly_viable'] for r in block),
            newly_viable_mw=sum(r['mw_ac'] for r in block if r['newly_viable']),
            viable_after_reduction=sum(r['viable_after_reduction'] for r in block)))
    return results


def costs_and_abatement(p):
    v = screen(p)
    ann = (1 - (1 + p['discount_rate']) ** -p['life_years']) / p['discount_rate']
    mwh = p['mw_ac'] * 8760 * p['capacity_factor'] * ann / (1 + p['discount_rate']) ** p['delay_years']
    return dict(net_cost_base=-v['base_npv_usd_kw'] * p['mw_ac'] / 1000,
                net_cost_cheap=-v['cheap_npv_usd_kw'] * p['mw_ac'] / 1000,
                abatement_mt=mwh * p['residual_co2_t_mwh'] / DOLLARS_TO_MILLIONS,
                mw=p['mw_ac'])


def check_transmission(folder, archive):
    archive_matches = [r for r in archive if r['queue_number'] in CURRITUCK_QUEUES
                       and r['study'] == 'Fac' and r['issue_date'] == '2016-07']
    assert len(archive_matches) == 2
    assert all(CURRITUCK_QUEUES == set(r['cost_share_group'].split(',')) for r in archive_matches)
    poi_ids = {int(r[f'substation_id{i}']) for r in archive_matches for i in range(1, 5)
               if r[f'substation_id{i}']}
    with ZipFile(folder / 'transmission.zip') as zipped:
        with io.BytesIO(zipped.read('transmission/data_RTEP_substation.xlsx')) as stream:
            workbook = openpyxl.load_workbook(stream, read_only=True, data_only=True)
            try:
                sheet = workbook.active.values
                headers = next(sheet)
                transmission = [dict(zip(headers, r)) for r in sheet]
            finally:
                workbook.close()
    candidate_ids = set(UPGRADE_COSTS) | {'n5933'}
    audit = []
    for target in sorted(candidate_ids):
        hits = [r for r in transmission if str(r['upgradeid']).lower() == target]
        audit.append(dict(audit='exact_upgrade_id', upgrade_id=target, match_rows=len(hits),
                          substation_id='', relationship='exact ID query'))
    for target in sorted(poi_ids):
        for row in transmission:
            if row['substation_id'] == target:
                audit.append(dict(audit='common_POI_substation', upgrade_id=row['upgradeid'],
                                  match_rows=1, substation_id=target, relationship='same substation only'))
    return audit


def currituck_replication(pjm, benchmark):
    """Switch on a single documented 80 MW block and charge its shared works once."""
    assert sum(UPGRADE_COSTS.values()) + ATTACHMENT_COST == 8_706_745
    shared = adjust_dollars(sum(UPGRADE_COSTS.values()), 2016) / DOLLARS_TO_MILLIONS
    attachment = adjust_dollars(ATTACHMENT_COST, 2016) / DOLLARS_TO_MILLIONS
    comparison, hurdle = [], []
    for delay in (1, 2, 4):
        background = [costs_and_abatement(inputs(row)) for row in pjm
                      if row['grid_cost_scope'] == 'total' and row['delay_years'] == delay
                      and row['residual_carbon_value_usd_t'] == 0
                      and row['project_id'].split(':')[1] not in CURRITUCK_QUEUES]
        p = base_inputs('Currituck:AA1-049+AA1-132', 80, benchmark, delay, 0, attachment * 1000 / 80)
        block = costs_and_abatement(p)
        total = sum(r['abatement_mt'] for r in background)
        for objective, policy in [('fixed', s) for s in (.25, .50, .75)] + [
                ('welfare', c) for c in (0, 25, 50, 75)]:
            for cheaper in (False, True):
                key = 'net_cost_cheap' if cheaper else 'net_cost_base'
                if objective == 'fixed':
                    target = total * policy
                    without = solve_fixed(background, target, cheaper)
                    rest = solve_fixed(background, max(0, target - block['abatement_mt']), cheaper)
                    mandatory_value = rest[0] + block[key] + shared
                    willingness = without[0] - rest[0] - block[key]
                    build = mandatory_value < without[0]
                else:
                    without = solve_welfare(background, policy, cheaper)
                    rest = without
                    willingness = policy * block['abatement_mt'] - block[key]
                    mandatory_value = rest[0] + willingness - shared
                    build = mandatory_value > without[0]
                comparison.append(dict(objective=objective, policy=policy, cheaper=cheaper,
                                       case_delay=delay,
                                       background_requests=len(background),
                                       target_mt=target if objective == 'fixed' else '',
                                       shared_grid_cost_2024_usd_m=shared,
                                       attachment_cost_2024_usd_m=attachment,
                                       max_shared_cost_2024_usd_m=willingness,
                                       without_upgrade_usd_m=without[0],
                                       with_mandatory_upgrade_usd_m=mandatory_value,
                                       with_optional_upgrade_usd_m=mandatory_value if build else without[0],
                                       build_upgrade=int(build),
                                       without_upgrade_abatement_mt=without[1],
                                       with_optional_upgrade_abatement_mt=(rest[1] + block['abatement_mt']
                                                                          if build else without[1])))
        for carbon in (0, 25, 50, 75):
            result = screen(p | dict(residual_carbon_value_usd_t=carbon,
                                     incremental_grid_usd_kw=(shared + attachment) * 1000 / 80))
            hurdle.append(dict(case_delay=delay, carbon_usd_t=carbon, **result))
    return comparison, hurdle


def threshold_plot(swap, pjm, path):
    chosen = [r for r in swap if r['assigned_benchmark'] == r['local_region']
              and r['grid_cost_scope'] == 'total']
    chosen += [r | {'source': 'PJM'} for r in pjm if r['grid_cost_scope'] == 'total'
               and r['delay_years'] == 2 and r['residual_carbon_value_usd_t'] == 25]
    fig, ax = plt.subplots(figsize=(7.1, 3.55), layout='constrained')
    colours = ['#366d9c', '#695787', '#008170', '#d27d28', '#414752']
    for (key, name), colour in zip(OPERATOR.items(), colours):
        points = sorted(r['required_capex_reduction_fraction'] * 100 for r in chosen if r['source'] == key)
        shown = [x for x in points if x <= 100]
        ax.step([0, *shown, 100], [0, *[100 * i / len(points) for i in range(1, len(shown) + 1)],
                                  100 * len(shown) / len(points)],
                where='post', lw=1.75, color=colour, linestyle='--' if key == 'PJM' else '-',
                label=f'{name} ({len(points)})')
    ax.axvline(20, color='#646a72', lw=1, linestyle=':')
    ax.set(xlim=(0, 100), ylim=(0, 103), xlabel='Required reduction in generation capital cost (%)',
           ylabel='Share of requests at or below threshold (%)')
    ax.grid(axis='y', color='#d5d9dd', lw=.7)
    ax.spines[['right', 'top']].set_visible(False)
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#e1e3e6', fontsize=8)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main(folder, pilot, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(folder / 'pjm-data-and-code-for-posting.zip') as zipped:
        archive = list(csv.DictReader(io.TextIOWrapper(
            zipped.open('pjm_main_data_for_public_with_additional_vars.csv'), encoding='utf-8-sig')))
    swapped = operator_swap(pilot)
    central = [r for r in swapped if r['assigned_benchmark'] == r['local_region']]
    assert sum(r['newly_viable'] for r in central if r['grid_cost_scope'] == 'total') == 62
    with_groups = swapped + [r | {'source': 'non-ISO excluding Florida'}
                             for r in swapped if r['source'] != 'DEF']
    with_groups += [
        r | {'source': label, 'assigned_benchmark': 'Local'}
        for label in ('all non-ISO', 'non-ISO excluding Florida')
        for r in central if label == 'all non-ISO' or r['source'] != 'DEF'
    ]
    benchmark = pjm_benchmark(folder)
    pjm, audit = pjm_replicate(folder, pilot, archive, benchmark)
    pjm_groups = pjm + [r | {'study_type': 'All stages'} for r in pjm]
    same_stage = {r['project_id'] for r in audit if r['same_month_compatible_archive_stages']}
    pjm_groups += [r | {'study_type': 'Research archive month/stage overlap'}
                   for r in pjm if r['project_id'].split(':')[1] in same_stage]
    pjm_swap = []
    for r in pjm:
        if r['delay_years'] != 2 or r['residual_carbon_value_usd_t'] != 25:
            continue
        for b in [benchmark, *csv_rows(pilot / 'solar_benchmarks.csv')]:
            p = inputs(r)
            p.update(capacity_factor=float(b['capacity_factor']),
                     market_value_usd_mwh=float(b['market_value_usd_mwh']))
            pjm_swap.append(dict(assigned_benchmark=b['region'], grid_cost_scope=r['grid_cost_scope'],
                                 **output_row(p)))
    transmission = check_transmission(folder, archive)
    upgrade, hurdle = currituck_replication(pjm, benchmark)
    for filename, result in (
        ('operator_swapped_projects.csv', swapped),
        ('operator_swap_summary.csv', summarize(with_groups, ('source', 'assigned_benchmark', 'grid_cost_scope'))),
        ('pjm_benchmark.csv', [benchmark]), ('pjm_study_vintage.csv', audit),
        ('pjm_project_screen.csv', pjm),
        ('pjm_scenario_summary.csv', summarize(pjm_groups, ('study_type', 'grid_cost_scope', 'delay_years',
                                                           'residual_carbon_value_usd_t'))),
        ('pjm_benchmark_swap_summary.csv', summarize(pjm_swap, ('assigned_benchmark', 'grid_cost_scope'))),
        ('transmission_crosswalk_audit.csv', transmission),
        ('currituck_portfolio.csv', upgrade), ('currituck_project_hurdles.csv', hurdle),
    ):
        write_csv(output, filename, result)
    threshold_plot(swapped, pjm, output / 'operator_thresholds.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.inputs, args.pilot, args.output)
