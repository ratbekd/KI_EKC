"""Compare policy objectives over nested, assumed grid-access sets.

Project capacity is divisible in this exercise. The access rule uses each
project's study estimate per kW as a hurdle, not a transmission flow model.
"""
import argparse
import csv
from pathlib import Path


def solve_fixed(projects, target, cheaper):
    remaining = target
    cost = 0.
    generation = 0.
    cost_key = 'net_cost_cheap' if cheaper else 'net_cost_base'
    # Negative net-cost capacity is valuable even after the minimum target is covered.
    ranked = sorted(projects, key=lambda p: p[cost_key] / p['abatement_mt'])
    for project in ranked:
        abatement = project['abatement_mt']
        fraction = 1. if project[cost_key] < 0 else min(1., max(0., remaining / abatement))
        cost += fraction * project[cost_key]
        remaining -= fraction * abatement
        generation += fraction * project['mw']
    if remaining > 1e-8:
        raise ValueError('Infeasible emissions target')
    return cost, target - remaining, generation


def solve_welfare(projects, carbon_price, cheaper):
    cost_key = 'net_cost_cheap' if cheaper else 'net_cost_base'
    chosen = [p for p in projects if p['abatement_mt'] * carbon_price > p[cost_key]]
    abatement = sum(p['abatement_mt'] for p in chosen)
    value = carbon_price * abatement - sum(p[cost_key] for p in chosen)
    return value, abatement, sum(p['mw'] for p in chosen)



def solve_declining_benefit(projects, initial_price, zero_price_mt, cheaper):
    cost_key = 'net_cost_cheap' if cheaper else 'net_cost_base'
    ranked = sorted(projects, key=lambda p: p[cost_key] / p['abatement_mt'])
    slope = initial_price / zero_price_mt
    abatement = cost = generation = 0.
    for project in ranked:
        potential = project['abatement_mt']
        unit_cost = project[cost_key] / potential
        amount = potential if unit_cost < 0 else min(
            potential, max(0., (initial_price - unit_cost) / slope - abatement)
        )
        abatement += amount
        cost += amount * unit_cost
        generation += project['mw'] * amount / potential
    valued_abatement = min(abatement, zero_price_mt)
    benefit = initial_price * valued_abatement - .5 * slope * valued_abatement ** 2
    return benefit - cost, abatement, generation


def main(source, output):
    with source.open(newline='') as stream:
        data = list(csv.DictReader(stream))
    results = []
    for scope in ('total', 'network_only'):
        for delay in (0, 2, 4):
            sample = [r for r in data if r['grid_cost_scope'] == scope
                      and float(r['delay_years']) == delay
                      and float(r['carbon_benefit_usd_mwh']) == 0]
            assert len(sample) == len({r['project_id'] for r in sample})
            projects = []
            for r in sample:
                mw = float(r['mw_ac'])
                rate = float(r['discount_rate'])
                annuity = sum((1 + rate) ** -t for t in range(1, int(r['life_years']) + 1))
                projects.append(dict(
                    grid_cost=float(r['incremental_grid_usd_kw']),
                    net_cost_base=-float(r['base_npv_usd_kw']) * mw / 1000,
                    net_cost_cheap=-float(r['cheap_npv_usd_kw']) * mw / 1000,
                    abatement_mt=(mw * 8760 * annuity * float(r['capacity_factor'])
                                  * float(r['residual_co2_t_mwh']) * (1 + rate) ** -delay / 1e6),
                    mw=mw,
                ))
            for tight, expanded in ((100, 300), (150, 500)):
                pools = [[p for p in projects if p['grid_cost'] <= ceiling]
                         for ceiling in (tight, expanded)]
                target_base = sum(p['abatement_mt'] for p in pools[0])
                cases = [
                    (f'fixed_{percent}pct', target_base * percent / 100, None, None)
                    for percent in (25, 50, 75)
                ]
                cases.extend(('welfare', None, carbon, None) for carbon in (0, 25, 50))
                cases.extend(('welfare_declining', None, 50, cutoff) for cutoff in (50, 100, 200))
                for objective, target, carbon, cutoff in cases:
                    if target is not None:
                        values = [solve_fixed(pool, target, cheap)
                                  for pool in pools for cheap in (False, True)]
                        gains = values[0][0] - values[1][0], values[2][0] - values[3][0]
                        assert values[2][0] <= values[0][0] + 1e-8
                    else:
                        if cutoff is None:
                            values = [solve_welfare(pool, carbon, cheap)
                                      for pool in pools for cheap in (False, True)]
                        else:
                            values = [solve_declining_benefit(pool, carbon, cutoff, cheap)
                                      for pool in pools for cheap in (False, True)]
                        gains = values[1][0] - values[0][0], values[3][0] - values[2][0]
                        assert values[2][0] + 1e-8 >= values[0][0]
                    result = dict(cost_scope=scope, delay_years=delay,
                                  tight_ceiling_usd_kw=tight, expanded_ceiling_usd_kw=expanded,
                                  tight_candidates=len(pools[0]), expanded_candidates=len(pools[1]),
                                  objective=objective, target_discounted_mt=target,
                                  carbon_value_usd_t=carbon, zero_carbon_value_at_mt=cutoff)
                    for label, (value, abatement, mw) in zip(
                            ('neither', 'technology', 'grid_access', 'joint'), values):
                        result[f'{label}_usd_million'] = value
                        result[f'{label}_abatement_mt'] = abatement
                        result[f'{label}_mw'] = mw
                    result.update(technology_gain_tight_usd_million=gains[0],
                                  technology_gain_expanded_usd_million=gains[1],
                                  interaction_usd_million=gains[1] - gains[0])
                    results.append(result)
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.screen, args.output)
