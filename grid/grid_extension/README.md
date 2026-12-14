# Operator decomposition, PJM replication and Currituck connection

## Run

Use Python 3.10 or later with openpyxl and matplotlib. From the package root:

```sh
python grid_pilot/run_pilot.py /path/to/uploads grid_pilot
python grid_pilot/portfolio.py grid_pilot/solar_screen.csv grid_pilot/portfolio_summary.csv
python grid_extension/extend_pilot.py /path/to/uploads grid_pilot grid_extension
```

Copy `grid_extension/operator_thresholds.pdf` to the manuscript folder to rebuild the manuscript after regenerating the figure. The package includes the compiled figure and derived data. The input workbooks and ZIPs are the original uploads.

## How to read the results

- `operator_swapped_projects.csv` and `operator_swap_summary.csv` hold each operator's observed study costs, size and delay fixed. They assign the West and Southeast capacity factors and energy-plus-capacity values in all four combinations. The central decomposition uses a two-year delay, $25 per tonne and a 20% real capex reduction. Both grid-cost scopes are shown. `Local` means each project receives its own region’s benchmark. Viability after the reduction includes requests that were already viable before the reduction.
- `operator_thresholds.pdf` plots the share of total requests at or below each required cost reduction. Requests requiring more than 100% remain in the denominator.
- `pjm_benchmark.csv` applies the same operating-plant weighting rules as the non-ISO pilot. `pjm_study_vintage.csv` reports the source study date and records whether an archive study has the same issue month and compatible stage. One workbook request has a study date before its queue entry and is excluded. This is an audit of overlap, with costs taken from the Berkeley Lab workbook. Compatible month and stage do not establish an identical revision.
- `pjm_project_screen.csv` and `pjm_scenario_summary.csv` report full-study and network-only cost scenarios, delays of 0, 1, 2 and 4 years and residual carbon benefits of $0, $25 and $50/t. The PJM workbook uses the latest available study, with the workbook edition ending in 2022. Separate rows cover each stage and the archive-overlap sample. `pjm_benchmark_swap_summary.csv` holds these costs fixed and reapplies each non-ISO calibration to PJM at the central scenario.
- `transmission_crosswalk_audit.csv` records exact ID queries and POI substation overlaps. The companion research archive links AA1-049 and AA1-132 in July 2016 facilities study rows. The RTEP workbook does not carry the three Currituck upgrade numbers. Its rows at the same substation are retained as overlaps only. The official facilities study provides the project dependency and the cost schedule.
- `currituck_portfolio.csv` compares the same 482 divisible PJM alternatives with and without the option to build the documented Currituck package. The 80 MW case block is indivisible. The three network works cost $8,056,773 in the facilities estimate, plus $649,972 in attachments. These are treated as nominal 2016 dollars. Network works are charged once, and attachment costs enter separately. `with_mandatory_upgrade_usd_m` imposes the 80 MW block and its full cost. `with_optional_upgrade_usd_m` optimises over build and no-build. Monetary results are minimised net cost for fixed targets and maximised net surplus for the welfare objective. `currituck_project_hurdles.csv` gives the stand-alone threshold for the block with all four cost items included.

The fixed targets are 25%, 50% and 75% of available background abatement. The welfare cases use residual carbon values of $0, $25, $50 and $75/t. Case and background delays are held equal at one, two or four years. The dollar conversion ratios, study cost estimates and matching policy are reproducible inputs. The scenarios apply recent solar benchmarks to historical engineering estimates and do not establish realised network investment returns.

## Sources

- Berkeley Lab, uploaded non-ISO and PJM interconnection cost workbooks, national queue workbook and Utility-Scale Solar 2025 Data Update, as listed in the original pilot README.
- Johnston, Liu and Yang, uploaded PJM interconnection research and RTEP substation datasets.
- US Bureau of Economic Analysis, annual GDP implicit price deflator, retrieved 8 December 2026. [Series A191RD3A086NBEA](https://fred.stlouisfed.org/series/A191RD3A086NBEA)
- PJM Interconnection, July 2016 facilities study, pp. 2–4. [Queue positions AA1-049 / AA1-132](https://www.pjm.com/pub/planning/project-queues/facilities/aa1049_fac.pdf)
