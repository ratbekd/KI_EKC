# EKC grid-project pilot

The pilot uses observed interconnection study estimates and queue records to calibrate a project screen. Operating-plant benchmarks and explicit scenario assumptions supply electricity value, operating costs, output, carbon value and delays. The sample describes standalone solar requests in four non-ISO operators with eligible linked studies.

## Reproduce

Use Python 3.10 or later with openpyxl. The input folder must contain the original named workbooks and PJM research ZIP supplied with the analysis. The code reads them in place.

```sh
python run_pilot.py /path/to/uploads ./results
python portfolio.py ./results/solar_screen.csv ./results/portfolio_summary.csv
```

- `study_audit.csv` records match outcomes and reasons for excluding individual study rows.
- `linkage_summary.csv` counts study rows by source, technology, source status, match result and updated queue status.
- `solar_benchmarks.csv` records the operating-plant sample and reported benchmarks.
- `solar_screen.csv` contains project-level thresholds and NPV per kW for all scenarios.
- `scenario_summary.csv` tabulates project and capacity outcomes for each scenario and region.
- `portfolio_summary.csv` reports policy levels, technology gains and their interaction under both objectives. The four value columns report minimised net cost with a fixed target and maximised surplus with a welfare-maximising target. Portfolio differences are in millions of real 2024 US dollars.
- `run_log.txt` reports sample counts. The original workbooks and ZIPs are separate inputs.

## Data and linkage

The national queue workbook contains 38,201 records through 2025. The non-ISO cost file supplies 2,104 study rows. Of these, 1,196 clear the identifier and corroboration checks across technologies. Among 1,261 standalone-solar-labelled rows, 511 link and 356 distinct requests qualify for screening. The 356 comprise 207 PacifiCorp, 99 Duke Energy Florida, 26 Bonneville and 24 Duke Energy Carolinas requests. Duke Energy Progress contributes no project under the strict solar linkage rules. Its unmatched solar rows include 126 conflicts in recorded capacity.

We use the non-ISO Queued Up cross-reference and distinguish Duke utilities within the common entity. The PJM workbook joins by PJM queue ID. We standardise case and spaces at the ends of identifiers and compare digit-only identifiers as integers. Matching requires an unambiguous key. Conflicting recorded state or queue date excludes a match. Solar additionally requires matching standalone technology and a capacity difference no greater than the larger of 1 MW and 1% of the study size. Where both source dates or states are available, they must agree.

The screen requires a new generator, positive study capacity, a dated study within the observed request period, explicit flags indicating that it is neither a restudy nor revision, and internally consistent nonnegative grid costs. It uses the earliest available eligible estimate and excludes projects with inconsistent cost estimates or sizes on that date. The earliest available study can follow earlier unobserved studies. The updated queue identifies 246 requests as withdrawn, 72 as operational, 32 as active and six as suspended. Only seven withdrawn requests and 12 operational requests have usable terminal dates. Those dates are insufficient for a completion or withdrawal analysis in this screened sample. We use scenario delays of zero, two and four years.

The PJM cost workbook contributes 1,127 rows and 921 accepted links, including 483 solar cost rows. Its source codebook defines the study date as the most recent available and prices costs in real 2022 dollars. We keep it in the linkage audit. The PJM research archive contains 7,492 study rows for 4,174 distinct IDs, of which 1,025 appear in the PJM cost workbook by normalised ID. This overlap is an audit count. It does not establish identical vintages or cost definitions. The transmission ZIP describes RTEP projects at substations. Turning those records into a decision about which additional proposals a specific investment can support requires a project-to-upgrade crosswalk and engineering assumptions. The supplied national OWID emissions series and codebook do not measure displaced generation at a candidate plant.

## Calibration

All monetary inputs in the screen use 2024 US dollars. The solar workbook's national 2023 capacity-weighted mean capex is $1,590 per AC kW. Regional values use operating, non-hybrid PV plants commissioned during 2019–2023 with valid 2024 capacity factor and both realised energy and capacity value. Capacity factor is capacity-weighted and value is generation-weighted. West uses 70 operating plants, 28.1% capacity factor and $31.52/MWh. Southeast uses 163 plants, 22.3% and $48.89/MWh. Study nameplate MW serves as the AC capacity proxy for standalone PV.

The calculation assumes 25 years, 5% discounting, $5/MWh noncapital operating costs, displacement of 0.4 tonnes/MWh and a 20% real reduction in generation capex. Residual carbon benefits of $0, $10 and $20/MWh correspond to $0, $25 and $50/t under that displacement assumption. The grid estimate is paid at the study decision date and generation capex at commissioning. Study charges proxy incremental resource costs. The full-cost and network-only cases illustrate sensitivity to cost allocation and potential overlap with the installed-capex benchmark. The exercise does not establish either case as a bound on actual system costs.

## Policy comparison

For each cost and delay assumption, we compare eligibility ceilings of $100 versus $300/kW and $150 versus $500/kW. Raising the ceiling admits projects with larger studied costs and keeps those costs payable. It serves as a scenario for expanded access. Transmission investment costs to change the admissible set, overlap in benefits, project indivisibilities, shared upgrades, congestion and dispatch are excluded.

For fixed targets, the planner picks the least-cost capacity after crediting market electricity value, with a minimum discounted-CO₂ target equal to 25%, 50% or 75% of the tighter set's total available abatement. With divisible projects, ordering projects by net cost per discounted tonne solves the problem; all negative-net-cost projects are used. In the welfare-maximising case, the planner includes all positive-surplus projects after adding the residual carbon benefit. The interaction is the gain from cheaper generation with expanded access less the gain from cheaper generation with restricted access. For constant marginal carbon values it is weakly positive by construction. Expanded access adds independent investment options and every project's surplus is weakly increasing in the cost reduction. A sensitivity exercise uses a linearly declining marginal carbon benefit that starts at $50/t and reaches zero at 50, 100 or 200 million discounted tonnes, then stays at zero. The optimiser ranks project segments by net cost per tonne and equates the marginal cost to the declining benefit when the solution lies within a segment. With the benefit reaching zero at 100 million tonnes, the gross technology gain rises by $70.3 million under expanded access in the central cost and delay case.

With total study costs, a two-year delay and the $100/$300 ceilings, 93 versus 181 requests are eligible. The 50% fixed target is 57.16 million discounted tonnes and the technology gain is $1,471.8 million with restricted access versus $1,532.9 million with expanded access. At $25/t with the planner choosing abatement, the gains are $375.2 million versus $435.4 million. The gains are gross conditional comparisons. Their positive interactions illustrate the role of a change in the selected portfolio when only generation capex falls. Their levels depend on independent-project accounting and should not be extrapolated to investment or programme returns.

## Source files

The core sources are the uploaded editions of Berkeley Lab's `lbnl_ix_queue_data_file_thru2025.xlsx`, `ba_costs_2024_clean_data.xlsx`, `pjm_costs_2022_clean_data.xlsx` and `2025_utility-scale_solar_data_update.xlsx`, plus the Johnston–Liu–Yang `pjm-data-and-code-for-posting.zip` for the PJM overlap count.
