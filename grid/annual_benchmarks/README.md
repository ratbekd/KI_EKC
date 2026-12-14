# Multi-year solar benchmark check

From the package root run:

```sh
python annual_benchmarks/annual_check.py /path/to/uploads grid_pilot grid_extension annual_benchmarks
```

The script reads the original solar and non-ISO cost workbooks plus the included current project-level screens. Dependencies are Python 3.10+ and openpyxl. All queue IDs, full connection costs and nameplate capacities are fixed across periods. There are 356 non-ISO and 482 PJM requests. The separate Duke local design reuses the 123 Duke requests. Do not add those rows to the regional sample.

The five calendar years 2020–2024 are the most recent five in the supplied solar workbook. We use a balanced cohort of non-hybrid PV plants commissioned in 2015–2019, requiring positive reported MW AC and a capacity factor above zero and at most one in all five years. Annual capacity factors are nameplate-weighted. Regional solar energy-plus-capacity values use the workbook’s BA-level series, weighted by contemporaneous delivered utility-scale PV generation among BAs with both data fields. These market-value weights can change over time. Generation coverage in benchmarks.csv is measured relative to BAs with positive reported delivered generation in that region and year. In the Duke local design we assign FPC or DUK prices and match the state's non-ISO capacity factor using study geography. DUK serves both Carolina states.

Each single-year scenario extends that year's net value of generation over the 25-year project life. Pooled scenarios first average the annual capacity factors. Their price is weighted by those annual factors, so expected net electricity value per kW equals the mean annual net value per kW. Each available year receives equal weight in this latter mean. The common assumptions include a 5% discount rate, a two-year delay, $1,590/kW generation capex, $5/MWh noncapital costs and a $10/MWh residual emissions benefit. All monetary values are real 2024 dollars. The pooled scenario screens each project once. Its crossing count generally differs from the mean of five separately screened counts.

The output files report benchmark inputs, individual request outcomes, and counts by operator and period. The base, new and after columns distinguish previously viable requests, requests activated by cheaper capital, and the final viable total. The periods named without_YEAR leave one year out of the five-year mean. Comparisons with the original v47 results also reflect the change in donor cohort and the source of electricity values. The 2024 rows in this extension are the like-for-like single-year baseline.
