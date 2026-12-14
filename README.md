# Replication package

**When Do Falling Abatement Costs Cut Carbon Emissions? Evidence Across Countries and Over Time**

Ratbek Dzhumashev

This package reproduces every table, figure and reported number in the paper and its Online Appendix. It holds the code, the input data (or extracts of them) and the outputs of a full run.

## Quick start

```
bash code/run_all.sh             # all results in the paper, about 40 minutes (30 of them for the held-out prediction bootstrap)
bash code/run_all.sh --explore   # also instrument explorations not reported in the paper, about 8 more minutes
bash code/run_all.sh --legacy    # also the theory and simulation scripts in code/legacy_v13/
```

`run_all.sh` prints the SHA-256 hashes of the inputs, runs every script and writes the results to `output/`. `run_log.txt` holds the log of a full test run.

## Requirements

Python 3.11 or later, with numpy, pandas, scipy, statsmodels, openpyxl, pycountry and pycountry-convert. matplotlib is needed for the scripts in `code/from_v14_32/` and for `--legacy`; pyreadr only to rebuild the V-Dem extract. The test run used Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, openpyxl 3.1.5, pycountry 26.2.16 and pycountry-convert 0.7.2.

```
pip install numpy pandas scipy statsmodels openpyxl pycountry pycountry-convert matplotlib
```

## Contents

| Folder | What it holds |
| --- | --- |
| `code/` | All scripts and `run_all.sh`. Shared modules: `ekc_data.py` (panel of 164 countries, 1965–2022), `ekc_nls.py` (NLS with absorbed fixed effects, CCE, clustered errors), `ekc_models.py` (dispersed-activation equations), `ekc_ivtools.py` (2SLS, shift-share and trade weights), `ekc_v1461_common.py` |
| `data/` | All inputs (about 100 MB); hashes in `SHA256SUMS_data.txt` |
| `output/` | Results of the test run; outputs of the scripts in `code/from_v14_32/` are in `output/v1432/` |
| `grid/` | A grid-interconnection analysis that the paper does not use; see `grid/README_grid.md` |

## Which script produces which result

All scripts are in `code/` and all outputs in `output/`.

### Main paper

| Result | Script | Output |
| --- | --- | --- |
| Figure 1, When a growing country starts to cut emissions per person | `ekc_v1461_mechanism_figure.py` | `v1461_mechanism_figure.tex`, `.json` |
| Table 1, Conditions for falling emissions in three models | none (theory comparison) | — |
| Table 2, The chain of evidence | none (summary of the other tables) | — |
| Table 3, Emission intensity: estimates of the model | `ekc_revision_estimates.py` and `ekc_estimation.py` (levels columns); `ekc_unitroot.py` (long-difference columns); `ekc_v1461_referee2.py` (Driscoll–Kraay row, 90% intervals); `ekc_v1461_referee2b.py` (long-difference intervals); `ekc_v1460_benchmarks.py` (long-difference threshold rows) | `revision_estimates.json`, `ekc_estimation_results/`; `unitroot_estimates.json`; `v1461_referee2.json`; `v1461_referee2b.json`; `v1460_benchmarks.json` |
| Table 4, The current margin in 2022 | `ekc_v1461_margin_sensitivity.py`; Panel A also `ekc_v1460_fixes.py`; Kaya-split and own-growth rows `ekc_v1461_referee2.py`; cost-index row `ekc_v1461_referee2b.py` | `v1461_margin_sensitivity.json`; `v1460_fixes.json`; `v1461_referee2.json`; `v1461_referee2b.json` |
| Table 5, Years until a country with income of $5,000 starts to cut emissions per person (uses the same 1,000 parameter draws as Table 4) | `ekc_v1461_margin_sensitivity.py` | `v1461_margin_sensitivity.json` |
| Table 6, Income gradient and convergence | `ekc_v1416.py` | `v1416_estimates.json` (`panel`, `longdiff`) |
| Table 7, First adoption of wind and solar power | `ekc_v1445_adoption.py` (columns 1–2); `ekc_v1460_cost_policy.py` (columns 3–5); `ekc_v1461_adoption_inference.py` (Panel B, inference allowing for shared shocks) | `v1445_adoption.json`; `v1460_cost_policy.json`; `v1461_adoption_inference.json` |
| Table 8, Which countries cut emissions? Frozen out-of-sample comparison | `ekc_v1461_prediction.py` | `v1461_prediction.json`, `v1461_prediction_countries.csv` |
| Table 9, Learning by doing and the spread of lower costs | `ekc_v1460_learning.py` (Panels A, C, D); `ekc_v1460_learning_panel.py` (Panels B, E); `ekc_v1460_learning_table.py` (rows) | `v1460_learning.json`; `v1460_learning_panel.json`; `v1460_learning_table.tex` |
| Section 6, numbers in the text: Kaya split; population and world-emissions shares; out-of-sample margin by income; growth, shape, fiscal capacity and kink | `ekc_v1442_logistic_margin.py` (imports `sysdisp.py`); `ekc_v1461_margin_sensitivity.py`; `ekc_v1460_margin_oos.py`, `ekc_v1460_fixes.py`, `ekc_v1460_margin_table.py`; `ekc_v1442_jeem.py`, `ekc_v1447_capacity.py`, `ekc_v1459_horserace.py` | `v1442_logistic_margin.txt`; `v1461_margin_sensitivity.json`; `v1460_margin_oos.json`, `v1460_fixes.json`, `v1460_margin_table.tex`; `v1442_jeem.json`, `v1447_capacity.json`, `v1459_horserace.json` |

### Online Appendix

| Result | Script | Output |
| --- | --- | --- |
| Table S1, Trends in emissions per person, 2010–2022, by income | `ekc_estimation.py` | `ekc_estimation_results/table8_trends.csv` |
| Table S2, The rate γ at which thresholds fall | `ekc_v1461_referee2.py` | `v1461_referee2.json`, `.log` |
| Table S3, The current margin in 2022: further estimators | `ekc_v1461_referee2.py`, `ekc_v1461_referee2b.py`, `ekc_v1461_margin_sensitivity.py` | `v1461_referee2.json`, `v1461_referee2b.json`, `v1461_margin_sensitivity.json` |
| Table S4, Falling thresholds versus a uniform trend | `ekc_v1411.py` | `v1411_estimates.json` |
| Table S5, Fixed effects and common correlated effects | `ekc_robustness.py` | `ekc_robustness_results/robustness_summary.csv` |
| Table S6, World wind and solar deployment | `ekc_revision_estimates.py` | `revision_estimates.json` (`measured_all`, `measured_hi`) |
| Table S7, Direct cost data | `ekc_costs.py`; Panel B `ekc_v1460_fixes.py` | `cost_estimates.json`; `v1460_fixes.json`, `v1460_cost_panel.tex` |
| Table S8, National energy and climate policies | `ekc_policy.py`; Panel C `ekc_v1460_cost_policy.py` | `policy_estimates.json`; `v1460_cost_policy.json` |
| Table S9, Shape of the decline gradient and fiscal capacity | `ekc_v1442_jeem.py`; `ekc_v1416.py` (1990 capacity rows) | `v1442_jeem.json`, `.log`; `v1416_estimates.json` (`fiscal`, `structural`) |
| Table S10, Rival explanations for the income gradient and a kink test | `ekc_v1459_horserace.py` | `v1459_horserace.json`, `.log` |
| Table S11, Shifting-surface restriction | `ekc_v1461_surface.py` | `v1461_surface.json` |
| Table S12, First adoption of wind and solar power | `ekc_v1445_adoption.py` (Panels A, B, D); `ekc_v1447_capacity.py` (Panel C) | `v1445_adoption.json`, `.log`; `v1447_capacity.json`, `.log` |
| Table S13, Within-country-year adoption: resources and 2010–22 | `ekc_v1461_adoption_resource.py` | `v1461_adoption_resource.json` |
| Table S14, Do clean-power costs rise with income? | `ekc_v1460_cost_scaling.py` (Panels A, C); `ekc_v1460_cost_scaling_robust.py` (Panel B; run from `code/` as `python3 ekc_v1460_cost_scaling_robust.py . ../data ../output`) | `v1460_cost_scaling.json`; `v1460_cost_scaling_robust.json` |
| Table S15, First adoption measured per person | `ekc_v1460_adoption_scale.py` (takes the code folder as its first argument) | `v1460_adoption_scale.json` |
| Table S16, Held-out predictions: calibration and other windows | `ekc_v1461_prediction.py`; window length and origins set by `EKC_T`, `EKC_ORIGINS`, `EKC_SUFFIX` (8- and 16-year windows) | `v1461_prediction.json`, `v1461_prediction_T8.json`, `v1461_prediction_T16.json` |
| Figure S1, Returns to abatement at fixed τ | `ekc_v1417.py` | `v1417_estimates.json` (`tau_profile`) |
| Table S17, The current margin at fixed τ | `ekc_v1461_referee2.py` | `v1461_referee2.json` |
| Figure S2, Emissions flatten with income | `ekc_v1442_elasticity.py` (points); `ekc_v1444.py` (model lines) | `v1442_spline_slopes.csv`; `v1444_estimates.json` (`figure_model_elasticity_2022`) |
| Table S18, Income elasticity by income band | `ekc_v1442_elasticity.py` | `v1442_spline_slopes.csv` |
| Table S19, Does the S-shape flatten? | `ekc_v1460_power.py`; `ekc_v1460_flatten_test.py`; `ekc_v1460_sshape_table.py` (rows) | `v1460_power.json`; `v1460_flatten_test.json`; `v1460_sshape_table.tex` |
| Table S20, The long-run margin across specifications | collects results of the scripts for Tables 3, S4, S5, S8 and S21 | — |
| Table S21, Economic structure, energy prices and fossil endowments | `ekc_v1448_drivers.py` (Panels A–B); `ekc_v1449_shifters.py` (Panel C) | `v1448_drivers.json`, `.log`; `v1449_shifters.json`, `.log` |
| Table S22, Instrumenting income with trading partners' income | `ekc_iv8.py`; lead test `ekc_v1417.py` | `iv8_estimates.json`; `v1417_estimates.json` (`lead_test`) |
| Table S23, Territorial and consumption-based emissions | `ekc_consumption.py` | `consumption_estimates.json` |
| Table S24, Legacy substitution vs official total energy supply | `from_v14_32/compare_official_tes.py` | `v1432/tes/tes_matched_regressions.csv` |
| Table S25, Finite abatement spending and the current margin | `ekc_v1461_margin_sensitivity.py` | `v1461_margin_sensitivity.json` |
| Online Appendix text: elasticity by τ; unit roots and cointegration; population growth; channels behind the income gradient; other instruments; energy accounting; further adoption checks | `ekc_v1442_elasticity.py`; `ekc_unitroot.py`; `ekc_v1444_pop.py`; `ekc_v1412.py`, `ekc_institutions.py`; `ekc_iv2.py`, `ekc_iv3.py`, `ekc_v147.py`, `ekc_bounds.py`; `ekc_v1442_energy_accounting.py`; `ekc_v1459_saturation.py`, `ekc_v1459_adoption_within.py` | `v1442_elasticity_by_tau.csv`; `unitroot_estimates.json`; `v1444_pop.json`; `v1412_estimates.json`, `institutions_estimates.json`; `iv2_`, `iv3_`, `v147_`, `bounds_estimates.json`; `v1442_energy_accounting_sensitivity.csv`; `v1459_saturation.json`, `v1459_adoption_within.json` |

Other scripts in `code/` produce diagnostics and explorations that the paper does not report. `code/from_v14_32/` holds scripts from the author's earlier empirical archive; it has its own `ekc_estimation.py`, used only by `activity_bootstrap.py`. `code/sysdisp.py` is a copy of `from_v14_32/ekc_system_dispersion.py`.

## Data sources

| File | Source | Licence or terms |
| --- | --- | --- |
| `owid-co2-data.csv` | Our World in Data, CO2 and GHG emissions (GitHub `owid/co2-data`, legacy file) | CC BY 4.0 |
| `owid-energy-data.csv` | Our World in Data, energy dataset (GitHub `owid/energy-data`), legacy file with substitution-method primary energy | CC BY 4.0 |
| `owid_energy_official_TES.csv` | Our World in Data, energy dataset, release with official total energy supply (`total_energy_twh`); not spliced with the legacy file | CC BY 4.0 |
| `pwt1001.csv` | Penn World Table 10.01 (Feenstra, Inklaar and Timmer 2015) | CC BY 4.0 |
| `countries.csv` | Google public country centroids (DSPL) | public |
| `owid_solar_pv_module_costs.csv` | Our World in Data: solar PV module prices, 1976–2019 | CC BY 4.0 |
| `owid_irena_renewable_costs_2020.csv` | Our World in Data: IRENA (2020) world LCOE series | CC BY 4.0 |
| `gapminder_industry_percent_of_gdp.csv` | World Bank WDI, industry value added (% of GDP), via Gapminder Systema Globalis (GitHub `open-numbers/ddf--gapminder--systema_globalis`, downloaded 8 December 2026) | CC BY 4.0 |
| `gapminder_pump_price_gasoline.csv` | World Bank WDI, pump price for gasoline (US$ per litre), same source | CC BY 4.0 |
| `owid_metal_production_clio_usgs.csv` | Our World in Data: Clio-Infra and USGS metal production | CC BY 4.0 |
| `CMO-Historical-Data-Annual.xlsx` | World Bank Commodity Price Data (Pink Sheet), annual, real | CC BY 4.0 |
| `IRENA-RenPwrGenCosts-2023.xlsx` | IRENA (2024), Renewable Power Generation Costs in 2023 | IRENA terms, with attribution |
| `IRENASTAT-ELEC-C-2026.xlsx` | IRENASTAT, electricity statistics | IRENA terms, with attribution |
| `imts_annual_bilateral.csv.gz` | Extract from IMF International Trade in Goods (by partner country), IMTS; see the notice below | IMF terms; see the notice below |
| `baci_hs22_2022_commodities.csv` | Extract from CEPII BACI, HS22 nomenclature, version 202601, year 2022 | Etalab Open Licence 2.0 |
| `solargis_pvpotential_countryranking_2020.csv` | ESMAP/World Bank and Solargis (2020), Global Photovoltaic Power Potential by Country (Global Solar Atlas) | CC BY 4.0 |
| `iea_pams_derived.csv.gz` | Derived from the IEA Policies and Measures Database; see the notice below | IEA terms; see the notice below |
| `sitc4_exports.csv.gz` | Extract from Harvard Growth Lab, Atlas of Economic Complexity, country-product-year trade, SITC Rev. 2, 4-digit, 1962–2024 | CC BY-NC-SA 4.0 |
| `vdem_core.csv.gz` | Extract from the V-Dem Country-Year dataset (vdemdata R package, GitHub `vdeminstitute/vdemdata`) | CC BY-SA 4.0 |

### Notice: IEA policy data

IEA Policies and Measures Database © OECD/IEA, downloaded November 2026. Part of the measures come from the IEA/IRENA Global Renewable Energy Policies and Measures Database © OECD/IEA and IRENA, downloaded November 2026; the column `joint_iea_irena` marks them.

`data/iea_pams_derived.csv.gz` is modified by the author. It is not a copy of the database. It keeps one row per national measure that is not "Announced" (11,075 measures), with only the start year, the end year, the ISO3 codes of the countries covered, an anonymous title id, and keyword flags that the author computed from each measure's title, description and technology fields (renewables, carbon pricing, coal exit, air pollution, wind, solar). It holds no text from the database. `code/ekc_pams_prep.py` builds it from the full export, which users can download from the [IEA Policies and Measures Database](https://www.iea.org/policies). Use of the database is subject to the [IEA terms of use for the Policies and Measures Databases](https://www.iea.org/terms/terms-of-use-for-the-policies-and-measures-databases-pams).

### Notice: IMF trade data

Source: International Monetary Fund, International Trade in Goods (by partner country), IMTS, dataset IMF.STA:IMTS 1.0.0, downloaded 26 November 2026 from the [IMF Data portal](https://data.imf.org/en/datasets/IMF.STA:IMTS). Use is subject to the [IMF copyright and usage terms](https://www.imf.org/en/about/copyright-and-terms).

`data/imts_annual_bilateral.csv.gz` is modified by the author. `code/ekc_imts_prep.py` keeps the annual series of exports (FOB, US dollars) and imports (CIF, US dollars, used as mirror data) for 1960–2022, drops missing and non-positive values, takes reporter and partner codes from the series code, and reshapes the data to one row per reporter, partner, flow and year, with values in million US dollars.

## Rebuilding the extracts from the raw downloads

The raw files are not included (IMTS 415 MB, BACI 301 MB, Atlas 169 MB, V-Dem 34 MB, IEA PAMS full export). Download them from the sources above and run:

```
python3 code/ekc_imts_prep.py dataset_..._IMF.STA_IMTS_1.0.0.zip data/imts_annual_bilateral.csv.gz
python3 code/ekc_baci_prep.py BACI_HS22_V202601.zip 2022 data/baci_hs22_2022_commodities.csv
python3 code/ekc_sitc_prep.py sitc_country_product_year_4.zip data/sitc4_exports.csv.gz
python3 code/ekc_vdem_prep.py vdem.RData data/vdem_core.csv.gz        # needs pyreadr
python3 code/ekc_pams_prep.py IEA_PAMS_Export.csv data/iea_pams_derived.csv.gz
```

## Notes

- Random numbers are used for the simulated critical values in `ekc_unitroot.py` (seed 20261126, 499 replications), the country bootstrap in `ekc_estimation.py`, and `from_v14_32/activity_bootstrap.py` (seed 20261128, 199 draws).
- Policy measures are classified by keywords in their title and description; the patterns are in `ekc_pams_prep.py`.
- The main specification uses no continent effects. Some scripts also compute continent-year and leave-continent-out versions (in `v147_estimates.json`, `bounds_estimates.json` and the `--explore` outputs); continents come from `pycountry-convert`.
- `from_v14_32/heterogeneity.py` warns that a design matrix is rank-deficient. The warning concerns its panel regressions, where the four quartile trends and the year effects are collinear; the paper does not use them.
