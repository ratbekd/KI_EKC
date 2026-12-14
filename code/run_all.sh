#!/usr/bin/env bash
# Reproduce the estimates of the revised paper (scripts up to v14.44).
# Inputs in ../data (see ../README.md): owid-co2-data.csv, owid-energy-data.csv,
# pwt1001.csv, countries.csv, owid_solar_pv_module_costs.csv, owid_irena_renewable_costs_2020.csv,
# owid_energy_official_TES.csv, imts_annual_bilateral.csv.gz, baci_hs22_2022_commodities.csv, owid_metal_production_clio_usgs.csv,
# CMO-Historical-Data-Annual.xlsx, IRENA-RenPwrGenCosts-2023.xlsx,
# solargis_pvpotential_countryranking_2020.csv, iea_pams_derived.csv.gz, sitc4_exports.csv.gz, vdem_core.csv.gz.
set -euo pipefail
cd "$(dirname "$0")"
DATA=../data
OUT=../output
echo "Input hashes:"
sha256sum "$DATA"/*.csv "$DATA"/*.gz "$DATA"/*.xlsx
mkdir -p "$OUT"
# The table numbers in the comments below are from earlier versions (v14.49 and later). README.md maps every v14.59 table and figure to its script and output.
# v13.3 estimation code, unchanged: Table 2 statistics, Table S3 (trends), Table S6 (FE vs CCE). 999 country-bootstrap draws, about 1 minute.
python3 ekc_estimation.py --data "$DATA/owid-co2-data.csv" --bootstrap 999 \
  --output "$OUT/ekc_estimation_results" > "$OUT/ekc_estimation_results.log" 2>&1
python3 ekc_robustness.py --data "$DATA/owid-co2-data.csv" \
  --output "$OUT/ekc_robustness_results" > "$OUT/ekc_robustness_results.log" 2>&1
python3 ekc_revision_estimates.py "$DATA" "$OUT"   # Table 2; Table 3 main row; Figure 3; Tables S7 and S9 (sample rows, structural CI)
python3 ekc_costs.py "$DATA" "$OUT"               # Table S8
python3 ekc_iv.py "$DATA" "$OUT"                  # gravity-weight instrument, system GMM (text)
# raw-file extracts (only if the large IMTS and BACI downloads are present):
# python3 ekc_imts_prep.py IMTS.zip "$DATA/imts_annual_bilateral.csv.gz"
# python3 ekc_baci_prep.py BACI_HS22_V202601.zip 2022 "$DATA/baci_hs22_2022_commodities.csv"
python3 ekc_iv2.py "$DATA" "$OUT"                 # Table S20 row 'scaled by export share'; commodity-price IV (Online Appendix text)
python3 ekc_country_costs.py "$DATA" "$OUT"       # Table S10 (country costs; energy-source channel, Panel C)
python3 ekc_consumption.py "$DATA" "$OUT"         # Table S22 (territorial vs consumption-based CO2)
python3 ekc_iv3.py "$DATA" "$OUT"                 # Table S20 all-partner trend row; other candidates
python3 ekc_unitroot.py "$DATA" "$OUT" 499        # Table 7 (CIPS, Westerlund); Table 2 long differences
python3 ekc_v147.py "$DATA" "$OUT"                # Table S12 gas/coal and fossil rows; Table S20 row 'beyond 2,000 km'
python3 ekc_solar_resource.py "$DATA" "$OUT"      # Table S12: solar-potential rows and Panel B
python3 ekc_policy.py "$DATA" "$OUT"              # Table S13 (IEA policies) and coal-exit event study
python3 ekc_v1411.py "$DATA" "$OUT"               # Table 5
python3 ekc_v1412.py "$DATA" "$OUT"               # Tables S15 and S16 (channels)
python3 ekc_institutions.py "$DATA" "$OUT"         # Tables S15 and S16 (V-Dem institutions)
python3 ekc_iv8.py "$DATA" "$OUT"                 # OA Tables S13-S14
python3 ekc_bounds.py "$DATA" "$OUT"              # Table S20 Panel B (Oster bounds); Conley and Lewbel in CHANGES.md
python3 ekc_v1416.py "$DATA" "$OUT"               # Table 6; Table S15 Holm p and Panel C; Table S20 continent-year rows, Panel D
python3 ekc_v1417.py "$DATA" "$OUT" 199           # Figure 1 (tau profile); Table 3 and S9 added rows; lead test; Table S20 Panel C; Driscoll-Kraay errors
# v14.42 additions.
python3 ekc_v1442_elasticity.py "$DATA/owid-co2-data.csv" "$OUT" > "$OUT/v1442_elasticity.log"   # OA Tables S1-S2 (elasticity by tau; spline); Section 6 "flattening" result
python3 ekc_v1442_logistic_margin.py "$DATA/owid-co2-data.csv" > "$OUT/v1442_logistic_margin.txt"   # Kaya split, margin 0.021 (0.013); uses sysdisp.py
python3 ekc_v1442_checks.py "$DATA/owid-co2-data.csv" > "$OUT/v1442_checks.txt"   # between-country EI/CI slopes; first-difference elasticity
python3 ekc_v1442_energy_accounting.py "$DATA/owid-co2-data.csv" "$DATA/owid-energy-data.csv" "$OUT" > "$OUT/v1442_energy_accounting.log"   # OA Table S25
python3 ekc_v1442_jeem.py "$DATA" "$OUT" > "$OUT/v1442_jeem.log"   # v14.43: Online Appendix table on the shape of the decline gradient and fiscal capacity in the thresholds (Table S14); Section 6.4 numbers
python3 ekc_v1444.py "$DATA" "$OUT" 499 > "$OUT/v1444.log"   # v14.44: Figure 2 model lines, Section 6.1 waiting times; also a moving-threshold test not in the paper (CHANGES.md)
python3 ekc_v1444_pop.py "$DATA" "$OUT" > "$OUT/v1444_pop.log"   # v14.44: OA Table S23 (population growth)
python3 ekc_v1445_adoption.py "$DATA" "$OUT" > "$OUT/v1445_adoption.log"   # v14.45: OA Table S11 (first adoption of wind and solar)
python3 ekc_v1447_capacity.py "$DATA" "$OUT" > "$OUT/v1447_capacity.log"   # v14.47: OA Table S11, Panel C (state capacity and adoption)
python3 ekc_v1448_drivers.py "$DATA" "$OUT" > "$OUT/v1448_drivers.log" 2>/dev/null   # v14.48: OA Table S24 (structure, energy prices, fossil endowments)
python3 ekc_v1449_shifters.py "$DATA" "$OUT" > "$OUT/v1449_shifters.log" 2>&1   # v14.49: OA Table S24, Panel C (drivers as threshold shifters)
python3 ekc_v1451_diagnostics.py "$DATA" "$OUT" > "$OUT/v1451_diagnostics.log" 2>&1   # v14.51: rebuilt five-year reversals, conditional predictions, technology entry
python3 ekc_v1459_horserace.py "$DATA" "$OUT" > "$OUT/v1459_horserace.log" 2>&1   # v14.59: OA Table S14 (rival explanations, kink test); Section 6.4 numbers
python3 ekc_v1459_grid_table.py ../grid/annual_benchmarks/summary.csv "$OUT/v1459_grid_table.tex"   # v14.59: OA Table S27 rows (grid benchmarks)
python3 ekc_v1459_saturation.py "$DATA" "$OUT" > "$OUT/v1459_saturation.log" 2>&1          # v14.60: OA Section S5.3 (saturation checks, France and Sweden)
python3 ekc_v1459_adoption_within.py "$DATA" "$OUT" 100 > "$OUT/v1459_adoption_within.log" 2>&1   # v14.60: OA Section S5.3 (adoption levels, within countries)
python3 ekc_v1460_power.py "$DATA" "$OUT" 100 > "$OUT/v1460_power.log" 2>&1                 # v14.60: OA Table S15 Panel A, Section 6.4
python3 ekc_v1460_flatten_test.py "$DATA" "$OUT" 40 > "$OUT/v1460_flatten_test.log" 2>&1    # v14.60: OA Table S15 Panels B-D, Section 6.4
python3 ekc_v1460_sshape_table.py "$OUT" > /dev/null                                          # v14.60: OA Table S15 rows
python3 ekc_v1460_fixes.py "$DATA" "$OUT" > "$OUT/v1460_fixes.log" 2>&1           # v14.60: main Table 9 Panel D, OA Table S6 Panel C, Section 6.2 sentence
python3 ekc_v1460_margin_oos.py "$DATA" "$OUT" > "$OUT/v1460_margin_oos.log" 2>&1  # v14.60: main Table 9 Panel A (Section 6.7)
python3 ekc_v1460_benchmarks.py "$DATA" "$OUT" > "$OUT/v1460_benchmarks.log" 2>&1  # Table 9 Panels B-C; Table 2 LD thresholds
python3 ekc_v1460_cost_policy.py "$DATA" "$OUT" > "$OUT/v1460_cost_policy.log" 2>&1  # Table 3 cols 3-5; OA Table S8 Panel D
python3 ekc_v1460_margin_table.py "$OUT" > /dev/null                                 # v14.60: rows of Table 9 and Table S6 Panel C
python3 ekc_v1460_learning.py "$DATA" "$OUT" > "$OUT/v1460_learning.log" 2>&1     # v14.60: OA Table S8 (learning curves), Section 6.2 sentences
python3 ekc_v1460_learning_panel.py "$DATA" "$OUT" > "$OUT/v1460_learning_panel.log" 2>&1   # v14.60: OA Table S8 Panels E-G (technology panel, spillover)
python3 ekc_v1460_learning_table.py "$OUT" > /dev/null                               # v14.60: rows of OA Table S8
python3 ekc_v1461_adoption_inference.py "$DATA" "$OUT" > "$OUT/v1461_adoption_inference.log" 2>&1   # v14.61: main Table 8 Panel B (shared-shock inference)
python3 ekc_v1461_margin_sensitivity.py "$DATA" "$OUT" 1000 > "$OUT/v1461_margin_sensitivity.log" 2>&1   # v14.61: main Tables 4-5, OA Table S25, Section 6.1 numbers
python3 ekc_v1461_mechanism_figure.py "$DATA" "$OUT" > /dev/null                      # v14.61: main Figure 1 coordinates (reads the previous output)
python3 ekc_v1461_surface.py "$DATA" "$OUT" > "$OUT/v1461_surface.log" 2>&1           # v14.61: OA Table S17 (shifting-surface restriction)
python3 ekc_v1461_prediction.py "$DATA" "$OUT" 999 > "$OUT/v1461_prediction.log" 2>&1  # v14.61: main Table 8 (about 60 minutes; pass a smaller number of draws to shorten)
EKC_T=8 EKC_ORIGINS=1990,1998,2006,2014 EKC_SUFFIX=_T8 python3 ekc_v1461_prediction.py "$DATA" "$OUT" 0 > "$OUT/v1461_prediction_T8.log" 2>&1     # v14.61 referee round: 8-year windows (Section 6.4)
EKC_T=16 EKC_ORIGINS=1982,1990,1998,2006 EKC_SUFFIX=_T16 python3 ekc_v1461_prediction.py "$DATA" "$OUT" 0 > "$OUT/v1461_prediction_T16.log" 2>&1  # 16-year windows; the text uses origins 1990-2006 (1982 fit is degenerate)
python3 ekc_v1461_referee2.py "$DATA" "$OUT" 1000 > "$OUT/v1461_referee2.log" 2>&1   # v14.61 referee round: OA Tables S3, S18, S21 rows; Table 3 intervals; Table 4 rows; Section 6.1 numbers
python3 ekc_v1461_referee2b.py "$DATA" "$OUT" > "$OUT/v1461_referee2b.log" 2>&1     # Table 3 long-difference intervals; Table 4 cost-index row (reads v1461_referee2.json)
python3 ekc_v1461_adoption_resource.py "$DATA" "$OUT" > "$OUT/v1461_adoption_resource.log" 2>&1   # OA Table S15
# Scripts from the author's v14.32 empirical archive (code/from_v14_32/, unchanged except paths). Outputs in ../output/v1432/.
V=../output/v1432; mkdir -p "$V"
python3 from_v14_32/ekc_system_dispersion.py "$DATA/owid-co2-data.csv" --outdir "$V/system_dispersion" > "$V/system_dispersion.log"   # OA Table S4; fitted activation shares for S18-S19
python3 from_v14_32/activity_bootstrap.py --data "$DATA/owid-co2-data.csv" --output "$V/bootstrap" --draws 199 --seed 20261128 > "$V/bootstrap.log"   # OA Table S5
python3 from_v14_32/ekc_adoption_validation.py --energy "$DATA/owid-energy-data.csv" --co2 "$DATA/owid-co2-data.csv" \
  --activation "$V/system_dispersion/fitted_activity_activation_shares.csv" --outdir "$V/adoption_validation" \
  --horizons 5 10 --preperiod-end 1999 > "$V/adoption_validation.log"   # OA Tables S18-S19
python3 from_v14_32/ekc_empirical_extensions.py "$DATA/owid-co2-data.csv" --outdir "$V/extensions" --bootstrap 0 > "$V/extensions.log"   # OA Tables S21, S27
python3 from_v14_32/compare_official_tes.py --tes "$DATA/owid_energy_official_TES.csv" --co2 "$DATA/owid-co2-data.csv" \
  --legacy "$DATA/owid-energy-data.csv" --tes-column total_energy_twh --out "$V/tes" > "$V/tes.log"   # OA Table S26
python3 from_v14_32/heterogeneity.py "$V/tes/tes_matched_panel.csv" "$DATA/owid_energy_official_TES.csv" "$V/heterogeneity" > "$V/heterogeneity.log" 2>&1   # OA Table S17

# Optional: instrument explorations reported only in CHANGES.md (not in the paper).
if [ "${1:-}" = "--explore" ]; then
  python3 ekc_iv4.py "$DATA" "$OUT"   # regional-shock-purged instruments
  python3 ekc_iv5.py "$DATA" "$OUT"   # import-demand Bartik
  python3 ekc_iv6.py "$DATA" "$OUT"   # product-level Bartik (Atlas SITC)
  python3 ekc_iv7.py "$DATA" "$OUT"   # farm-goods commodity instrument
fi
# Optional: theory and simulation scripts from v13.3 (not used by any v14 result).
if [ "${1:-}" = "--legacy" ]; then
  cd legacy_v13
  L="../$OUT/legacy_v13"; mkdir -p "$L"
  python3 ekc_abatement_share.py > "$L/abatement_share_output.txt"
  python3 ekc_many_activities.py > "$L/many_activities_output.txt"
  python3 ekc_learning.py --self-test --horizon 300 --maxiter 3000 --output "$L/learning_results" > "$L/learning_output.txt"
  python3 ekc_claims_check.py > "$L/claims_check_output.txt"
  python3 ekc_reindustrialisation.py --horizon 100 --shock-year 40 --sigma-post 0.15 \
    --reshoring-share 0.5 --output "$L/reindustrialisation_results" > "$L/reindustrialisation_output.txt"
  cd ..
fi
rm -rf __pycache__ legacy_v13/__pycache__ from_v14_32/__pycache__
