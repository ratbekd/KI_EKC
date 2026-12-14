"""v14.60: rows of OA Table tab:learning from output/v1460_learning.json and v1460_fixes.json.
Writes output/v1460_learning_table.tex."""
import sys, os, json
OUT = sys.argv[1] if len(sys.argv) > 1 else "output"
L = json.load(open(os.path.join(OUT, "v1460_learning.json")))
F = json.load(open(os.path.join(OUT, "v1460_fixes.json")))
n = lambda v, k=3: f"{v:.{k}f}".replace("-", "$-$")
ps = lambda a, k=3: f"{n(a[0], k)} ({abs(a[1]):.{k}f})"
R = [r"\multicolumn{4}{l}{\emph{A. Wright's law: $\ln(\text{cost}_t)=a-\lambda\ln K_t$}} \\",
     r" & Years & $\lambda$ & Learning rate (\%) \\", r"\midrule"]
for k, lab in [("solar_module", "Solar module price, on cumulative solar generation"),
               ("solar_lcoe_spliced", "Solar levelised cost, on cumulative solar generation"),
               ("wind_lcoe", "Onshore wind levelised cost, on cumulative wind generation"),
               ("cost_index_on_K_ws", "Cost index, on cumulative wind and solar generation")]:
    o = L[k]
    R.append(f"{lab} & {o['years'][0]}--{o['years'][1]} & {ps(o['lambda'])} & {100*o['learning_rate']:.0f}" + r" \\")
R.append(r"\multicolumn{4}{l}{\emph{B. With a linear time trend added}} \\")
for k, lab in [("solar_lcoe_spliced_with_trend", "Solar levelised cost"), ("wind_lcoe_with_trend", "Onshore wind levelised cost")]:
    o = L[k]
    R.append(f"{lab} & {o['years'][0]}--{o['years'][1]} & {ps(o['lambda'])} & trend {ps(o['trend'])}" + r" \\")
R.append(r"\multicolumn{4}{l}{\emph{C. From costs to thresholds, emission intensity}} \\")
b = F["fix1"]["lnPy"]["C"]["beta"]
R.append(r"Threshold shift per log unit of cost, $\beta$ (Table~\ref{tab:costs}, Panel C) & & \multicolumn{2}{c}{" + ps(b) + r"} \\")
R.append(r"Implied shift per log unit of world deployment, $\beta\lambda$ & & \multicolumn{2}{c}{" + ps(L["implied_kappa_beta_times_lambda"]) + r"} \\")
R.append(r"Direct estimate, $\kappa$ (Table~\ref{tab:measured}) & & \multicolumn{2}{c}{0.039 (0.015)} \\")
R.append(r"Implied yearly threshold decline, $\beta\lambda g_K$, with $g_K=" + f"{L['world_K_growth_1990_2022']:.3f}" + r"$ & & \multicolumn{2}{c}{" + f"{L['implied_gamma']:.4f}" + r"} \\")
R.append(r"Fitted trend, $\gamma$ (Table~\ref{tab:costs}, Panel C) & & \multicolumn{2}{c}{" + ps(F["fix1"]["lnPy"]["T"]["gamma"], 4) + r"} \\")
R.append(r"\multicolumn{4}{l}{\emph{D. Share of world wind and solar generation from countries with income above \$15{,}000 (\%)}} \\")
sh = L["share_ws_generation_from_countries_above_15k"]
R.append(r"1990--2004, 2005--12, 2013--22, 1990--2022 & & \multicolumn{2}{c}{" + ", ".join(f"{100*sh[k]:.0f}" for k in ["1990-2004", "2005-2012", "2013-2022", "1990-2022"]) + r"} \\")
LP = json.load(open(os.path.join(OUT, "v1460_learning_panel.json")))
a = LP["panel_5tech_2010_2019"]
R.append(r"\multicolumn{4}{l}{\emph{E. Technology panel, 2010--19: solar, onshore wind, hydropower, bioenergy, geothermal}} \\")
for k, lab in [("tech_FE", "Technology effects"), ("tech_year_FE", "Technology and year effects"),
               ("tech_year_FE_no_solar", "\\quad without solar"), ("tech_year_FE_no_hydro", "\\quad without hydropower")]:
    o = a[k]
    R.append(f"{lab} & {o['n']} obs. & {ps(o['lambda'])} & {100*o['learning_rate']:.0f}" + r" \\")
b2 = LP["panel_wind_solar_1985_2022"]
R.append(r"\multicolumn{4}{l}{\emph{F. Wind and solar, 1985--2022}} \\")
for k, lab in [("tech_FE_trend", "Technology effects and a common linear trend"), ("tech_year_FE", "Technology and year effects"),
               ("tech_year_FE_techtrend", "Technology and year effects, solar trend")]:
    o = b2[k]
    R.append(f"{lab} & {b2['n']} obs. & {ps(o['lambda'])} & {100*o['learning_rate']:.0f}" + r" \\")
sp = LP["spillover_hazard"]
R.append(r"\multicolumn{4}{l}{\emph{G. Adoption hazard: lagged log cumulative generation of the same technology in countries rich in 1990}} \\")
for k, lab, key in [("poor_yearFE", "Poorer countries, year effects", "lnKrich"), ("poor_yearFE_techtrend", "Poorer countries, year effects, solar trend", "lnKrich"),
                    ("all_yearFE_interaction", "All countries: extra effect in poorer countries", "lnKrich_poor")]:
    o = sp[k]
    R.append(f"{lab} & {o['n']:,} obs. & \\multicolumn{{2}}{{c}}{{{ps(o[key], 2)}}}" + r" \\")
open(os.path.join(OUT, "v1460_learning_table.tex"), "w").write("\n".join(R) + "\n")
print("\n".join(R))
