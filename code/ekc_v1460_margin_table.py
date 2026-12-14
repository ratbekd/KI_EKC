"""v14.60: rows for main Table tab:margin_oos (from output/v1460_margin_oos.json and v1460_fixes.json)
and OA Table tab:costs Panel C (from v1460_fixes.json). Writes output/v1460_margin_table.tex and
output/v1460_cost_panel.tex."""
import sys, os, json
OUT = sys.argv[1] if len(sys.argv) > 1 else "output"
O = json.load(open(os.path.join(OUT, "v1460_margin_oos.json")))
F = json.load(open(os.path.join(OUT, "v1460_fixes.json")))
n = lambda v, k=3: (f"{v:.{k}f}").replace("-", "$-$")
ps = lambda a, k=3: f"{n(a[0], k)} ({abs(a[1]):.{k}f})"
L = []
fp = O["fit_1965_2009"]
L.append(r"\multicolumn{3}{l}{\emph{A. Model fitted to 1965--2009: $\Theta=" + f"{fp['theta']:.2f}" + r"$, $\tau=" + f"{fp['tau']:.2f}" + r"$, $\gamma=" + f"{fp['gamma']:.3f}" + r"$}} \\")
L.append(r" & Own income growth & Common growth, 0.022 \\")
a, b = O["own_growth"], O["common_0.022"]
L.append(r"Countries with predicted fall ($M_i>0$) & " + f"{a['pred_pos']} & {b['pred_pos']}" + r" \\")
L.append(r"\quad of which emissions fell (\%) & " + f"{100*a['fell_if_pred_pos']:.0f} & {100*b['fell_if_pred_pos']:.0f}" + r" \\")
L.append(r"Countries with predicted rise ($M_i\le0$) & " + f"{a['pred_neg']} & {b['pred_neg']}" + r" \\")
L.append(r"\quad of which emissions fell (\%) & " + f"{100*a['fell_if_pred_neg']:.0f} & {100*b['fell_if_pred_neg']:.0f}" + r" \\")
L.append(r"Sign predicted correctly (\%) & " + f"{100*a['agree']:.0f} & {100*b['agree']:.0f}" + r" \\")
L.append(r"Slope of $-\Delta\ln P$ on $M_i$ (model: 1) & " + f"{ps(a['slope'], 2)} & {ps(b['slope'], 2)}" + r" \\")
L.append(r"Constant & " + f"{ps(a['const'])} & {ps(b['const'])}" + r" \\[4pt]")
lv = F["fix2"]["levels"]
L.append(r"\multicolumn{3}{l}{\emph{B. Current margin in 2022, full-sample levels estimate, by income (\$ thousand)}} \\")
L.append(r" & Mean $M_i$ & Positive (\%) \\")
for k, lab in [("0-5", "Below 5"), ("5-15", "5--15"), ("15-35", "15--35"), ("35-1000000000.0", "Above 35")]:
    o = lv["by_income_2022"][k]
    L.append(f"{lab} ({o['n']} countries) & {ps(o['M'])} & {100*o['share_pos']:.0f}" + r" \\")
L.append(r"Share of countries with $M_i>0$: 1990, 2000, 2010, 2022 (\%) & \multicolumn{2}{c}{" + ", ".join(f"{100*lv['share_pos_'+str(y)]:.0f}" for y in (1990, 2000, 2010, 2022)) + r"} \\")
open(os.path.join(OUT, "v1460_margin_table.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
c = F["fix1"]["lnPy"]
C = [r"\multicolumn{4}{l}{\emph{C. Emission intensity, location driven by a wind and solar cost index, $\tau$ free, 1990--2022}} \\",
     r" & Trend & Cost index & Both \\", r"\midrule"]
C.append(r"Country effects only: $\beta$ (log cost index) & & " + ps(c["C"]["beta"]) + " & " + ps(c["CT"]["beta"]) + r" \\")
C.append(r"\quad $\gamma$ (trend) & " + ps(c["T"]["gamma"]) + " & & " + ps(c["CT"]["gamma"]) + r" \\")
C.append(r"\quad threshold shift 1990--2022 from cost & & " + ps(c["C"]["shift_1990_2022"], 2) + " & " + ps(c["CT"]["cost_part"], 2) + r" \\")
C.append(r"\quad threshold shift 1990--2022 from trend & " + ps(c["T"]["shift_1990_2022"], 2) + " & & " + ps(c["CT"]["trend_part"], 2) + r" \\")
C.append(r"\quad sum of squared residuals & " + f"{c['T']['ssr']:.2f} & {c['C']['ssr']:.2f} & {c['CT']['ssr']:.2f}" + r" \\")
C.append(r"With year effects: $\beta$ (log cost index) & & " + ps(c["C_yfe"]["beta"]) + " & " + ps(c["CT_yfe"]["beta"]) + r" \\")
C.append(r"\quad $\gamma$ (trend) & " + ps(c["T_yfe"]["gamma"]) + " & & " + ps(c["CT_yfe"]["gamma"]) + r" \\")
C.append(r"\quad sum of squared residuals & " + f"{c['T_yfe']['ssr']:.2f} & {c['C_yfe']['ssr']:.2f} & {c['CT_yfe']['ssr']:.2f}" + r" \\")
C.append(r"Both, $\ln CI$: $\beta$; $\gamma$ & \multicolumn{3}{c}{" + ps(F["fix1"]["lnCI"]["CT"]["beta"]) + "; " + ps(F["fix1"]["lnCI"]["CT"]["gamma"]) + r"} \\")
C.append(r"Both, $\ln EI$: $\beta$; $\gamma$ & \multicolumn{3}{c}{" + ps(F["fix1"]["lnEI"]["CT"]["beta"]) + "; " + ps(F["fix1"]["lnEI"]["CT"]["gamma"]) + r"} \\")
C.append(r"Observations (countries) & \multicolumn{3}{c}{" + f"{c['T']['n']:,} ({c['T']['N']})" + r"} \\")
open(os.path.join(OUT, "v1460_cost_panel.tex"), "w").write("\n".join(C) + "\n")
print("\n".join(C))
print("dlnC_2022", F["cost_index"])
