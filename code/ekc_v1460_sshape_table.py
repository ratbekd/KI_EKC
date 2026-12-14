"""v14.60: rows of Online Appendix table tab:sshape from output/v1460_power.json and
output/v1460_flatten_test.json. Writes output/v1460_sshape_table.tex."""
import sys, os, json
OUT = sys.argv[1] if len(sys.argv) > 1 else "output"
P = json.load(open(os.path.join(OUT, "v1460_power.json")))
F = json.load(open(os.path.join(OUT, "v1460_flatten_test.json")))
Y = ["lnPy", "lnCI", "lnEI"]
f2 = lambda v: f"{v:.2f}".replace("-", "$-$")
k = lambda v: f"{v:,.0f}".replace(",", "{,}")
L = []
L.append(r"\multicolumn{4}{l}{\emph{A. Power hinge, $\ln I_{it}=a_i+\delta t-A\max(u_{it},0)^{\kappa}$}} \\")
L.append(r"$\kappa$ & " + " & ".join(f"{P[y]['kappa']:.2f}" for y in Y) + r" \\")
L.append(r"\quad bootstrap 5--95\% range & " + " & ".join(f"{P[y]['boot_p05_p95']['kappa'][0]:.1f}--{P[y]['boot_p05_p95']['kappa'][1]:.1f}" for y in Y) + r" \\")
L.append(r"\quad draws with $\kappa>1$ (\%) & " + " & ".join(f"{100*P[y]['share_kappa_gt1']:.0f}" for y in Y) + r" \\[4pt]")
L.append(r"\multicolumn{4}{l}{\emph{B. Ceiling on the returns in use: SSR minus SSR without a ceiling [2022 income at half the ceiling, \$ thousand; \% of observations beyond]}} \\")
for c in ["1.0", "2.0", "3.0", "4.0", "6.0"]:
    cells = []
    for y in Y:
        n = F[y]["nested_profile"]; d = n[c]["ssr"] - n["inf"]["ssr"]
        cells.append(f"{f2(d)} [{k(n[c]['half_ceiling_income_2022_k'])}; {100*n[c]['share_obs_beyond_c']:.0f}]")
    L.append(f"$c={float(c):g}$ & " + " & ".join(cells) + r" \\")
L.append(r"Bootstrap draws choosing no ceiling (of 40) & " + " & ".join(str(F[y]["boot_argmin_c"]["inf"]) for y in Y) + r" \\[4pt]")
L.append(r"\multicolumn{4}{l}{\emph{C. Logistic share in use: SSR minus SSR with the midpoint free}} \\")
L.append(r"Free midpoint, 2022 (\$ thousand) & " + " & ".join(k(F[y]["logistic"]["loc_2022_k"]) for y in Y) + r" \\")
for m in ["50", "200", "1000"]:
    L.append(f"Midpoint fixed at \\${k(int(m))}k & " + " & ".join(f2(F[y]["logistic_midpoint_profile"][m]["ssr"] - F[y]["logistic"]["ssr"]) for y in Y) + r" \\")
L.append(r"\multicolumn{4}{l}{\emph{D. Out-of-sample RMSE, 2011--22, from fits to years up to 2010}} \\")
rows = [("Logistic, midpoint free", "logistic_free"), ("Logistic, midpoint \\$50k", "logistic_mid50k"),
        ("Logistic, midpoint \\$200k", "logistic_mid200k"), ("Power hinge", "power"), ("Ceiling with $c=2$", "nested_c2.0")]
for lab, key in rows:
    L.append(lab + " & " + " & ".join(f"{F[y]['oos_rmse_2011_22'][key]:.4f}" for y in Y) + r" \\")
open(os.path.join(OUT, "v1460_sshape_table.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
