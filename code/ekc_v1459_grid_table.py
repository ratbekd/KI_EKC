"""v14.59: Online Appendix table of solar requests reaching break-even after a 20 per cent cut
in generation capital costs, under three electricity-value benchmarks (central: 2020-2024
without 2022; pooled five-year; 2022 alone).

Input: summary.csv from the annual benchmark check (upload_v14_50/annual_benchmarks), which
reports, by operator and period, the requests already viable (base), newly viable (new) and
viable after the cut (after). Regional design only; the Duke local design reuses requests.
Usage: python3 ekc_v1459_grid_table.py path/to/summary.csv [out.tex]
"""
import csv, sys

src = sys.argv[1] if len(sys.argv) > 1 else "upload_v14_50/annual_benchmarks/summary.csv"
out = sys.argv[2] if len(sys.argv) > 2 else None
rows = [r for r in csv.DictReader(open(src)) if r["design"] == "regional"]
lines = []
for region, ops in [("West", ("BPA", "PAC")), ("Southeast", ("DEC", "DEF")), ("PJM", ("PJM",))]:
    cells = []
    for period in ("without_2022", "five_year", "2022"):
        rr = [r for r in rows if r["source"] in ops and r["period"] == period]
        req, base, new, after = (sum(int(r[k]) for r in rr) for k in ("requests", "base", "new", "after"))
        assert base + new == after
        cells += [base, new]
    lines.append(" & ".join([region, str(req)] + [str(c) for c in cells]) + r" \\")
text = "\n".join(lines)
print(text)
if out:
    open(out, "w").write(text + "\n")
