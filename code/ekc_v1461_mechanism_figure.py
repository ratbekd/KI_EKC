"""v14.61: coordinates for the mechanism figure (main Figure 1).
Left panel: log income paths from 2022 and the income at which the current margin turns positive, y^TS_t
(eq. logistic_threshold), which falls at the future threshold decline. Right panel: implied path of ln P
relative to 2022. Parameters: full-sample levels estimate with tau free (Table 2). Cases:
  baseline   y_2022 = $5,000, g = 0.022, future gamma = fitted gamma;
  richer     y_2022 = $8,000;
  faster growth  g = 0.035;
  faster cost decline  future gamma = 1.5 x fitted.
Writes output/v1461_mechanism_figure.tex (pgfplots \\addplot lines) and output/v1461_mechanism_figure.json.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekc_v1461_common import sp, lam

OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
fit = json.load(open(os.path.join(OUT, "v1461_margin_sensitivity.json")))["fits"]["levels_free"]["p"]
th, mu, tau, gam = fit[0], fit[1], np.exp(fit[2]), fit[3]
cases = {"baseline": (5.0, 0.022, 1.0), "richer": (8.0, 0.022, 1.0), "growth": (5.0, 0.035, 1.0), "cost": (5.0, 0.022, 1.5)}
s = np.arange(0, 48.01, 0.5)
res, lines = {"theta": th, "mu": mu, "tau": tau, "gamma": gam}, []
for k, (y0, g, kg) in cases.items():
    gf = kg * gam
    m_t = mu - gam * 32 - gf * s                      # log threshold location
    yTS = np.exp(m_t) * (g / (th * (g + gf) - g)) ** tau
    y = y0 * np.exp(g * s)
    lnI = -th * tau * sp((np.log(y) - m_t) / tau)
    lnP = np.log(y) + lnI; lnP -= lnP[0]
    cross = float(s[np.nonzero(y > yTS)[0][0]]) if np.any(y > yTS) else None
    peak = float(np.max(lnP))
    res[k] = {"y0": y0, "g": g, "gamma_future": gf, "cross_years": cross, "yTS_2022": float(yTS[0]), "peak_lnP_rise": peak}
    fmt = lambda a, b: " ".join(f"({2022 + u:.1f},{v:.4f})" for u, v in zip(a, b))
    lines.append(f"% {k}: crossing after {cross} years")
    lines.append(f"\\def\\mech{k}inc{{{fmt(s, y)}}}")
    lines.append(f"\\def\\mech{k}thr{{{fmt(s, yTS)}}}")
    lines.append(f"\\def\\mech{k}lnp{{{fmt(s, lnP)}}}")
open(os.path.join(OUT, "v1461_mechanism_figure.tex"), "w").write("\n".join(lines) + "\n")
json.dump(res, open(os.path.join(OUT, "v1461_mechanism_figure.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
