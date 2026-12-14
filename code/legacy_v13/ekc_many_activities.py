"""
Extensions of the core EKC model (KI_EKC_v4.tex):
  Part A: many abatement activities (a marginal abatement cost curve) smooth the kink at activation.
  Part B: two regions with an explicit relocation rule.
Log damages throughout, so each period has a closed-form solution.
"""
import numpy as np


def solve_many(y, nu, theta, g):
    """Closed-form solution with J activities. Returns emissions factor P/(y*Hbar), consumption c, active count."""
    theta, g = np.asarray(theta, float), np.asarray(g, float)
    r = g / (nu * theta)
    idx = np.argsort(r)
    th_s, g_s, r_s = theta[idx], g[idx], r[idx]
    k, c = 0, y                                  # k = number of active activities
    while k < len(r_s):
        c_new = (y + g_s[:k + 1].sum()) / (1 + nu * th_s[:k + 1].sum())
        if c_new > r_s[k]:
            k, c = k + 1, c_new
        else:
            break
    A = np.prod((c / r_s[:k]) ** (-th_s[:k])) if k else 1.0
    return A, c, k


# ---------------------------------------------------------------------------
# Part A: smoothing the kink with many activities and falling costs
# ---------------------------------------------------------------------------
def simulate(J, Theta=1.1, share_lr=0.03, g_y=0.02, gamma=0.015, y0=2.0, T=200, lo=8.0, hi=25.0):
    nu = share_lr / (Theta * (1 - share_lr))
    theta = np.full(J, Theta / J)
    start = np.exp(np.linspace(np.log(lo), np.log(hi), J)) if J > 1 else np.array([lo])
    g0 = start * nu * theta                      # activation incomes without progress
    t = np.arange(T + 1)
    y = y0 * np.exp(g_y * t)
    res = [solve_many(y[s], nu, theta, g0 * np.exp(-gamma * s)) for s in t]
    A = np.array([r[0] for r in res]); c = np.array([r[1] for r in res])
    P = y * A
    return t, y, P, 1 - c / y


print("Part A: growth of emissions (% a year), Theta = 1.1")
for J in (2, 20):
    # J = 2 reproduces Table 4 when activation incomes are 8 and 25
    t, y, P, share = simulate(J)
    gr = 100 * np.diff(np.log(P))
    k = P.argmax()
    jumps = np.abs(np.diff(gr[30:120])).max()
    print(f"  J={J:2d}: peak year {t[k]}, income {y[k]:.1f}; largest year-to-year change in growth {jumps:.2f} pp")
    print("        " + "  ".join(f"t={s}:{gr[s]:5.2f}" for s in (30, 40, 50, 60, 70, 80, 90, 100, 150)))
    print("        share: " + "  ".join(f"t={s}:{100*share[s]:.1f}%" for s in (40, 60, 80, 100, 150, 199)))

# ---------------------------------------------------------------------------
# Part B: two regions, relocation R = sigma * sbar * nN * yN * max(0, 1 - A_N/A_S)
# ---------------------------------------------------------------------------
theta, g = [0.8, 0.7], [4.0, 8.0]
nuN, nuS = 1.0, 0.5
nN, nS = 1.0, 4.0
sbar, hc, dh, sigma = 0.3, 0.5, 1.0, 0.5
t = np.arange(101)
yN = 10 * np.exp(0.015 * t)
yS = 2 * np.exp(0.03 * t)
AN = np.array([solve_many(v, nuN, theta, g)[0] for v in yN])
AS = np.array([solve_many(v, nuS, theta, g)[0] for v in yS])


def paths(sig):
    R = sig * sbar * nN * yN * np.maximum(0, 1 - AN / AS)
    sN = sbar - R / (nN * yN); sS = sbar + R / (nS * yS)
    PN = yN * AN * (hc + dh * sN); PS = yS * AS * (hc + dh * sS)
    return PN, PS, nN * PN + nS * PS, R / (nN * yN), R / (nS * yS)


def local_peaks(P):
    d = np.diff(P)
    return [i for i in range(1, len(d)) if d[i - 1] > 0 and d[i] <= 0]


base, trade = paths(0.0), paths(sigma)
k = trade[3].argmax()
print("\nPart B: two regions, relocation sigma = 0.5")
print(f"  offshored share of North's output rises until year {k} (incomes N {yN[k]:.1f}, S {yS[k]:.1f})")
for name, i, inc in [("North", 0, yN), ("South", 1, yS)]:
    print(f"  {name}: peaks without trade {[(j, round(inc[j], 1)) for j in local_peaks(base[i])]}, "
          f"with relocation {[(j, round(inc[j], 1)) for j in local_peaks(trade[i])]}  (year, income)")
print(f"  World emissions with relocation: up to {100 * np.max(trade[2] / base[2] - 1):.1f}% higher, "
      f"cumulative {100 * (trade[2].sum() / base[2].sum() - 1):.1f}% higher")
print(f"  relocated output relative to South GDP, every 20 years: {np.round(trade[4][::20], 3)}")
