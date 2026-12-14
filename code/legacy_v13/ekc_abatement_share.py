"""
Checks for the abatement-share problem in the core EKC model (KI_EKC_v2.tex, Section 4).

Model: c = y - G_E - G_C,  EI = EIbar (1 + G_E/g_E)^(-theta_E),  CI = CIbar (1 + G_C/g_C)^(-theta_C),
       P = y EI CI,  U = ln c - nu D(P),  D = ln P (phi = 0) or P^phi / phi.

Part 1: the turning point gbar/(Theta-1) and the identity
        (abatement share at the peak) = (Theta-1) * G*/gbar
        do not depend on the curvature of damages.
Part 2: technical progress that lowers the activation costs g_j over time
        gives realistic abatement shares and a falling emissions path,
        even when Theta < 1.
"""
import numpy as np
from scipy.optimize import minimize


def solve_numeric(y, nu, theta, g, phi=0.0):
    """Maximise utility numerically; returns emissions P and total abatement G."""
    theta, g = np.asarray(theta), np.asarray(g)

    def neg_u(G):
        c = y - G.sum()
        if c <= 1e-12:
            return 1e12
        P = y * np.prod((1 + G / g) ** (-theta))
        damage = nu * np.log(P) if phi == 0 else nu * P ** phi / phi
        return -(np.log(c) - damage)

    best = None
    for start in [(0, 0), (0.05, 0), (0, 0.05), (0.2, 0.2), (0.01, 0.01)]:
        res = minimize(neg_u, np.array(start) * y, bounds=[(0, 0.999 * y)] * 2,
                       method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    G = best.x
    return y * np.prod((1 + G / g) ** (-theta)), G.sum()


def solve_log(y, nu, theta, g):
    """Closed-form solution with log damages (Lemma 2). Returns P and consumption c."""
    theta, g = np.asarray(theta, float), np.asarray(g, float)
    r = g / (nu * theta)                      # activation levels
    order = np.argsort(r)
    active = []
    c = y
    for j in order:                           # add activities while c exceeds activation level
        trial = active + [j]
        c_trial = (y + g[trial].sum()) / (1 + nu * theta[trial].sum())
        if c_trial > r[j]:
            active, c = trial, c_trial
        else:
            break
    P = y * np.prod([(c / r[j]) ** (-theta[j]) for j in active]) if active else y
    return P, c


# ---------------------------------------------------------------------------
# Part 1: damage curvature does not move the turning point
# ---------------------------------------------------------------------------
theta, g = [0.8, 0.7], [4.0, 8.0]
Theta, gbar = sum(theta), sum(g)
print(f"Part 1. Closed-form turning point gbar/(Theta-1) = {gbar / (Theta - 1):.1f}")
ys = np.linspace(10, 60, 2001)
for phi, nu in [(0, 1.0), (1, 0.2), (2, 0.02)]:
    P = np.array([solve_numeric(y, nu, theta, g, phi)[0] for y in ys])
    k = P.argmax()
    G = solve_numeric(ys[k], nu, theta, g, phi)[1]
    print(f"  phi={phi}: peak at y={ys[k]:.2f}; share at peak {G / ys[k]:.3f}; "
          f"(Theta-1)*G/gbar = {(Theta - 1) * G / gbar:.3f}")

# ---------------------------------------------------------------------------
# Part 2: falling activation costs, g_jt = g_j0 * exp(-gamma t)
# ---------------------------------------------------------------------------
def simulate(theta, share_lr=0.03, g_y=0.02, gamma=0.015, y0=2.0, T=200,
             start_E=8.0, start_C=25.0):
    theta = np.asarray(theta)
    Theta = theta.sum()
    nu = share_lr / (Theta * (1 - share_lr))          # long-run share nu*Theta/(1+nu*Theta)
    g0 = np.array([start_E, start_C]) * nu * theta    # activation incomes without progress
    t = np.arange(T + 1)
    y = y0 * np.exp(g_y * t)
    out = np.array([solve_log(y[s], nu, theta, g0 * np.exp(-gamma * s)) for s in t])
    P, c = out[:, 0], out[:, 1]
    return t, y, P, 1 - c / y, Theta, g_y, gamma


for theta2 in ([0.6, 0.5], [0.5, 0.4]):
    t, y, P, share, Th, g_y, gamma = simulate(theta2)
    k = P.argmax()
    lr = g_y * (1 - Th) - Th * gamma
    print(f"\nPart 2. Theta={Th:.1f}, income growth {g_y:.1%}, fall in activation cost {gamma:.1%}")
    print(f"  emissions peak in year {t[k]} at income {y[k]:.1f}")
    for s in [0, 60, 90, 150, 199]:
        print(f"  t={s:3d}  y={y[s]:6.1f}  abatement share={share[s]:.3f}  "
              f"P/y={P[s] / y[s]:.3f}  growth of P={100 * np.log(P[s + 1] / P[s]):5.2f}%")
    print(f"  long-run growth predicted g_y(1-Theta) - Theta*gamma = {100 * lr:.2f}%")
