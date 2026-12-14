"""v14.61 shared helpers: levels fits of the emission-intensity equation and current margins.

Levels model:  ln(P/y)_it = a_i [+ d_t] - Theta*tau*S((ln y_it - mu + gamma*t)/tau) [- delta*t]
with S the softplus, t = year - 1990. Power hinge: ln(P/y)_it = a_i - a*max(ln y - mu + gamma*t, 0)^omega.
Standard errors are clustered by country (sandwich on the Jacobian of the demeaned residuals).
"""
import numpy as np, pandas as pd
from scipy.optimize import least_squares

sp = lambda z: np.logaddexp(0, z)
lam = lambda z: 1 / (1 + np.exp(-np.clip(z, -60, 60)))


class Demean:
    """Removes country means, or country and year means (alternating projections)."""
    def __init__(self, s, year_fe=False):
        self.g = pd.factorize(s.iso_code.values)[0]; self.cg = np.bincount(self.g)
        self.year_fe = year_fe
        if year_fe:
            self.h = pd.factorize(s.year.values)[0]; self.ch = np.bincount(self.h)

    def __call__(self, v):
        if not self.year_fe:
            return v - (np.bincount(self.g, v) / self.cg)[self.g]
        v = v.copy()
        for _ in range(200):
            old = v
            v = v - (np.bincount(self.g, v) / self.cg)[self.g]
            v = v - (np.bincount(self.h, v) / self.ch)[self.h]
            if np.max(np.abs(v - old)) < 1e-10:
                break
        return v


def model_fn(spec):
    """Return f(p, x, t) for the activation part, and parameter names."""
    if spec == "logit_free":      # Theta, mu, ln tau, gamma
        return (lambda p, x, t: -p[0] * np.exp(p[2]) * sp((x - p[1] + p[3] * t) / np.exp(p[2]))), ["theta", "mu", "ltau", "gamma"]
    if spec == "logit_tau1":      # Theta, mu, gamma
        return (lambda p, x, t: -p[0] * sp(x - p[1] + p[2] * t)), ["theta", "mu", "gamma"]
    if spec == "logit_tau1_trend":  # Theta, mu, gamma, delta (common trend outside)
        return (lambda p, x, t: -p[0] * sp(x - p[1] + p[2] * t) - p[3] * t), ["theta", "mu", "gamma", "delta"]
    if spec == "power":           # a, mu, ln omega, gamma
        return (lambda p, x, t: -p[0] * np.maximum(x - p[1] + p[3] * t, 0) ** np.exp(p[2])), ["a", "mu", "lomega", "gamma"]
    raise ValueError(spec)


STARTS = {
    "logit_free": [[th, mu, lt, 0.02] for th in (0.5, 1.0) for mu in (np.log(10), np.log(30)) for lt in (np.log(0.5), 0.0)],
    "logit_tau1": [[th, mu, 0.02] for th in (0.8, 1.5) for mu in (np.log(20), np.log(80))],
    "logit_tau1_trend": [[th, mu, 0.03, 0.01] for th in (0.8, 1.5) for mu in (np.log(20), np.log(80))],
    "power": [[a, mu, lo, g] for a in (0.2, 0.5) for mu in (np.log(1), np.log(3)) for lo in (0.0, np.log(2)) for g in (0.01, 0.03)],
}


def fit_levels(s, spec="logit_free", year_fe=False, yv="lnPy", start=None, se=True):
    s = s.reset_index(drop=True)
    D = Demean(s, year_fe); y = D(s[yv].values.astype(float))
    f, names = model_fn(spec); x = s.lny.values; t = s.t.values.astype(float)
    rf = lambda p: y - D(f(p, x, t))
    best = None
    for p0 in ([start] if start is not None else STARTS[spec]):
        try:
            r = least_squares(rf, p0, x_scale="jac", max_nfev=4000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    out = {"p": p, "names": names, "ssr": float(2 * best.cost), "n": len(s), "N": int(s.iso_code.nunique())}
    if se:
        e = rf(p); h = 1e-6 * np.maximum(1, np.abs(p))
        J = np.column_stack([(rf(p + h[j] * np.eye(len(p))[j]) - rf(p - h[j] * np.eye(len(p))[j])) / (2 * h[j]) for j in range(len(p))])
        A = np.linalg.pinv(J.T @ J); G = D.g.max() + 1
        Sg = np.column_stack([np.bincount(D.g, J[:, j] * e, G) for j in range(len(p))])
        out["V"] = A @ (Sg.T @ Sg) @ A * G / (G - 1)
    return out


def H_of(spec, p, u):
    """Returns in use at distance u (current-margin multiplier), and the extra common decline."""
    if spec == "logit_free":
        return p[0] * lam(u / np.exp(p[2])), 0.0
    if spec in ("logit_tau1",):
        return p[0] * lam(u), 0.0
    if spec == "logit_tau1_trend":
        return p[0] * lam(u), p[3]
    if spec == "power":
        om = np.exp(p[2]); return p[0] * om * np.maximum(u, 0) ** (om - 1), 0.0
    raise ValueError(spec)


def gamma_of(spec, p):
    return p[3] if spec in ("logit_free", "power") else p[2]


def current_margin(spec, p, x, t, g):
    gam = gamma_of(spec, p); u = x - p[1] + gam * t
    H, extra = H_of(spec, p, u)
    return H * (g + gam) + extra - g


def wait_years(spec, p, y0=5.0, year=2022, g=0.022, gam_future=None, horizon=300):
    """Years until a country with income y0 (thousand $) in `year`, growing at g, has a positive current margin.
    Thresholds fall at gamma (fitted) up to `year` and at gam_future afterwards."""
    gam = gamma_of(spec, p); gf = gam if gam_future is None else gam_future
    u0 = np.log(y0) - p[1] + gam * (year - 1990)
    s = np.arange(0, horizon + 1e-9, 0.05); u = u0 + (g + gf) * s
    H, extra = H_of(spec, p, u)
    M = H * (g + gf) + extra - g
    pos = np.nonzero(M > 0)[0]
    return float(s[pos[0]]) if len(pos) else np.inf


def crossing_income(spec, p, year=2022, g=0.022):
    """Income (thousand $) at which the current margin is zero in `year` (grid search, 0.2k-500k)."""
    yy = np.exp(np.linspace(np.log(0.2), np.log(500), 6000))
    M = current_margin(spec, p, np.log(yy), year - 1990, g)
    pos = np.nonzero(M > 0)[0]
    return float(yy[pos[0]]) if len(pos) else np.inf
