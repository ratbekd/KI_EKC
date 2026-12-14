"""Nonlinear least squares with absorbed fixed effects and country-clustered errors.

For a given parameter vector the fixed effects enter linearly, so they are
concentrated out by applying the within transformation to (lhs - f(params)).
One-way: country demeaning. Two-way: alternating projections (unbalanced panel).
"""
import numpy as np
from scipy.optimize import least_squares


class Within:
    def __init__(self, groups, times=None, tol=1e-10, maxit=500):
        self.g = np.asarray(groups)
        _, self.gi = np.unique(self.g, return_inverse=True)
        self.ng = self.gi.max() + 1
        self.gcount = np.bincount(self.gi)
        self.two = times is not None
        if self.two:
            _, self.ti = np.unique(np.asarray(times), return_inverse=True)
            self.nt = self.ti.max() + 1
            self.tcount = np.bincount(self.ti)
        self.tol, self.maxit = tol, maxit

    def _dm(self, v, idx, n, cnt):
        if v.ndim == 1:
            return v - (np.bincount(idx, v, n) / cnt)[idx]
        out = np.empty_like(v)
        for k in range(v.shape[1]):
            out[:, k] = v[:, k] - (np.bincount(idx, v[:, k], n) / cnt)[idx]
        return out

    def __call__(self, v):
        v = np.asarray(v, float)
        if not self.two:
            return self._dm(v, self.gi, self.ng, self.gcount)
        x = v.copy()
        for _ in range(self.maxit):
            x_old = x
            x = self._dm(self._dm(x, self.gi, self.ng, self.gcount), self.ti, self.nt, self.tcount)
            if np.max(np.abs(x - x_old)) < self.tol:
                break
        return x


def fit(f, lhs, p0, W, clusters, bounds=(-np.inf, np.inf), names=None):
    """Minimise ||W(lhs - f(p))||^2. Returns estimates and clustered covariance."""
    lhs = np.asarray(lhs, float)
    Wl = W(lhs)

    def resid(p):
        return Wl - W(f(p))

    r = least_squares(resid, p0, bounds=bounds, method="trf", x_scale="jac",
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=20000)
    p = r.x
    e = resid(p)
    J = r.jac  # d resid / dp
    # numerical jacobian at the optimum for accuracy
    h = 1e-6 * np.maximum(1.0, np.abs(p))
    J = np.column_stack([(resid(p + h[k] * np.eye(len(p))[k]) - resid(p - h[k] * np.eye(len(p))[k])) / (2 * h[k])
                         for k in range(len(p))])
    _, ci = np.unique(np.asarray(clusters), return_inverse=True)
    G = ci.max() + 1
    S = np.zeros((G, len(p)))
    for k in range(len(p)):
        S[:, k] = np.bincount(ci, J[:, k] * e, G)
    A = np.linalg.pinv(J.T @ J)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    return dict(p=p, V=V, ssr=float(e @ e), n=len(e), G=G, names=names, resid=e,
                status=r.status, at_bound=[bool(np.isclose(p[k], bounds[0][k]) or np.isclose(p[k], bounds[1][k]))
                                           if np.ndim(bounds[0]) else False for k in range(len(p))])


def delta(g, p, V, h=1e-6):
    """Delta-method value and standard error of scalar function g(p)."""
    p = np.asarray(p, float)
    v = g(p)
    grad = np.array([(g(p + h * max(1, abs(p[k])) * np.eye(len(p))[k]) -
                      g(p - h * max(1, abs(p[k])) * np.eye(len(p))[k])) / (2 * h * max(1, abs(p[k])))
                     for k in range(len(p))])
    return float(v), float(np.sqrt(max(grad @ V @ grad, 0.0)))


class CCE:
    """Common correlated effects: for each country, project out a constant and the
    yearly cross-section averages in `avgs` (n x k), with country-specific loadings."""
    def __init__(self, groups, avgs):
        self.g = np.asarray(groups)
        H = np.column_stack([np.ones(len(self.g)), np.asarray(avgs, float)])
        self.blocks = []
        for gv in np.unique(self.g):
            idx = np.where(self.g == gv)[0]
            Hi = H[idx]
            self.blocks.append((idx, Hi, np.linalg.pinv(Hi)))

    def __call__(self, v):
        v = np.asarray(v, float)
        out = v.copy()
        for idx, Hi, Pi in self.blocks:
            out[idx] = v[idx] - Hi @ (Pi @ v[idx])
        return out


class Stacked:
    """Apply a separate transformation to each stacked equation block."""
    def __init__(self, ops, sizes):
        self.ops, self.cuts = ops, np.cumsum([0] + list(sizes))

    def __call__(self, v):
        return np.concatenate([op(v[a:b]) for op, a, b in zip(self.ops, self.cuts[:-1], self.cuts[1:])])
