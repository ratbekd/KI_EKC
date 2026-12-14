"""Compact two-step system GMM (Blundell and Bond 1998) with collapsed instruments.

y_it = rho*y_i,t-1 + beta*x_it + time effects + eta_i + e_it, with x endogenous.
Difference equations use y and x lagged 2..L (collapsed); level equations use
Delta y_t-1 and Delta x_t-1 (collapsed); time dummies enter both as their own
instruments. Standard errors: one-step robust (clustered); Hansen J from two-step;
Arellano-Bond AR(1)/AR(2) on one-step differenced residuals.
"""
import numpy as np
import pandas as pd
from scipy import stats


def sysgmm(df, y, x, id_col="iso_code", t_col="per", L=4):
    df = df.sort_values([id_col, t_col])
    periods = sorted(df[t_col].unique())
    T = len(periods)
    pidx = {p: k for k, p in enumerate(periods)}
    blocks = []
    for _, g in df.groupby(id_col):
        Y = np.full(T, np.nan); X = np.full(T, np.nan)
        k = g[t_col].map(pidx).values
        Y[k] = g[y].values; X[k] = g[x].values
        blocks.append((Y, X))
    nlag = L - 1
    nz_d = 2 * nlag            # collapsed lags 2..L of y and x
    nz_l = 2                   # Delta y_{t-1}, Delta x_{t-1}
    ntd = T - 2                # time dummies for t = 2..T-1 (one omitted)
    Zs, Xs, Ys, ids, eqs = [], [], [], [], []
    for i, (Y, X) in enumerate(blocks):
        for t in range(2, T):
            # difference equation at t
            if np.isfinite([Y[t], Y[t-1], Y[t-2], X[t], X[t-1]]).all():
                z = np.zeros(nz_d + nz_l + ntd)
                for l in range(2, L + 1):
                    if t - l >= 0 and np.isfinite(Y[t - l]):
                        z[l - 2] = Y[t - l]
                    if t - l >= 0 and np.isfinite(X[t - l]):
                        z[nlag + l - 2] = X[t - l]
                td = np.zeros(ntd); td[t - 2] = 1; td_prev = np.zeros(ntd)
                if t - 3 >= 0: td_prev[t - 3] = 1
                dtd = td - td_prev
                z[nz_d + nz_l:] = dtd
                Zs.append(z); Xs.append(np.r_[Y[t-1] - Y[t-2], X[t] - X[t-1], dtd])
                Ys.append(Y[t] - Y[t-1]); ids.append(i); eqs.append(0)
            # level equation at t
            if np.isfinite([Y[t], Y[t-1], Y[t-2], X[t], X[t-1]]).all():
                z = np.zeros(nz_d + nz_l + ntd)
                z[nz_d] = Y[t-1] - Y[t-2]
                z[nz_d + 1] = X[t-1] - X[t-2] if np.isfinite(X[t-2]) else 0.0
                td = np.zeros(ntd); td[t - 2] = 1
                z[nz_d + nz_l:] = td
                Zs.append(z); Xs.append(np.r_[Y[t-1], X[t], td])
                Ys.append(Y[t]); ids.append(i); eqs.append(1)
    Z, Xm, Yv, ids, eqs = map(np.asarray, (Zs, Xs, Ys, ids, eqs))
    # add a constant to level equations (instrumented by itself)
    c = (eqs == 1).astype(float)
    Z = np.column_stack([Z, c]); Xm = np.column_stack([Xm, c])
    G = ids.max() + 1

    def est(Wt):
        A = Xm.T @ Z @ Wt @ Z.T @ Xm
        b = np.linalg.solve(A, Xm.T @ Z @ Wt @ Z.T @ Yv)
        return b, A

    W1 = np.linalg.pinv(Z.T @ Z)
    b1, A1 = est(W1)
    e1 = Yv - Xm @ b1
    S = np.zeros((G, Z.shape[1]))
    for k in range(Z.shape[1]):
        S[:, k] = np.bincount(ids, Z[:, k] * e1, G)
    Omega = S.T @ S
    Ai = np.linalg.pinv(A1)
    V1 = Ai @ (Xm.T @ Z @ W1 @ Omega @ W1 @ Z.T @ Xm) @ Ai
    W2 = np.linalg.pinv(Omega)
    b2, _ = est(W2)
    e2 = Yv - Xm @ b2
    g = np.zeros(Z.shape[1])
    S2 = np.zeros((G, Z.shape[1]))
    for k in range(Z.shape[1]):
        S2[:, k] = np.bincount(ids, Z[:, k] * e2, G)
    gbar = S2.sum(0)
    J = float(gbar @ np.linalg.pinv(S2.T @ S2) @ gbar)
    dfJ = Z.shape[1] - Xm.shape[1]
    # AR tests on differenced residuals (one step)
    def ar(m):
        num, den = 0.0, 0.0
        r = pd.DataFrame({"i": ids[eqs == 0], "e": e1[eqs == 0]})
        for _, gg in r.groupby("i"):
            v = gg.e.values
            if len(v) > m:
                s_ = float(v[m:] @ v[:-m]); num += s_; den += s_ ** 2
        z = num / np.sqrt(den) if den > 0 else np.nan
        return z, 2 * (1 - stats.norm.cdf(abs(z)))
    se = np.sqrt(np.diag(V1))
    return dict(rho=(b1[0], se[0]), beta=(b1[1], se[1]), rho2=b2[0], beta2=b2[1],
                long_run=b1[1] / (1 - b1[0]), hansen=(J, dfJ, 1 - stats.chi2.cdf(J, dfJ)),
                ar1=ar(1), ar2=ar(2), n_obs=int((eqs == 0).sum()), n_groups=int(G),
                n_instr=int(Z.shape[1]))
