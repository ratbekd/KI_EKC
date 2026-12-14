"""Shared instrument-variable tools (v14.2).

fe_iv     2SLS with absorbed country (and optionally year) effects, country-clustered
          standard errors, cluster-robust first-stage F, and Hansen J when the model is
          over-identified.
gravity   the shift-share income instrument of v14.1 (partners' income with
          GDP_1970 / distance weights, scaled by the pre-sample export share).
"""
import os
import numpy as np
import pandas as pd

from ekc_nls import Within


def _clustered(X, e, cl):
    _, ci = np.unique(cl, return_inverse=True)
    G = ci.max() + 1
    S = np.column_stack([np.bincount(ci, X[:, k] * e, G) for k in range(X.shape[1])])
    return S, G


def fe_iv(s, ycol, endog, exog, instr, two_way=False):
    W = Within(s.iso_code, s.year) if two_way else Within(s.iso_code)
    cl = s.iso_code.values
    y = W(s[ycol].values)
    X = W(s[[endog] + exog].values.astype(float))
    Zm = W(s[instr + exog].values.astype(float))
    PZ = Zm @ np.linalg.pinv(Zm.T @ Zm) @ Zm.T @ X
    b = np.linalg.lstsq(PZ, y, rcond=None)[0]
    e = y - X @ b
    S, G = _clustered(PZ, e, cl)
    A = np.linalg.pinv(PZ.T @ PZ)
    V = A @ (S.T @ S) @ A * G / (G - 1)
    bo = np.linalg.lstsq(X, y, rcond=None)[0]
    eo = y - X @ bo
    So, _ = _clustered(X, eo, cl)
    Ao = np.linalg.pinv(X.T @ X)
    Vo = Ao @ (So.T @ So) @ Ao * G / (G - 1)
    # first stage
    x1 = X[:, 0]
    pf = np.linalg.lstsq(Zm, x1, rcond=None)[0]
    u = x1 - Zm @ pf
    Sf, _ = _clustered(Zm, u, cl)
    Af = np.linalg.pinv(Zm.T @ Zm)
    Vf = Af @ (Sf.T @ Sf) @ Af * G / (G - 1)
    k = len(instr)
    bf, Vff = pf[:k], Vf[:k, :k]
    out = dict(iv=(float(b[0]), float(np.sqrt(V[0, 0]))), ols=(float(bo[0]), float(np.sqrt(Vo[0, 0]))),
               first=[(float(bf[q]), float(np.sqrt(Vff[q, q]))) for q in range(k)],
               F=float(bf @ np.linalg.solve(Vff, bf) / k), n=int(len(s)), countries=int(s.iso_code.nunique()))
    if k > 1:      # Hansen J, cluster-robust weight
        Sz, _ = _clustered(Zm, e, cl)
        g = Sz.sum(0)
        J = float(g @ np.linalg.pinv(Sz.T @ Sz) @ g)
        from scipy.stats import chi2
        out["hansen_J"] = (J, float(chi2.sf(J, k - 1)))
    return out


def partners(data_dir):
    """Balanced partner panel (complete income data 1965-2022), coordinates and PWT export share."""
    import pycountry
    raw = pd.read_csv(os.path.join(data_dir, "owid-co2-data.csv"))
    raw = raw[raw.iso_code.notna() & ~raw.iso_code.astype(str).str.startswith("OWID")]
    raw = raw[(raw.year >= 1965) & (raw.year <= 2022)].dropna(subset=["gdp", "population"])
    full = raw.groupby("iso_code").year.count()
    pr = raw[raw.iso_code.isin(full[full == 58].index)].copy()
    pr["lny"] = np.log(pr.gdp / pr.population / 1000)
    LY = pr.pivot(index="year", columns="iso_code", values="lny")
    gdp70 = pr[pr.year == 1970].set_index("iso_code").gdp
    cc = pd.read_csv(os.path.join(data_dir, "countries.csv"), keep_default_na=False)
    cc["iso3"] = cc.country.map(lambda a: getattr(pycountry.countries.get(alpha_2=a), "alpha_3", None))
    cc = cc[(cc.latitude != "") & cc.iso3.notna()].set_index("iso3")[["latitude", "longitude"]].astype(float)
    pwt = pd.read_csv(os.path.join(data_dir, "pwt1001.csv")).dropna(subset=["csh_x"]).sort_values("year")
    xsh = pwt[pwt.year >= 1960].groupby("isocode").head(10).groupby("isocode").csh_x.mean()
    Jc = [j for j in LY.columns if j in cc.index and j in gdp70.index]
    return dict(LY=LY, gdp70=gdp70, cc=cc, xsh=xsh, Jc=Jc)


def _dist(cc, i, Jc):
    R = np.radians(cc.loc[Jc].values)
    la, lo = np.radians(cc.loc[i].values)
    h = np.sin((R[:, 0] - la) / 2) ** 2 + np.cos(la) * np.cos(R[:, 0]) * np.sin((R[:, 1] - lo) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def shift_share(d, P, weights, name, min_km=0.0):
    """z_it = xsh_i * sum_j w_ij ln y_jt over partners j != i at least min_km away.
    weights(i, Jc) returns a weight vector over Jc (None if unavailable)."""
    LY, cc, xsh, Jc = P["LY"], P["cc"], P["xsh"], np.array(P["Jc"])
    rows = []
    for i in d.iso_code.unique():
        if i not in cc.index or i not in xsh.index:
            continue
        w = weights(i, Jc)
        if w is None:
            continue
        keep = (Jc != i) & (_dist(cc, i, Jc) >= max(min_km, 1.0)) & (w > 0)
        if not keep.any():
            continue
        w = w[keep] / w[keep].sum()
        rows.append(pd.DataFrame({"iso_code": i, "year": LY.index, name: xsh[i] * (LY.loc[:, Jc[keep]].values @ w)}))
    return pd.concat(rows)


def gravity_weights(P):
    cc, g = P["cc"], P["gdp70"]
    return lambda i, Jc: g[Jc].values / np.maximum(_dist(cc, i, Jc), 1.0)


def imts_weights(path, y0=1965, y1=1974):
    """Actual pre-sample export weights: mean exports i->j over y0-y1 (reporter data;
    partner-reported imports / 1.1 where the exporter did not report).  If a country
    has no trade data in the window, its first ten years with data are used."""
    t = pd.read_csv(path)
    t = t[t.par.str.fullmatch(r"[A-Z]{3}") & t.rep.str.fullmatch(r"[A-Z]{3}")]
    x = t[t.flow == "X"][["rep", "par", "year", "value"]]
    m = t[t.flow == "M"].rename(columns={"rep": "par", "par": "rep"})[["rep", "par", "year", "value"]]
    m = m.assign(value=m.value / 1.1)
    xm = x.merge(m, on=["rep", "par", "year"], how="outer", suffixes=("_x", "_m"))
    xm["v"] = xm.value_x.fillna(xm.value_m)
    first = xm.groupby("rep").year.min()
    xm["y0"] = xm.rep.map(first.clip(lower=y0))
    win = xm[(xm.year >= xm.y0) & (xm.year <= xm.y0 + (y1 - y0))]
    W = win.groupby(["rep", "par"]).v.sum().unstack(fill_value=0.0)
    meta = {"window_start": first.clip(lower=y0).to_dict(),
            "mirror_share": float(win.value_x.isna().mean())}

    def f(i, Jc):
        if i not in W.index:
            return None
        return W.loc[i].reindex(Jc).fillna(0.0).values
    return f, meta
