#!/usr/bin/env python3
"""Two-region re-industrialisation and reduced-trade simulation for KI_EKC_v10.

Implements the manuscript's Section 6 equations in levels:
    R_tilde = sigma_t * sbar * n_N*y_N * max(0, 1 - A_N/A_S)
    b_t     = q_t * R_tilde
    R_t     = (1-q_t) * R_tilde
    s_N     = sbar - R/(n_N*y_N)
    s_S     = sbar + R/(n_S*y_S)
    P_i     = y_i*A_i*(h_c + Delta_h*s_i)
    E_G     = n_N*P_N + n_S*P_S
    M_{t+1} = (1-eta)*M_t + E_G,t

The scenario lowers relocation sensitivity sigma_t after t_R and gradually
raises q_t, the fraction of potential relocation that is reshored. It reports
regional per-capita emissions and world aggregate emissions separately.
All parameters are illustrative and are not empirical estimates.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def solve_many(y, nu, theta, g):
    theta, g = np.asarray(theta, float), np.asarray(g, float)
    r = g/(nu*theta)
    idx = np.argsort(r)
    th, gg, rr = theta[idx], g[idx], r[idx]
    active, c = 0, float(y)
    for k in range(len(rr)):
        c_new = (y + gg[:k+1].sum())/(1+nu*th[:k+1].sum())
        if c_new > rr[k]:
            active, c = k+1, float(c_new)
        else:
            break
    A = np.prod((c/rr[:active])**(-th[:active])) if active else 1.0
    return float(A)


def simulate(T=100, nN=1.0, nS=4.0, yN0=10.0, yS0=2.0,
             gyN=0.015, gyS=0.03, theta=(0.8,0.7), g=(4.0,8.0),
             nuN=1.0, nuS=0.5, sbar=0.3, hc=0.5, delta_h=1.0,
             sigma0=0.5, sigma1=0.15, t_R=40, q_max=0.5,
             lambda_q=0.08, eta=0.01):
    t = np.arange(T+1)
    yN = yN0*np.exp(gyN*t)
    yS = yS0*np.exp(gyS*t)
    A_N = np.array([solve_many(y, nuN, theta, g) for y in yN])
    A_S = np.array([solve_many(y, nuS, theta, g) for y in yS])
    gap = np.maximum(0.0, 1.0-A_N/A_S)

    sigma_t = np.where(t < t_R, sigma0, sigma1)
    dt = np.maximum(t-t_R, 0)
    q_t = np.where(t < t_R, 0.0, q_max*(1.0-np.exp(-lambda_q*dt)))
    R_potential = sigma_t*sbar*nN*yN*gap

    # Baseline trade: constant sigma0, no reshoring.
    R_base = sigma0*sbar*nN*yN*gap
    # Re-industrialisation: reduced relocation sensitivity and reshoring.
    b = q_t*R_potential
    R_re = np.maximum(0.0, R_potential-b)

    def outcome(R):
        sN = sbar - R/(nN*yN)
        sS = sbar + R/(nS*yS)
        PN = yN*A_N*(hc+delta_h*sN)
        PS = yS*A_S*(hc+delta_h*sS)
        EG = nN*PN+nS*PS
        return sN, sS, PN, PS, EG

    sN0,sS0,PN0,PS0,EG0 = outcome(R_base)
    sN1,sS1,PN1,PS1,EG1 = outcome(R_re)

    M0 = np.zeros(T+2); M1 = np.zeros(T+2)
    for j in range(T+1):
        M0[j+1]=(1-eta)*M0[j]+EG0[j]
        M1[j+1]=(1-eta)*M1[j]+EG1[j]

    # Conservation check: n_N*y_N*(sbar-s_N) = n_S*y_S*(s_S-sbar) = R.
    err0=max(np.max(np.abs(nN*yN*(sbar-sN0)-R_base)),
             np.max(np.abs(nS*yS*(sS0-sbar)-R_base)))
    err1=max(np.max(np.abs(nN*yN*(sbar-sN1)-R_re)),
             np.max(np.abs(nS*yS*(sS1-sbar)-R_re)))
    if max(err0,err1)>1e-8:
        raise RuntimeError("Dirty-output conservation check failed")

    return pd.DataFrame({
        "year":t,"y_N":yN,"y_S":yS,"A_N":A_N,"A_S":A_S,"abatement_gap":gap,
        "sigma_t":sigma_t,"q_t":q_t,"R_potential":R_potential,"reshored_b":b,
        "R_baseline":R_base,"R_reindustrialisation":R_re,
        "s_N_baseline":sN0,"s_S_baseline":sS0,"s_N_reindustrialisation":sN1,
        "s_S_reindustrialisation":sS1,"P_N_baseline":PN0,"P_S_baseline":PS0,
        "E_global_baseline":EG0,"P_N_reindustrialisation":PN1,
        "P_S_reindustrialisation":PS1,"E_global_reindustrialisation":EG1,
        "M_global_baseline":M0[1:],"M_global_reindustrialisation":M1[1:]
    })


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('ekc_reindustrialisation_results'))
    ap.add_argument('--horizon',type=int,default=100)
    ap.add_argument('--shock-year',type=int,default=40)
    ap.add_argument('--sigma-post',type=float,default=0.15)
    ap.add_argument('--reshoring-share',type=float,default=0.5)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    df=simulate(T=args.horizon,t_R=args.shock_year,sigma1=args.sigma_post,q_max=args.reshoring_share)
    df.to_csv(args.output/'reindustrialisation_paths.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    axs[0,0].plot(df.year,df.P_N_baseline,label='North baseline trade')
    axs[0,0].plot(df.year,df.P_N_reindustrialisation,'--',label='North re-industrialisation')
    axs[0,0].plot(df.year,df.P_S_baseline,label='South baseline trade')
    axs[0,0].plot(df.year,df.P_S_reindustrialisation,'--',label='South re-industrialisation')
    axs[0,0].set(title='Regional per-capita emissions',xlabel='Year',ylabel='Emissions per person'); axs[0,0].legend(fontsize=8)
    axs[0,1].plot(df.year,df.E_global_baseline,label='Baseline trade')
    axs[0,1].plot(df.year,df.E_global_reindustrialisation,'--',label='Re-industrialisation')
    axs[0,1].set(title='Global emissions flow (aggregate)',xlabel='Year',ylabel='Global emissions'); axs[0,1].legend()
    axs[1,0].plot(df.year,df.M_global_baseline,label='Baseline trade')
    axs[1,0].plot(df.year,df.M_global_reindustrialisation,'--',label='Re-industrialisation')
    axs[1,0].set(title='Global pollution stock',xlabel='Year',ylabel='Stock'); axs[1,0].legend()
    axs[1,1].plot(df.year,df.s_N_baseline,label='North dirty share: baseline')
    axs[1,1].plot(df.year,df.s_N_reindustrialisation,'--',label='North dirty share: reshoring')
    axs[1,1].plot(df.year,df.s_S_baseline,label='South dirty share: baseline')
    axs[1,1].plot(df.year,df.s_S_reindustrialisation,'--',label='South dirty share: reshoring')
    axs[1,1].axvline(args.shock_year,color='grey',linestyle=':')
    axs[1,1].set(title='Dirty-sector shares',xlabel='Year',ylabel='Share'); axs[1,1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.output/'reindustrialisation_paths.png',dpi=180); plt.close(fig)
    peakN_base=int(df.P_N_baseline.idxmax()); peakN_re=int(df.P_N_reindustrialisation.idxmax())
    print(f"North peak year: baseline {df.year.iloc[peakN_base]}, reindustrialisation {df.year.iloc[peakN_re]}")
    print(f"Global emissions difference at terminal year: {100*(df.E_global_reindustrialisation.iloc[-1]/df.E_global_baseline.iloc[-1]-1):.2f}%")
    print(f"Cumulative global emissions difference: {100*(df.E_global_reindustrialisation.sum()/df.E_global_baseline.sum()-1):.2f}%")
    print(f"Final reshored dirty output: {df.reshored_b.iloc[-1]:.4f}; final effective relocation: {df.R_reindustrialisation.iloc[-1]:.4f}")
    print(f"Wrote {args.output.resolve()}")

if __name__=='__main__':
    main()
