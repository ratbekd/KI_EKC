import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import ekc_estimation as est

def fit(d, p0=None, max_nfev=350):
    y=d.y.to_numpy(); t=d.t.to_numpy(); oe=d.ln_EI.to_numpy(); oc=d.ln_CI.to_numpy(); g=d.country_id.to_numpy(int)
    n=int(g.max())+1
    def fun(p):
        te,tc,ge,gc,ae,ac=p
        z=np.log(y+ge*np.exp(-ae*t)+gc*np.exp(-ac*t))
        return np.r_[est.demean(oe+te*(ae*t+z),g,n),est.demean(oc+tc*(ac*t+z),g,n)]
    lb=np.array([.005,.001,.0001,.0001,0,0]); ub=np.array([5,5,5000,5000,.25,.25])
    p0=np.array([1,.05,80,15,.005,.09]) if p0 is None else p0
    res=least_squares(fun,np.clip(p0,lb+1e-8,ub-1e-8),bounds=(lb,ub),x_scale='jac',max_nfev=max_nfev,ftol=1e-8,xtol=1e-8,gtol=1e-7)
    return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default=str(Path(__file__).resolve().parents[1]/'data/owid-co2-data.csv')); ap.add_argument('--output',default=str(Path(__file__).resolve().parents[1]/'results/bootstrap')); ap.add_argument('--draws',type=int,default=199); ap.add_argument('--seed',type=int,default=20261128)
    args=ap.parse_args(); out=Path(args.output); out.mkdir(exist_ok=True,parents=True)
    d=est.prepare_data(Path(args.data)); gy=est.mean_income_growth(d); baseline=fit(d,max_nfev=1500)
    print('BASELINE',baseline.x,baseline.success,'gy',gy,flush=True)
    blocks=[g.copy() for _,g in d.groupby('country_id',sort=True)]; rng=np.random.default_rng(args.seed)
    rows=[]
    for b in range(args.draws):
        ids=rng.integers(0,len(blocks),len(blocks))
        dd=pd.concat([blocks[i].assign(country_id=k) for k,i in enumerate(ids)],ignore_index=True)
        r=fit(dd,baseline.x)
        p=r.x; margin=(p[0]*(gy+p[4])+p[1]*(gy+p[5])-gy)
        threshold=est.activity_threshold(p,gy,2022)
        rows.append(dict(draw=b+1,theta_E=p[0],theta_C=p[1],gE0=p[2],gC0=p[3],gamma_E=p[4],gamma_C=p[5],margin=margin,threshold=threshold,positive_threshold=np.isfinite(threshold) and threshold>0,converged=r.success,at_bound=any(np.isclose(p,[.005,.001,.0001,.0001,0,0],atol=1e-6)) or any(np.isclose(p,[5,5,5000,5000,.25,.25],atol=1e-6))))
        if (b+1)%25==0:
            print('completed',b+1,flush=True)
            pd.DataFrame(rows).to_csv(out/'draws.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(out/'draws.csv',index=False)
    valid=df.loc[df.positive_threshold,'threshold']
    summ=dict(draws=len(df),converged=int(df.converged.sum()),bound_draws=int(df.at_bound.sum()),margin_baseline=float(baseline.x[0]*(gy+baseline.x[4])+baseline.x[1]*(gy+baseline.x[5])-gy),threshold_baseline=float(est.activity_threshold(baseline.x,gy,2022)),margin_ci=df.margin.quantile([.025,.975]).tolist(),margin_positive_share=float((df.margin>0).mean()),finite_positive_threshold_share=float(df.positive_threshold.mean()),threshold_conditional_ci=valid.quantile([.025,.975]).tolist() if len(valid)>0 else None,parameters=baseline.x.tolist(),mean_income_growth=gy)
    (out/'summary.json').write_text(json.dumps(summ,indent=2));print(json.dumps(summ,indent=2),flush=True)
if __name__=='__main__':main()
