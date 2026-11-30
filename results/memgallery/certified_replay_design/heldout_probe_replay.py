#!/usr/bin/env python3
"""Leave-one-query-out proxy replay on development data only.

Each benchmark query is held out in turn. Its entire payoff column is excluded
from acquisition and allocation choice. Other benchmark queries are proxy probes,
not history-generated deployment probes. This is not an independent test.
"""
import argparse
from pathlib import Path
import math
import numpy as np
import evaluate_bamo_certified_replay as core

FRACTIONS=(0., .25, .5, .75, 1.)
METHODS=('random_cell','balanced_cell','shared_budget_witness')
SEEDS=tuple(range(4100,4110))


def one(ep, held, method, seed):
    R=ep['R']; support=np.delete(R,held,axis=1); target=R[:,held]
    L,H=np.zeros_like(support),np.ones_like(support)
    n,q=support.shape; rng=np.random.default_rng(seed)
    order=[np.unravel_index(k,support.shape) for k in rng.permutation(support.size)]
    qr=[rng.permutation(q) for _ in range(n)]
    balanced=[(i,qr[i][j]) for j in range(q) for i in rng.permutation(n)]
    support_C,_=core.contrast(support,support,core.RHO)
    observed=0; rows=[]
    for frac in FRACTIONS:
        k=min(support.size,math.ceil(frac*support.size-core.EPS))
        while observed<k:
            if method=='random_cell': i,j=order[observed]
            elif method=='balanced_cell': i,j=balanced[observed]
            else: i,j=core.select(L,H,ep['domain'],core.RHO,method)
            core.check(H[i,j]>L[i,j]+core.EPS,'Duplicate observation')
            y=float(support[i,j]); L[i,j]=H[i,j]=y; observed+=1
        states,*_=core.state(L,H,ep['domain'],core.RHO)
        terms=[]
        for b,f,w,base,a,U,V,u,l in states:
            held_regret=float(target[f].max()-target[a]); baseline_regret=float(target[f].max()-target[base])
            opt=float(support_C[np.ix_(f,f)].max(axis=1).min())
            actual=float(support_C[a,f].max()); gap=max(0.,U-V)
            core.check(actual<=U+core.EPS and actual-opt<=gap+core.EPS,'Proxy certificate failed')
            # Target-only metrics are calculated after the support-only choice.
            terms.append(dict(w=w,gap=gap,proxy_regret=actual,heldout_regret=held_regret,
                              baseline_regret=baseline_regret,nominal=float(support.mean(axis=1)[f].max()-support.mean(axis=1)[a]),
                              support_cert_below_target=float(held_regret>U+core.EPS)))
        row=dict(split=ep['split'],episode=ep['episode'],scenario=ep['scenario'],heldout_index=held,
                 method=method,seed=seed,fraction=frac,observed=observed,available=support.size)
        for key in ('gap','proxy_regret','heldout_regret','baseline_regret','nominal','support_cert_below_target'):
            row[key]=sum(x['w']*x[key] for x in terms)
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--train-audit',type=Path,required=True); p.add_argument('--validation-audit',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    core.check(not a.output.exists(),'Refusing to overwrite existing output directory')
    episodes=core.load('train',a.train_audit)+core.load('validation',a.validation_audit)
    rows=[]
    for ep in episodes:
        for held in range(ep['R'].shape[1]):
            for method in METHODS:
                for seed in SEEDS if method!='shared_budget_witness' else SEEDS[:1]:
                    rows+=one(ep,held,method,seed)
        print(ep['episode'],'complete',flush=True)
    a.output.mkdir(parents=True)
    core.writecsv(a.output/'heldout_replay.csv',rows)
    summary=core.aggregate(rows,('split','method','fraction'),('gap','proxy_regret','heldout_regret','baseline_regret','nominal','support_cert_below_target'))
    core.writecsv(a.output/'heldout_summary.csv',summary)
    for r in summary:
        if r['fraction'] in (.5,.75,1.): print(r)


if __name__=='__main__': main()
