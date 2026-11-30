"""Deterministic checks of the risk-adjusted acquisition score on real source data."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
import evaluate_memgallery_anchored_acquisition as mod


def main():
    p=argparse.ArgumentParser();p.add_argument('--audit-zip',type=Path,required=True);p.add_argument('--prepared-zip',type=Path,required=True);a=p.parse_args()
    bank=mod.base.load(a);fold,target=next(iter(bank.items()));source={e:v for e,v in bank.items() if e!=fold}
    X,y,keys,groups,m,C,mix=mod.prev.design(source);objs=mod.objectives(source,mix,len(m));noise=mod.prev.NOISE**2
    for i in [0,len(X)//2,len(X)-1]:
        x=X[i];v=C@x;den=x@v+noise;Cp=C-np.outer(v,v)/den
        def value(mm,CC):
            return sum(w*np.maximum.accumulate(D@mm-np.sqrt(np.maximum(np.einsum('ij,ij->i',D@CC,D),0.)))[ends].sum() for D,ends,w in objs)
        exact=sum(w*value(m+v/np.sqrt(den)*z,Cp) for z,w in zip(mod.prev.NODES,mod.prev.WEIGHTS))-value(m,C)
        fast=mod.kg(m,C,x[None,:],noise,objs)[0]
        assert abs(fast-max(exact,0.))<1e-12,(fast,exact)
    print('Vectorized KG matches direct 9-node posterior recomputation for three real candidates.')
    altered=deepcopy(target)
    for rs in altered['reward'].values():
        for r in rs:r['score']=1-r['score'];r['kind']='other' if r['kind']=='VS' else 'VS'
    for method in mod.NEW:
        _,t1,m1,C1=mod.new(method,source,target,fold);_,t2,m2,C2=mod.new(method,source,altered,fold)
        assert t1==t2 and np.array_equal(m1,m2) and np.array_equal(C1,C2)
        print(method,': target reward/kind perturbation leaves complete acquisition trace and posterior unchanged.')
    for k in mod.KAPPAS:
        r=mod.evaluate(m,C,target,mix,k);assert r['overrides']==0 and abs(r['gain'])<1e-12
    print('Zero-label fallback, all three gates: passed.')
if __name__=='__main__':main()
