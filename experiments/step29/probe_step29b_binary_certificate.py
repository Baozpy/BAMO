"""Synthetic-only research probe: binary reward completion certificate.
Does not read BAMO experiment data, change the core, or invoke a model.
Run: python probe_step29b_binary_certificate.py --continuous /path/to/reference_certificate.py
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np


def binary_certificate(lower, upper, p, rho, reference):
    L,U,p = (np.asarray(x,dtype=float) for x in (lower,upper,p))
    if (L.ndim!=2 or min(L.shape)<1 or U.shape!=L.shape or p.shape!=(L.shape[1],)
        or not np.isin(L,[0,1]).all() or not np.isin(U,[0,1]).all() or np.any(L>U)
        or not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1e-12
        or not 0<=rho<=1 or not 0<=reference<len(L)):
        raise ValueError('invalid binary reward box')
    b=reference; n,q=L.shape; p=p/p.sum(); alpha=1-rho
    if n==1: return np.zeros(1)
    project=lambda x: alpha*(x@p)[:,None]+rho*x
    A=L-U[b]; H=U-U[b]
    witness=project(A).max(axis=1); witness[b]=0.
    top=int(witness.argmax()); kb=float(witness[top]); w=witness.copy(); w[top]=-np.inf
    K=np.full(n,kb); K[top]=max(0.,float(w.max()))
    corr=np.full((n,q),-np.inf)
    for t in (-1.,0.,1.):
        feasible=A.max(axis=1)<=t
        d=np.minimum(H,t)
        proj=project(d)
        denominator=np.maximum(K,proj.max(axis=1))
        corr=np.maximum(corr,np.where(feasible[:,None],proj-denominator[:,None],-np.inf))
    corr[b]=-kb
    bestid=corr.argmax(axis=0); best=corr.max(axis=0)
    second=np.where(np.arange(n)[:,None]==bestid[None,:],-np.inf,corr).max(axis=0)
    chosen=np.where(np.arange(n)[:,None]==bestid[None,:],second,best)
    out=np.maximum(-kb,(project(U[b]-L)+chosen).max(axis=1));out[b]=0.
    return out


def exhaustive(lower,upper,p,rho,b):
    L,U=np.array(lower),np.array(upper)
    unknown=np.argwhere(L!=U)
    completions=np.array(list(itertools.product([0.,1.],repeat=len(unknown))))
    R=np.repeat(L[None,:,:],len(completions),axis=0).astype(float)
    if len(unknown): R[:,unknown[:,0],unknown[:,1]]=completions
    W=(1-rho)*np.asarray(p)[None,:]+rho*np.eye(L.shape[1])
    utility=R@W.T
    regret=(utility.max(axis=1,keepdims=True)-utility).max(axis=2)
    return (regret-regret[:,b,None]).max(axis=0), len(R)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--continuous',type=Path);ap.add_argument('--output',type=Path)
    args=ap.parse_args(); continuous=None; digest=None
    if args.continuous:
        digest=hashlib.sha256(args.continuous.read_bytes()).hexdigest()
        if digest!='f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4':raise ValueError('unexpected continuous solver hash')
        spec=importlib.util.spec_from_file_location('continuous_pinned',args.continuous)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);continuous=mod.reference_relative_certificate
    rng=np.random.default_rng(20261208); cases=checks=completions=0; maxerr=maxviolation=maxgap=0.; strict_gaps=positive_gaps=0; example=None; strict_example=None
    for rho in (0.,.25,.5,.75,1.):
        for n,q in ((1,1),(2,2),(3,3),(4,4)):
            for k in range(30):
                x=rng.integers(0,3,size=(n,q)); L=(x==2).astype(float);U=(x!=0).astype(float)
                if k%10==0:L=U.copy()
                if k%10==1:L[:]=0;U[:]=1
                if k%3==0:p=np.ones(q)/q
                elif k%3==1:p=rng.random(q);p/=p.sum()
                else:p=np.eye(q)[k%q]
                # Restrict enumeration cost, without changing any actual experiment.
                u=np.argwhere(L!=U)
                if len(u)>12:
                    for i,j in u[12:]:U[i,j]=L[i,j]
                cases+=1
                for b in range(n):
                    got=binary_certificate(L,U,p,rho,b); exact,m=exhaustive(L,U,p,rho,b); completions+=m;checks+=n
                    err=float(np.max(np.abs(got-exact)));maxerr=max(maxerr,err)
                    if err>1e-10:raise AssertionError((L,U,p,rho,b,got,exact))
                    if continuous:
                        box=continuous(L,U,p,rho,b);gap=box-exact;maxviolation=max(maxviolation,float(np.max(-gap)));maxgap=max(maxgap,float(gap.max()))
                        if np.min(gap)<-1e-8:raise AssertionError('continuous box violated inclusion')
                        positive_gaps+=int(np.sum(gap>1e-8)); strict=(box>=-1e-8)&(exact<-1e-8);strict_gaps+=int(strict.sum())
                        if np.any(gap>1e-8) and example is None:example=dict(L=L.tolist(),U=U.tolist(),p=p.tolist(),rho=rho,b=b,continuous=box.tolist(),binary=exact.tolist())
                        if np.any(strict) and strict_example is None:strict_example=dict(L=L.tolist(),U=U.tolist(),p=p.tolist(),rho=rho,b=b,continuous=box.tolist(),binary=exact.tolist())
    # Fixed transparent example from separate synthetic exploration.
    L=np.array([[0,0,1],[1,0,0],[0,0,1]],float);U=L.copy();U[2,:]=1;p=np.ones(3)/3
    fixed=binary_certificate(L,U,p,.5,0); exact,m=exhaustive(L,U,p,.5,0);assert np.allclose(fixed,exact)
    report=dict(status='synthetic_binary_certificate_probe_passed',seed=20261208,matrices=cases,candidate_reference_checks=checks,enumerated_completions_across_references=completions,max_absolute_exhaustive_error=maxerr,continuous_solver_sha256=digest,continuous_inclusion_max_violation=maxviolation if continuous else None,max_continuous_minus_binary_gap=maxgap if continuous else None,positive_gap_candidate_reference_checks=positive_gaps if continuous else None,strict_gate_gap_checks=strict_gaps if continuous else None,first_gap_example=example,first_strict_gap_example=strict_example,fixed_example=dict(L=L.tolist(),U=U.tolist(),p=p.tolist(),rho=.5,b=0,binary=fixed.tolist(),continuous=continuous(L,U,p,.5,0).tolist() if continuous else None),model_calls=0,experiment_data_used=False,scope='Synthetic numerical test only; independent binary completions and deterministic binary cell outcomes required. No claim of statistical or downstream safety, novelty priority, or empirical gain.')
    # Same nominal weights and rho as Step 28; synthetic, not a held-out episode.
    L=np.array([[0,0,1,1,0],[0,0,1,0,0],[0,0,0,1,1],[0,1,0,1,1]],float)
    U=np.array([[1,1,1,1,1],[0,0,1,1,0],[0,0,1,1,1],[1,1,0,1,1]],float)
    p=np.ones(5)/5; b=1
    exact,m=exhaustive(L,U,p,.5,b); got=binary_certificate(L,U,p,.5,b)
    assert np.allclose(exact,got) and abs(got[3]+.1)<1e-10
    box=continuous(L,U,p,.5,b) if continuous else None
    if box is not None:assert abs(box[3]-.025)<1e-10
    report['uniform_rho_half_strict_gate_example']=dict(L=L.tolist(),U=U.tolist(),p=p.tolist(),rho=.5,b=b,proposal=3,binary=got.tolist(),exhaustive=exact.tolist(),continuous=box.tolist() if box is not None else None,completions=m)
    s=json.dumps(report,indent=2); print(s)
    if args.output:args.output.write_text(s+'\n')

if __name__=='__main__':main()
