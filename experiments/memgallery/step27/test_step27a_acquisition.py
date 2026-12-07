"""Step 27A.3 deterministic tests. No dataset, API, or evaluation access."""
from __future__ import annotations
import itertools
import json
import time
import numpy as np
from bamo.policies.counterfactual_acquisition import (
    BudgetPair, reference_directed_acquisition, MARGIN, TIE,
)
from bamo.policies.reference_certificate import reference_relative_certificate, reference_gate
from bamo.policies.utility_proposal import propose, anchor_predictions, singleton_anchor_bounds


def require(ok,message):
    if not ok: raise AssertionError(message)


def dense(L,U,p,rho,pairs,unknown,prior,cost,margin=MARGIN):
    """Exhaustive uncompressed comparison, independent of grouping/cache."""
    active=[]; J=0.; cw=rw=0.
    for spec in pairs:
        f=np.asarray(spec.feasible);w=spec.weight
        if not w: continue
        if spec.proposal==spec.reference:rw+=w;continue
        a=int(np.flatnonzero(f==spec.proposal)[0]);b=int(np.flatnonzero(f==spec.reference)[0])
        d=reference_relative_certificate(L[f],U[f],p,rho,b)[a]
        if d<=-margin:cw+=w;continue
        h=max(0.,d+margin);J+=w*h;active.append((f,a,b,w,h))
    gain=np.full_like(L,np.nan);cert=np.full_like(L,np.nan)
    for i,j in np.argwhere(unknown):
        g=c=0.;valid=False
        for f,a,b,w,h in active:
            if i not in f:continue
            valid=True;pos=int(np.flatnonzero(f==i)[0]);v=[];cc=[]
            for y in (0.,.5,1.,prior[i,j]):
                l=L[f].copy();u=U[f].copy();l[pos,j]=u[pos,j]=y
                d=reference_relative_certificate(l,u,p,rho,b)[a]
                v.append(max(0.,d+margin));cc.append(float(d<=-margin))
            mass=np.array([1/6,1/6,1/6,.5]);g+=w*max(0.,h-mass@v);c+=w*(mass@cc)
        if valid:gain[i,j]=g;cert[i,j]=c
    if np.isfinite(gain).any():
        score=gain/cost;tied=np.isfinite(gain)&(score>=np.nanmax(score)-TIE)
        secondary=cert/cost;tied &= secondary>=secondary[tied].max()-TIE
        cell=tuple(map(int,np.argwhere(tied)[0]))
    else:cell=None
    return cell,gain,cert,J,cw,rw


def run():
    rng=np.random.default_rng(20261205);cases=checks=0;err=0.;gain_error=0.;cache_hits=0
    for rho,n,q,mode in itertools.product((0.,.25,.5,1.),(2,5,9,16),(1,3),('unknown','duplicate','mixed')):
        L=np.zeros((n,q));U=np.ones_like(L);unknown=np.ones_like(L,dtype=bool)
        if mode=='duplicate':
            # Keep large repeated classes as well as an attempted full box.
            if n>2: L[1:3,0]=U[1:3,0]=.5;unknown[1:3,0]=False
            unknown[-1,-1]=False
        if mode=='mixed':
            m=rng.random(L.shape)<.4;L[m]=U[m]=rng.choice([0.,.25,.5,.75,1.],size=m.sum());unknown[m]=False
            L[0,0]=.2;U[0,0]=.8;unknown[0,0]=False
        p=rng.random(q);p/=p.sum()
        if mode=='duplicate':p=np.eye(q)[0]
        P=rng.choice([0.,.25,.5,.75,1.],size=L.shape)
        if mode=='mixed':P=rng.random(L.shape)
        cost=rng.choice([1.,2.,3.],size=L.shape)
        # Multiple budgets, distinct fixed pairs, and nonprefix feasible sets.
        f=rng.permutation(n);k=max(2,n//2)
        pairs=[BudgetPair(f[:k],int(f[0]),int(f[1]),.3),
               BudgetPair(f,int(f[-1]),int(f[0]),.6),BudgetPair(f[:1],int(f[0]),int(f[0]),.1)]
        if mode=='unknown':pairs[0]=BudgetPair(f[:k],int(f[0]),int(f[1]),.3)
        l0=L.copy();u0=U.copy();mask0=unknown.copy();pr0=P.copy()
        ref=dense(L,U,p,rho,pairs,unknown,P,cost)
        for cache_size in (1,4096):
            out=reference_directed_acquisition(L,U,p,rho,pairs,unknown,P,acquisition_cost=cost,cache_size=cache_size)
            require(out.cell==ref[0],f'Winner mismatch: {rho,n,q,mode,cache_size,out.cell,ref[0]}')
            require(np.array_equal(np.isnan(out.reduction),np.isnan(ref[1])),'Eligibility mismatch')
            m=np.isfinite(ref[1]);checks+=int(m.sum())
            if m.any():
                err=max(err,float(np.max(abs(out.reduction[m]-ref[1][m]))))
                gain_error=max(gain_error,float(np.max(abs(out.certification_gain[m]-ref[2][m]))))
                require(np.allclose(out.reduction[m],ref[1][m],rtol=0,atol=1e-10),'Gain mismatch')
                require(np.allclose(out.certification_gain[m],ref[2][m],rtol=0,atol=1e-10),'Certification gain mismatch')
                require(abs(out.expected_next_objective-(ref[3]-ref[1][out.cell]))<1e-10,'Remaining objective mismatch')
            require(abs(out.current_objective-ref[3])<1e-10 and abs(out.certified_weight-ref[4])<1e-10 and abs(out.reference_weight-ref[5])<1e-10,'Current state mismatch')
            require(np.array_equal(L,l0) and np.array_equal(U,u0) and np.array_equal(unknown,mask0) and np.array_equal(P,pr0),'Evidence or prior modified')
            cases+=1;cache_hits+=out.stats.get('cache_hits',0)
    # Strict improvement case: candidate reward known 1, reference unknown.
    L=np.array([[1.],[0.]]);U=np.array([[1.],[1.]])
    mask=L!=U;P=np.array([[1.],[0.]])
    pair=[BudgetPair(range(2),0,1,1.)]
    r=reference_directed_acquisition(L,U,[1.],.5,pair,mask,P)
    require(r.cell==(1,0) and r.expected_new_certified_weight>0,'Missing strict-certification acquisition')
    U[1,0]=0.;mask[1,0]=False
    r=reference_directed_acquisition(L,U,[1.],.5,pair,mask,P)
    require(r.cell is None and r.certified_weight==1 and reference_gate(L,U,[1.],.5,1,0).selected==0,'Strict gate mismatch')
    # Equal exact rewards are not a strict improvement, even if D=0.
    L[:]=U[:]=1.;r=reference_directed_acquisition(L,U,[1.],.5,pair,mask,P)
    require(r.reason=='no_eligible_cell' and r.current_objective==MARGIN and reference_gate(L,U,[1.],.5,1,0).selected==1,'Tie must keep reference')
    # No challenger: no active acquisition objective.
    r=reference_directed_acquisition(L,U,[1.],.5,[BudgetPair(range(2),1,1,1.)],mask,P)
    require(r.cell is None and r.reason=='no_active_pair' and r.reference_weight==1,'Self reference handling')
    # A previous ambiguous [0,1] observation must not be retried.
    L[:]=0;U[:]=1;mask[:]=False
    r=reference_directed_acquisition(L,U,[1.],.5,pair,mask,P)
    require(r.cell is None and r.reason=='no_eligible_cell','Ambiguous observation retried')
    # One-step objective can have zero gain without proving impossibility.
    L=np.zeros((4,2));U=np.ones_like(L);mask=np.ones_like(L,bool);P=np.full_like(L,.5)
    r=reference_directed_acquisition(L,U,[.5,.5],.5,[BudgetPair(range(4),0,1,1.)],mask,P)
    require(r.cell is not None,'Premature termination')
    invalid=0
    for args in [dict(pairs=[BudgetPair([0,0,1],0,1,1.)]),dict(pairs=[BudgetPair(range(4),0,4,1.)]),
                 dict(pairs=[BudgetPair(range(4),0,1,.5)]),dict(acquisition_cost=np.zeros_like(L)),
                 dict(unobserved=np.ones_like(L)),dict(prior=np.full_like(L,1.1)),dict(margin=0)]:
        kw=dict(lower=L,upper=U,p=[.5,.5],rho=.5,pairs=[BudgetPair(range(4),0,1,1.)],unobserved=mask,prior=P);kw.update(args)
        try:reference_directed_acquisition(**kw)
        except ValueError:invalid+=1
        else:raise AssertionError('Invalid input accepted')
    # Real core interfaces, synthetic rewards/costs. No full-lattice oracle.
    A=[''.join(x) for x in itertools.product('DLM',repeat=3)]
    c=np.array([20+sum({'D':0,'L':10,'M':30}[x] for x in a) for a in A]);t=np.array([0,1]);L=np.zeros((27,2));U=np.ones_like(L);mask=np.ones_like(L,bool)
    for j,k in enumerate(t):
        for s,v in zip('DLM',(0,0,1)):
            i=A.index('D'*k+s+'D'*(2-k));L[i,j]=U[i,j]=v;mask[i,j]=False
    al,au=singleton_anchor_bounds(A,t,L,U);p=np.array([.5,.5]);P=anchor_predictions(A,t,L,U,al,au)
    d=propose(A,c,90,t,L,U,al,au,p,.5)
    r=reference_directed_acquisition(L,U,p,.5,[BudgetPair(d.feasible,d.proposal,d.reference,1.)],mask,P)
    require(d.proposal!=d.reference and r.cell is not None and mask[r.cell],'Proposal interface mismatch')
    # Scalable sparse-class smoke test with THREE budgets, not full budget sweep.
    m=8;q=8;n=3**m;L=np.zeros((n,q));U=np.ones_like(L);mask=np.ones_like(L,bool)
    for i in range(24):L[i,i%q]=U[i,i%q]=float(i%2);mask[i,i%q]=False
    P=rng.choice([0.,.5,1.],size=L.shape);p=np.full(q,1/q)
    pairs=[BudgetPair(range(k),k-1,0,w) for k,w in [(729,.2),(2187,.3),(n,.5)]]
    t0=time.perf_counter();r=reference_directed_acquisition(L,U,p,.5,pairs,mask,P);sec=time.perf_counter()-t0
    require(r.cell is not None and mask[r.cell] and r.stats['kernel_rows_max']<n,'Large sparse-class smoke failed')
    print(json.dumps(dict(status='self_test_passed',synthetic_cases=cases,cell_score_checks=checks,
          max_gain_error=err,max_certification_gain_error=gain_error,cache_hits_small_cases=cache_hits,
          invalid_input_checks=invalid,strict_gate_check=True,attempted_full_box_excluded=True,
          proposal_interface_check=True,eight_image_arms=n,synthetic_budget_pairs=3,
          large_case_seconds=sec,large_case_stats=r.stats,model_calls=0),indent=2))

if __name__=='__main__':run()
