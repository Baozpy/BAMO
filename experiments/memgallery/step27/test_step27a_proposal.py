"""Step 27A.2 tests. No dataset, API, or evaluation archive access."""
import itertools
import json
import numpy as np
from bamo.policies.utility_proposal import (coverage_reference, singleton_anchor_bounds,
    anchor_predictions, target_uniform_weights, predicted_robust_regret, propose)
from bamo.policies.reference_certificate import reference_gate


def check(ok, msg):
    if not ok: raise AssertionError(msg)


def gate(d,L,U,p,rho):
    f=np.array(d.feasible); lookup={v:i for i,v in enumerate(f)}
    g=reference_gate(L[f],U[f],p,rho,lookup[d.reference],lookup[d.proposal])
    return int(f[g.selected]),g.signed_bound


def main():
    rng=np.random.default_rng(20261205); comparisons=0; maxerr=0.; cases=0
    # Unsorted pool; budget includes immutable text bytes; sparse evidence.
    A=('ML','DD','LL','LD','DL','MD','DM','LM','MM'); c=np.array([9,2,6,4,4,7,5,8,11]); t=[0,1]; p=np.array([.5,.5]); L=np.zeros((9,2)); U=np.ones_like(L)
    lo=np.array([[0,.5,1],[0,.5,1.]]); hi=lo.copy()
    check(A[coverage_reference(A,c,6)]=='LL','all-L reference'); check(A[coverage_reference(A,c,4)]=='DL','low-budget reference')
    check(A[coverage_reference(A,c,2)]=='DD','text-only endpoint')
    d=propose(A,c,9,t,L,U,lo,hi,p); check(A[d.proposal]=='LM','utility proposal'); check(A[d.reference]=='LL','reference')
    check(gate(d,L,U,p,.5)[0]==d.reference,'heuristic must not certify')
    P=anchor_predictions(A,t,L,U,lo,hi); d=propose(A,c,9,t,P,P,lo,hi,p); check(gate(d,P,P,p,.5)[0]==d.proposal,'exact support improvement')
    # Non-degenerate exact data can have ties. Keep reference even at higher cost.
    Z=np.zeros_like(L); d=propose(A,c,9,t,Z,Z,np.zeros((2,3)),np.zeros((2,3)),p)
    check(d.proposal==d.reference,'reference tie'); check(gate(d,Z,Z,p,.5)[0]==d.reference,'tie gate')
    # Restricted candidate set lacks some paid singletons.
    a=('DD','LL','ML'); l=np.zeros((3,2)); u=np.ones_like(l)
    al,au=singleton_anchor_bounds(a,t,l,u); check(np.all(al==0) and np.all(au==1),'missing anchor fallback')
    check(propose(a,[2,6,9],9,t,l,u,lo,hi,p).proposal==2,'external anchors')
    check(np.allclose(target_uniform_weights([0,0,2]),[.25,.25,.5]),'target weights')
    for m in range(1,6):
        for rep in range(20):
            A=list(map(''.join,itertools.product('DLM',repeat=m))); rng.shuffle(A)
            n=len(A); q=int(rng.integers(1,7)); t=rng.integers(0,m,q); p=target_uniform_weights(t)
            if rep%4==0: p=np.eye(q)[0]
            costs=np.array([11+sum({'D':0,'L':2,'M':5}[v] for v in a) for a in A]); B=int(rng.integers(11,11+5*m+1))
            R=rng.choice([0.,.5,1.],size=(n,q)); seen=rng.random((n,q))<.25; L=np.where(seen,R,0.); U=np.where(seen,R,1.)
            al,au=singleton_anchor_bounds(A,t,L,U); lc=L.copy(); uc=U.copy(); P=anchor_predictions(A,t,L,U,al,au)
            check(np.array_equal(L,lc) and np.array_equal(U,uc),'evidence mutation');check(np.all((L<=P)&(P<=U)) and np.all(P[seen]==R[seen]),'projection')
            f=np.flatnonzero(costs<=B)
            for rho in (0.,.25,.5,1.):
                rr=predicted_robust_regret(P[f],p,rho); diff=P[f][None,:,:]-P[f][:,None,:]; brute=((1-rho)*(diff@p)+rho*diff.max(axis=2)).max(axis=1)
                err=float(np.max(abs(rr-brute))); maxerr=max(maxerr,err); comparisons+=len(f); check(err<1e-10,'regret mismatch')
                d=propose(A,costs,B,t,L,U,al,au,p,rho); check(d.proposal in f and d.reference in f and d.predicted_gain>=-1e-10,'invalid proposal')
                # Independently permute candidate rows; cost/name tie rules must agree.
                perm=rng.permutation(n); aa=[A[i] for i in perm]; dd=propose(aa,costs[perm],B,t,L[perm],U[perm],al,au,p,rho)
                check(aa[dd.proposal]==A[d.proposal] and aa[dd.reference]==A[d.reference],'row order dependence')
                k,cert=gate(d,L,U,p,rho); actual=predicted_robust_regret(R[f],p,rho); ix={a:i for i,a in enumerate(f)}
                check(actual[ix[k]]<=actual[ix[d.reference]]+1e-9,'gate violated on contained reward matrix')
                cases+=1
    # Partial observations constrain heuristic point values without shrinking evidence.
    a=('D','L','M'); l=np.array([[0.],[.25],[0.]]); u=np.array([[0.],[.5],[1.]])
    al,au=singleton_anchor_bounds(a,[0],l,u)
    check(np.allclose(anchor_predictions(a,[0],l,u,al,au).ravel(),[0,.375,.5]),'partial midpoint')
    check(np.array_equal(l,[[0],[.25],[0]]) and np.array_equal(u,[[0],[.5],[1]]),'partial evidence mutation')
    # Full eight-image lattice, interface smoke test, not a dense timing benchmark.
    a=list(map(''.join,itertools.product('DLM',repeat=8))); c=np.array([100+sum({'D':0,'L':2,'M':5}[v] for v in x) for x in a]); l=np.zeros((len(a),8)); u=np.ones_like(l)
    al,au=singleton_anchor_bounds(a,list(range(8)),l,u); p=np.ones(8)/8
    d=propose(a,c,140,list(range(8)),l,u,al,au,p)
    check(len(d.feasible)==6561 and a[d.reference]==a[d.proposal]=='L'*8,'eight-image baseline')
    bad=0
    for fn in (lambda:coverage_reference(['DD','LL'],[2,6],1),lambda:coverage_reference(['LL'],[6],6),lambda:anchor_predictions(['D'],[0],[[0]],[[0]],[[1,0,0]],[[1,1,1]]),lambda:target_uniform_weights([-1]),lambda:predicted_robust_regret([[.5]],[2.],.5)):
        try:fn()
        except ValueError:bad+=1
    check(bad==5,'validation missing')
    print(json.dumps(dict(status='self_test_passed',synthetic_cases=cases,point_regret_value_checks=comparisons,max_regret_error=maxerr,invalid_input_checks=bad,reference_gate_checks=cases+3,partial_interval_check=True,eight_image_arms=6561,model_calls=0),indent=2))

if __name__=='__main__':main()
