"""Integration tests: no real model calls or test-set access."""
from itertools import product
import json
from time import perf_counter
import numpy as np
from bamo.policies.budget_allocator import BudgetAllocator
from bamo.policies.utility_proposal import predicted_robust_regret, propose, singleton_anchor_bounds
from bamo.policies.reference_certificate import reference_relative_certificate


def pool(m):
    arms=tuple(''.join(a) for a in product('DLM',repeat=m))
    costs=np.array([5+sum((i+1)*'DLM'.index(v) for i,v in enumerate(a)) for a in arms])
    return arms,costs


def expect_error(fn,kind=ValueError):
    try: fn()
    except kind: return
    raise AssertionError('Expected rejected operation')


def main():
    rng=np.random.default_rng(20261205)
    cases=decisions=observations=certified=exploration=reference_steps=partial=0
    max_violation=0.; cross=0
    A,c=pool(2)
    for rho in (0.,.25,.5,1.):
        for z in range(24):
            q=2+(z%2); t=np.arange(q)%2
            budgets=(5,8,11); weights=(.2,.3,.5)
            truth=rng.choice([0.,.5,1.],size=(len(A),q))
            alg=BudgetAllocator(A,c,budgets,t,3*q+5,weights=weights,rho=rho)
            prior_counts=None
            seen=set()
            while (req:=alg.next_request()) is not None:
                i,j=req.row,req.task
                assert (i,j) not in seen; seen.add((i,j))
                assert alg.calls_used==len(seen)<=alg.max_calls
                if req.phase=='adaptive':
                    assert any(c[i]<=b for b in budgets)
                    exploration+=req.reason.startswith('coverage_exploration')
                    reference_steps+=req.reason.startswith('reference_directed')
                y=truth[i,j]
                if (z+req.sequence)%13==0:
                    alg.abandon(req,status='uncertain'); partial+=1
                elif (z+req.sequence)%7==0:
                    alg.observe(req,max(0.,y-.25),min(1.,y+.25)); partial+=1
                else: alg.observe(req,y,y)
                observations+=1
                if not alg.calibration_complete: continue
                v=alg.view()
                assert np.all(v.lower<=truth) and np.all(v.upper>=truth)
                al,au=singleton_anchor_bounds(A,t,v.lower,v.upper)
                counts=[]
                for d in v.decisions:
                    f=np.array(d.feasible); b=d.feasible.index(d.reference); s=d.feasible.index(d.selected)
                    assert c[d.selected]<=d.budget
                    r=predicted_robust_regret(truth[f],v.p,rho)
                    actual=float(r[s]-r[b]); max_violation=max(max_violation,actual)
                    assert actual<=1e-10
                    if d.selected!=d.reference:
                        assert actual<=d.selected_bound+1e-10 and d.selected_bound<=-alg.margin
                        certified+=1
                    else: assert d.selected_bound==0
                    old=propose(A,c,d.budget,t,v.lower,v.upper,al,au,v.p,rho,reference=d.reference)
                    assert old.proposal==d.proposal; cross+=1
                    bounds=reference_relative_certificate(v.lower[f],v.upper[f],v.p,rho,b)
                    assert abs(bounds[s]-d.selected_bound)<=1e-10
                    counts.append(d.certified_count); decisions+=1
                if prior_counts is not None: assert np.all(np.array(counts)>=prior_counts)
                prior_counts=np.array(counts)
            assert alg.calls_used==len(alg.ledger)==len(seen)
            assert alg.calls_used==alg.max_calls or not alg.view().eligible.any()
            cases+=1
    # Explicit non-loss of certified improvement when a better point
    # proposal is not yet certified. q=1, MD anchor ambiguous, LL=0, ML=.25.
    x=BudgetAllocator(A,c,[11],[0],6)
    for k in range(3):
        req=x.next_request()
        if k==2: x.abandon(req,status='uncertain')
        else: x.observe(req,0.,0.)
    ix={a:i for i,a in enumerate(A)}
    req=x.next_request(lambda v:(ix['LL'],0)); x.observe(req,0,0)
    req=x.next_request(lambda v:(ix['ML'],0)); x.observe(req,.25,.25)
    d=x.decisions()[0]
    assert d.proposal!=d.selected and d.selected==ix['ML'] and d.selected_bound<0 and d.proposal_bound>=0
    # Read-only detached snapshots, reservation charged before settlement.
    v=x.view(); assert not v.lower.flags.writeable
    req=x.next_request(lambda v:(ix['MM'],0)); assert x.calls_remaining==0
    expect_error(lambda:x.next_request(),RuntimeError)
    expect_error(lambda:x.decisions(),RuntimeError)
    expect_error(lambda:x.observe(req,1,0))
    expect_error(lambda:x.observe(req,0,0,status='failed'))
    x.abandon(req,status='failed'); assert x.next_request() is None
    assert x.evidence()[2][ix['MM'],0] and x.evidence()[1][ix['MM'],0]==1
    expect_error(lambda:x.observe(req,0,0))
    # No-active-pair exploration, all point predictions tied at reference.
    y=BudgetAllocator(A,c,[11],[0],4)
    for _ in range(3):
        req=y.next_request(); y.observe(req,0,0)
    assert y.decisions()[0].proposal==y.references[0]
    expect_error(lambda:y.next_request(lambda v:(ix['DD'],0)))
    assert y.calls_used==3
    req=y.next_request(); assert req.reason.startswith('coverage_exploration')
    y.abandon(req); assert y.next_request() is None
    # Outside-deployment paid anchor, all-D only and no extra eligible cells.
    z=BudgetAllocator(A,c,[5],[0],9)
    for _ in range(3):
        req=z.next_request(); z.observe(req,0,0)
    assert any(c[o.request.row]>5 for o in z.ledger)
    assert z.next_request() is None and z.calls_used==3 and z.decisions()[0].selected==ix['DD']
    expect_error(lambda:BudgetAllocator(A,c,[4],[0],3))
    expect_error(lambda:BudgetAllocator(A,c,[11],[0],2))
    expect_error(lambda:BudgetAllocator(('DD','LL'),[5,8],[8],[0],3))
    expect_error(lambda:BudgetAllocator(A,c,[5],[0],3,references=[ix['LL']]))
    expect_error(lambda:BudgetAllocator(A,c,[5,8],[0],3,weights=[.2,.2]))
    # Zero-weight terminal budget is reported but cannot drive acquisition.
    z=BudgetAllocator(A,c,[5,11],[0],9,weights=[1.,0.])
    for _ in range(3):
        req=z.next_request(); z.observe(req,0,0)
    assert z.next_request() is None and len(z.decisions())==2
    # Baseline selector only sees revealed support state. No hidden oracle
    # argument; identical observed prefixes produce the same next action.
    x1=BudgetAllocator(A,c,[8,11],[0,1],9)
    x2=BudgetAllocator(A,c,[8,11],[0,1],9)
    for _ in range(9):
        r1=x1.next_request(); r2=x2.next_request(); assert r1==r2
        for x,r in ((x1,r1),(x2,r2)): x.observe(r,0,0)
    # Full-pool synthetic scalability smoke, not full budget integration.
    A8,c8=pool(8); st=perf_counter()
    big=BudgetAllocator(A8,c8,[20,45,77],np.arange(8),25,weights=[.2,.3,.5])
    for _ in range(24):
        req=big.next_request(); k=req.allocation[req.task]
        big.observe(req,float(k!='D'),float(k!='D'))
    req=big.next_request(); assert req is not None
    big.observe(req,0,0); assert big.next_request() is None
    assert len(big.decisions())==3
    print(json.dumps(dict(status='self_test_passed',synthetic_episodes=cases,settled_observations=observations,
        budget_decision_checks=decisions,proposal_cross_checks=cross,certified_decisions=certified,
        max_positive_actual_support_regret_difference=max_violation,partial_or_ambiguous_observations=partial,
        reference_directed_steps=reference_steps,exploration_steps=exploration,
        certified_incumbent_preserved=True,no_retry=True,paid_outside_budget_anchors=True,
        external_selector_validation=True,pending_reservation_checks=True,zero_weight_budget_check=True,
        eight_image_arms=len(A8),large_case_seconds=perf_counter()-st,model_calls=0),indent=2))

if __name__=='__main__': main()
