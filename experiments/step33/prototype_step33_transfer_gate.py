#!/usr/bin/env python3
"""Step33A mathematical prototype; no BAMO data or model calls.

All rows used for calibration must be produced by a fixed, query-blind
candidate generator and fixed pre-QA residual predictor. The exchangeability
assumption is external to this code. Coverage is marginal over a new component,
not conditional on passing the gate or a simultaneous test-cohort guarantee.
"""
import argparse
import itertools
import json
import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Candidate:
    key: str
    support_lower: float
    predicted_discrepancy: float = 0.0

    def __post_init__(self):
        if not self.key or not math.isfinite(self.support_lower) or not -1 <= self.support_lower <= 1:
            raise ValueError('invalid candidate or support bound')
        if not math.isfinite(self.predicted_discrepancy):
            raise ValueError('invalid discrepancy prediction')

    @property
    def base(self):
        return self.support_lower - self.predicted_discrepancy


def conservative_gap(a, b, same_request=False):
    for x in (a, b):
        if len(x) != 2 or not (0 <= x[0] <= x[1] <= 1):
            raise ValueError('invalid reward interval')
    if same_request:
        if a != b:
            raise ValueError('inconsistent shared request interval')
        return 0.0, 0.0
    return a[0] - b[1], a[1] - b[0]


def component_score(rows):
    """Rows: (Candidate, conservative lower QA difference), all budgets included.
    Max over proposed candidates; duplicate keys rejected (key includes budget).
    Empty candidate set has score 0 (reference-only action).
    """
    seen = set()
    scores = [0.0]
    for c, lower in rows:
        if c.key in seen or not math.isfinite(lower) or not -1 <= lower <= 1:
            raise ValueError('duplicate key or invalid QA difference lower bound')
        seen.add(c.key)
        scores.append(c.base - lower)
    return max(scores)


def calibrate(components, alpha=Fraction(1, 10)):
    """components: dict of disjoint component IDs to nonnegative scores.
    ID uniqueness is not evidence of independence or absence of overlap.
    """
    alpha = Fraction(str(alpha))
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    scores = sorted(components.values())
    if not scores or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError('invalid calibration scores')
    n = len(scores)
    k = math.ceil((n+1)*(1-alpha))
    return (scores[k-1] if k <= n else math.inf), k


def gate(candidates, q, margin=0.0):
    if math.isnan(q) or q < 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError('invalid threshold or margin')
    candidates = list(candidates)
    if len({c.key for c in candidates}) != len(candidates):
        raise ValueError('duplicate candidate key')
    if not candidates or math.isinf(q):
        return {'choice': 'reference', 'lower_bound': 0.0}
    best = min(candidates, key=lambda c: (-(c.base-q), c.key))
    bound = min(1.0, max(-1.0, best.base-q))
    if bound <= margin:
        return {'choice': 'reference', 'lower_bound': 0.0}
    return {'choice': best.key, 'lower_bound': bound}


def self_test():
    # Exact worst-case gap vs endpoint enumeration, shared variable cancellation.
    intervals = [(0.,0.),(0.,1.),(1.,1.)]
    for a,b in itertools.product(intervals,repeat=2):
        vals = [x-y for x,y in itertools.product(a,b)]
        assert conservative_gap(a,b)==(min(vals),max(vals))
    assert conservative_gap((0.,1.),(0.,1.),True)==(0.,0.)
    # Exhaustive finite-rank check with ties on small synthetic score vectors.
    rank_cases=0
    for N in range(2,7):
        for scores in itertools.product(range(3),repeat=N):
            for k in range(1,N+1):
                failures=0
                alpha=Fraction(N-k,N) if k<N else Fraction(1,2*N)
                for i,s in enumerate(scores):
                    cal={str(j):v for j,v in enumerate(scores) if j!=i}
                    q,actual_k=calibrate(cal,alpha)
                    assert actual_k==k
                    failures+=s>q
                assert failures<=N-k
                rank_cases+=1
    # Multiple candidate protection: score is maximum over all frozen choices.
    c1=Candidate('B1:a',.4,.1); c2=Candidate('B1:c',.7,.1)
    s=component_score([(c1,.0),(c2,-1.)]); assert abs(s-1.6)<1e-12
    assert gate([c1,c2],s)['choice']=='reference'
    assert gate([c1,c2],math.inf)['choice']=='reference'
    assert calibrate({'a':.1},Fraction(1,20))[0]==math.inf
    assert calibrate({str(i):.2 for i in range(19)},Fraction(1,20))==(.2,19)
    g=gate([c1,c2],.2); assert g['choice']=='B1:c' and abs(g['lower_bound']-.4)<1e-12
    assert gate([Candidate('B2:a',.2)],.2)['choice']=='reference'
    assert gate([Candidate('B2:b',.3),Candidate('B2:a',.3)],.1)['choice']=='B2:a'
    try: component_score([(c1,0),(c1,0)])
    except ValueError: pass
    else: raise AssertionError('duplicate accepted')
    # If observed target lower bounds are conservative, event score <= q
    # implies each candidate's lower bound is no larger than its target gap.
    implication_cases=0
    for L,p,t,lo,q in itertools.product([-.5,0,.5,1.], [0.,.2], [-1.,0.,1.], [-1.,0.,1.], [0.,.5,1.,2.]):
        if lo>t: continue
        c=Candidate('x',L,p)
        if component_score([(c,lo)])<=q+1e-12:
            result=gate([c],q)
            if result['choice']!='reference': assert result['lower_bound']<=t+1e-12
            implication_cases+=1
    return {'status':'step33_transfer_gate_prototype_self_test_passed','rank_vector_threshold_cases':rank_cases,'conditional_bound_implication_cases':implication_cases,'shared_unknown_cancellation':True,'finite_sample_infinite_threshold_fallback':True,'multi_candidate_max_residual':True,'deterministic_tie_break':True,'model_calls':0,'real_calibration_components':0,'real_test_components':0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test'])
    p.parse_args()
    print(json.dumps(self_test(),indent=2))

if __name__=='__main__': main()
