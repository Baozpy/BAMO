"""Step 27A.3: reference-directed one-step counterfactual acquisition.

Fixed proposal/reference within lookahead, genuine independent reward boxes.
The outcome distribution is a heuristic (H11 discrete singleton mixture),
not a calibrated predictive distribution. No reward oracle, model or disk I/O.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .reference_certificate import reference_relative_certificate

TIE = 1e-10
MARGIN = 1e-8


@dataclass(frozen=True)
class BudgetPair:
    feasible: Sequence[int]  # original row indices; range works for a cost prefix
    proposal: int
    reference: int
    weight: float


@dataclass(frozen=True)
class AcquisitionDecision:
    cell: tuple[int, int] | None
    reason: str
    current_objective: float
    expected_reduction: float
    expected_next_objective: float
    expected_new_certified_weight: float
    reduction_per_cost: float
    active_weight: float
    certified_weight: float
    reference_weight: float
    reduction: np.ndarray  # NaN for ineligible cells
    certification_gain: np.ndarray
    stats: dict


def _index(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _validate(lower, upper, p, rho, pairs, unobserved, prior, acquisition_cost, margin, cache_size):
    L, U, p = map(lambda x: np.asarray(x, dtype=float), (lower, upper, p))
    if (L.ndim != 2 or min(L.shape) < 1 or U.shape != L.shape
            or p.shape != (L.shape[1],) or not np.isfinite(L).all()
            or not np.isfinite(U).all() or not np.isfinite(p).all()
            or not np.all((0 <= L) & (L <= U) & (U <= 1))
            or np.any(p < 0) or abs(p.sum()-1) > 1e-12
            or not np.isfinite(rho) or not 0 <= rho <= 1):
        raise ValueError('Invalid reward box or risk weights')
    unknown = np.asarray(unobserved)
    if (unknown.shape != L.shape or unknown.dtype.kind != 'b'
            or np.any(unknown & ((L != 0) | (U != 1)))):
        raise ValueError('Acquisition mask must identify never-attempted full-box cells')
    P = np.asarray(prior, float)
    if P.shape != L.shape or not np.isfinite(P).all() or not np.all((0 <= P) & (P <= 1)):
        raise ValueError('Invalid point prior')
    costs = np.ones_like(L) if acquisition_cost is None else np.asarray(acquisition_cost,float)
    if costs.shape != L.shape or not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError('Acquisition costs must be finite and positive')
    if not np.isfinite(margin) or not 0 < margin <= 1 or not _index(cache_size) or cache_size < 1:
        raise ValueError('Invalid margin or cache size')
    pairs = tuple(pairs)
    if (not pairs or any(not isinstance(b,BudgetPair) or not np.isfinite(b.weight) or b.weight < 0 for b in pairs)
            or abs(sum(b.weight for b in pairs)-1) > 1e-12):
        raise ValueError('Budget weights must sum to one')
    return L,U,p/p.sum(),unknown,P,costs,pairs


class _Quotient:
    """Keep proposal/reference identities, one row per ordinary box class.

    Counts of ordinary classes are exact, so hypothetical removal of a row
    cannot erroneously remove another member of the same class. Cache is
    per selection, hence p/rho and interval class IDs remain fixed.
    """
    def __init__(self,L,U,p,rho,capacity):
        self.q=L.shape[1]; self.p=p; self.rho=rho; self.capacity=capacity
        self.rows=[]; self.ids={}; self.cache=OrderedDict(); self.stats=Counter()
        self.groups=np.array([self.intern(l,u) for l,u in zip(L,U)],dtype=np.intp)
        self.original_classes=len(self.rows)

    def intern(self,l,u):
        row=np.concatenate((l,u)).astype(np.float64,copy=False)
        row[row==0]=0.0
        key=row.tobytes()
        if key not in self.ids:
            self.ids[key]=len(self.rows); self.rows.append(row.copy())
        return self.ids[key]

    def replace(self,g,j,y):
        row=self.rows[g].copy(); row[j]=row[self.q+j]=y
        return self.intern(row[:self.q],row[self.q:])

    def value(self,a,b,counts):
        # Do NOT merge a or b, even if they have the same box as each other
        # or an ordinary row. Only ordinary multiplicities are immaterial.
        ordinary=tuple(sorted(g for g,k in counts.items() if k>0))
        key=(a,b,ordinary)
        self.stats['certificate_requests']+=1
        if key in self.cache:
            self.cache.move_to_end(key); self.stats['cache_hits']+=1
            return self.cache[key]
        rows=np.stack([self.rows[g] for g in (a,b,*ordinary)])
        d=float(reference_relative_certificate(rows[:,:self.q],rows[:,self.q:],self.p,self.rho,1)[0])
        self.stats['kernel_calls']+=1
        self.stats['kernel_rows_sum']+=len(rows)
        self.stats['kernel_rows_max']=max(self.stats['kernel_rows_max'],len(rows))
        self.cache[key]=d
        if len(self.cache)>self.capacity: self.cache.popitem(last=False)
        return d

    def after(self,a,b,counts,role,g,j,y):
        new=self.replace(g,j,y)
        if role==0: return self.value(new,b,counts)
        if role==1: return self.value(a,new,counts)
        if new==g: return self.value(a,b,counts)
        counts[g]-=1; counts[new]+=1
        try: return self.value(a,b,counts)
        finally:
            counts[g]+=1; counts[new]-=1
            if counts[new]==0: del counts[new]


def reference_directed_acquisition(lower,upper,p,rho,pairs,unobserved,prior,*,
                                   acquisition_cost=None,margin=MARGIN,cache_size=4096):
    """Select one never-attempted cell by expected margin-deficit reduction/cost.

    The H11 lookahead prior places mass 1/6 on each of 0,.5,1 and mass 1/2
    on the supplied prior value. The expectation is exact for this finite
    hypothetical outcome distribution, not a probability guarantee. Only
    full [0,1] cells marked unobserved may be acquired; previously attempted
    uncertain cells are excluded. Hypothetical points never enter evidence.

    Each budget uses a fixed proposal and reference. No proposal refresh
    within lookahead. Scores are additive across active weighted budgets.
    Ties within TIE favor expected newly certified weight per cost, then
    original row-major cell order. Callers must predeclare row order.
    Zero one-step gain is not a proof of no multi-step improvement.
    Returns None if no active pair or no eligible cell in active budgets.
    """
    L,U,p,unknown,P,costs,pairs=_validate(lower,upper,p,rho,pairs,unobserved,prior,acquisition_cost,margin,cache_size)
    n,q=L.shape; quotient=_Quotient(L,U,p,rho,cache_size)
    gain=np.zeros_like(L); cert_gain=np.zeros_like(L); eligible=np.zeros_like(unknown)
    current=active=certified=ref_weight=0.
    for spec in pairs:
        f=np.asarray(spec.feasible)
        if (f.ndim!=1 or not len(f) or f.dtype.kind not in 'iu' or np.any((f<0)|(f>=n))
                or len(np.unique(f))!=len(f) or not _index(spec.proposal) or not _index(spec.reference)
                or spec.proposal not in f or spec.reference not in f):
            raise ValueError('Invalid feasible pair')
        a,b,w=int(spec.proposal),int(spec.reference),float(spec.weight)
        if not w: continue
        if a==b:
            ref_weight+=w; continue
        ag,bg=map(int,quotient.groups[[a,b]])
        ordinary=f[(f!=a)&(f!=b)]
        counts=Counter(map(int,quotient.groups[ordinary]))
        d=quotient.value(ag,bg,counts)
        h=max(0.,d+margin)
        current+=w*h
        if d<=-margin:
            certified+=w; continue
        active+=w
        eligible[f] |= unknown[f]
        groups=defaultdict(list)
        for i in f:
            if unknown[i].any():
                groups[(0 if i==a else 1 if i==b else 2,int(quotient.groups[i]))].append(int(i))
        for (role,g),members in groups.items():
            members=np.array(members,dtype=np.intp)
            for j in range(q):
                ix=members[unknown[members,j]]
                if not len(ix): continue
                quotient.stats['logical_outcome_budget_evaluations']+=4*len(ix)
                # Across identical role/class rows, all outcome evaluations
                # are identical except for the value of the prior atom.
                vals={}
                def evaluate(y):
                    y=float(y)
                    if y not in vals:
                        d1=quotient.after(ag,bg,counts,role,g,j,y)
                        if d1>d+1e-8: raise ArithmeticError('Nonmonotone fixed-pair bound')
                        vals[y]=(max(0.,d1+margin), float(d1<=-margin))
                    return vals[y]
                base=np.array([evaluate(y) for y in (0.,.5,1.)]).sum(axis=0)/6.
                # Usually only a few distinct prior values (singleton midpoints).
                for pv in np.unique(P[ix,j]):
                    ixp=ix[P[ix,j]==pv]
                    remaining,new_cert=base+.5*np.array(evaluate(pv))
                    gain[ixp,j]+=w*max(0.,h-remaining)
                    cert_gain[ixp,j]+=w*new_cert
    gain[~eligible]=np.nan; cert_gain[~eligible]=np.nan
    stats=dict(quotient.stats,original_classes=quotient.original_classes,
               interned_classes=len(quotient.rows),cached_values=len(quotient.cache),
               eligible_cells=int(eligible.sum()),budget_pairs=len(pairs))
    if not eligible.any():
        return AcquisitionDecision(None,'no_active_pair' if not active else 'no_eligible_cell',
            current,0.,current,0.,0.,active,certified,ref_weight,gain,cert_gain,stats)
    score=gain/costs; secondary=cert_gain/costs
    best=float(np.nanmax(score)); tied=eligible & (score>=best-TIE)
    best2=float(np.max(secondary[tied])); tied &= secondary>=best2-TIE
    i,j=map(int,np.argwhere(tied)[0]); v=float(gain[i,j])
    return AcquisitionDecision((i,j),'positive_gain' if v>TIE else 'zero_or_tiny_one_step_gain',
        current,v,max(0.,current-v),float(cert_gain[i,j]),float(score[i,j]),
        active,certified,ref_weight,gain,cert_gain,stats)
