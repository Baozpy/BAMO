"""Step 29B.3 synthetic-only binary reference-directed acquisition research probe.
Requires the pinned Step 29B.2 probe in the same directory and numpy.
Never reads experiment rewards, modifies core code, or invokes a model.
"""
from __future__ import annotations
import argparse
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np

PIN = '4aeccac0f21229ca1d7b457c2ae12cbc60b0aa0d1641b02e31c31abb51bb3b4a'
probe_path = Path(__file__).with_name('probe_step29b_binary_certificate.py')
if hashlib.sha256(probe_path.read_bytes()).hexdigest() != PIN:
    raise ValueError('Step 29B.2 source hash mismatch')
from probe_step29b_binary_certificate import binary_certificate

TIE = 1e-10
MARGIN = 1e-8

@dataclass(frozen=True)
class BudgetPair:
    feasible: tuple[int, ...]
    proposal: int
    reference: int
    weight: float


def _index(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def validate(L,U,p,rho,pairs,unattempted,prior,cost,margin,cache_size):
    L,U,p,prior = map(lambda x: np.asarray(x,float),(L,U,p,prior))
    m=np.asarray(unattempted)
    cost=np.ones_like(L) if cost is None else np.asarray(cost,float)
    if (L.ndim!=2 or min(L.shape)<1 or U.shape!=L.shape or not np.isin(L,[0,1]).all()
        or not np.isin(U,[0,1]).all() or np.any(L>U) or p.shape!=(L.shape[1],)
        or not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1e-12
        or not np.isfinite(rho) or not 0<=rho<=1): raise ValueError('invalid binary box')
    if m.shape!=L.shape or m.dtype.kind!='b' or np.any(m & ((L!=0)|(U!=1))):
        raise ValueError('mask must identify never-attempted full-box cells')
    if (prior.shape!=L.shape or not np.isfinite(prior).all() or np.any((prior<0)|(prior>1))
        or cost.shape!=L.shape or not np.isfinite(cost).all() or np.any(cost<=0)
        or not np.isfinite(margin) or not 0<margin<=1 or not _index(cache_size) or cache_size<1):
        raise ValueError('invalid prior, costs, margin or cache size')
    pairs=tuple(pairs)
    if not pairs or any(not isinstance(s,BudgetPair) or not np.isfinite(s.weight) or s.weight<0 for s in pairs) or abs(sum(s.weight for s in pairs)-1)>1e-12:
        raise ValueError('invalid budget weights')
    for s in pairs:
        f=np.asarray(s.feasible)
        if (f.ndim!=1 or not len(f) or f.dtype.kind not in 'iu' or np.any((f<0)|(f>=len(L)))
            or len(np.unique(f))!=len(f) or not _index(s.proposal) or not _index(s.reference)
            or s.proposal not in f or s.reference not in f): raise ValueError('invalid feasible pair')
    return L,U,p/p.sum(),m,prior,cost,pairs


class Quotient:
    """Ordinary duplicate interval rows are interchangeable. Keep a,b distinct."""
    def __init__(self,L,U,p,rho,capacity):
        self.q=L.shape[1]; self.p=p; self.rho=rho; self.capacity=capacity
        self.rows=[]; self.ids={}; self.cache=OrderedDict(); self.stats=Counter()
        self.groups=np.array([self.intern(l,u) for l,u in zip(L,U)],dtype=int)
        self.original_classes=len(self.rows)
    def intern(self,l,u):
        row=np.concatenate((l,u)).astype(np.uint8)
        key=row.tobytes()
        if key not in self.ids:
            self.ids[key]=len(self.rows); self.rows.append(row)
        return self.ids[key]
    def value(self,a,b,counts):
        ordinary=tuple(sorted(g for g,k in counts.items() if k>0))
        key=(a,b,ordinary); self.stats['certificate_requests']+=1
        if key in self.cache:
            self.cache.move_to_end(key); self.stats['cache_hits']+=1
            return self.cache[key]
        rows=np.stack([self.rows[g] for g in (a,b,*ordinary)])
        d=float(binary_certificate(rows[:,:self.q],rows[:,self.q:],self.p,self.rho,1)[0])
        self.stats['kernel_calls']+=1
        self.stats['kernel_rows_sum']+=len(rows)
        self.stats['kernel_rows_max']=max(self.stats['kernel_rows_max'],len(rows))
        self.cache[key]=d
        if len(self.cache)>self.capacity: self.cache.popitem(last=False)
        return d
    def after(self,a,b,counts,role,g,j,y):
        row=self.rows[g].copy(); row[j]=row[self.q+j]=y
        new=self.intern(row[:self.q],row[self.q:])
        if role==0: return self.value(new,b,counts)
        if role==1: return self.value(a,new,counts)
        counts[g]-=1; counts[new]+=1
        try: return self.value(a,b,counts)
        finally:
            counts[g]+=1; counts[new]-=1
            if counts[new]==0: del counts[new]


def select(gain,cert,eligible,cost):
    if not eligible.any(): return None
    score=gain/cost; second=cert/cost
    tied=eligible & (score>=np.max(score[eligible])-TIE)
    tied &= second>=np.max(second[tied])-TIE
    return tuple(map(int,np.argwhere(tied)[0]))


def binary_acquisition(L,U,p,rho,pairs,unattempted,prior,*,cost=None,margin=MARGIN,cache_size=4096):
    """Fixed-pair lookahead, conditional on a resolved binary observation.
    P(Y=1)=1/4+P_point/2 preserves the old hypothetical prior mean, not calibration.
    Attempted unresolved cells remain [0,1] but are ineligible. No retry.
    """
    L,U,p,m,prior,cost,pairs=validate(L,U,p,rho,pairs,unattempted,prior,cost,margin,cache_size)
    Q=Quotient(L,U,p,rho,cache_size); prob=.25+.5*prior
    gain=np.zeros_like(L); cert=np.zeros_like(L); eligible=np.zeros_like(m)
    current=active=certified=reference=0.
    for s in pairs:
        f=np.asarray(s.feasible,int); a,b,w=s.proposal,s.reference,s.weight
        if not w: continue
        if a==b: reference+=w; continue
        ag,bg=map(int,Q.groups[[a,b]])
        counts=Counter(map(int,Q.groups[f[(f!=a)&(f!=b)]]))
        d=Q.value(ag,bg,counts); h=max(0.,d+margin); current+=w*h
        if d<=-margin: certified+=w; continue
        active+=w; eligible[f] |= m[f]
        groups=defaultdict(list)
        for i in f:
            if m[i].any(): groups[(0 if i==a else 1 if i==b else 2,int(Q.groups[i]))].append(int(i))
        for (role,g),members in groups.items():
            members=np.asarray(members,int)
            for j in range(L.shape[1]):
                ix=members[m[members,j]]
                if not len(ix): continue
                Q.stats['logical_outcome_budget_evaluations']+=2*len(ix)
                d0,d1=(Q.after(ag,bg,counts,role,g,j,y) for y in (0,1))
                if max(d0,d1)>d+TIE: raise ArithmeticError('nonmonotone fixed-pair certificate')
                t=prob[ix,j]
                gain[ix,j]+=w*np.maximum(0.,h-((1-t)*max(0.,d0+margin)+t*max(0.,d1+margin)))
                cert[ix,j]+=w*((1-t)*float(d0<=-margin)+t*float(d1<=-margin))
    cell=select(gain,cert,eligible,cost)
    gain[~eligible]=np.nan; cert[~eligible]=np.nan
    return dict(cell=cell,objective=current,gain=gain,cert_gain=cert,eligible=eligible,
                active_weight=active,certified_weight=certified,reference_weight=reference,
                stats=dict(Q.stats,original_classes=Q.original_classes,interned_classes=len(Q.rows),cached_values=len(Q.cache)))


def exhaustive_oracle(L,U,p,rho,pairs,m,prior,cost,margin=MARGIN):
    """Independent brute force over all full binary matrices, no certificate kernel.
    Computes exact post-observation bounds by filtering the completion set.
    """
    unk=np.argwhere(L!=U)
    if len(unk)>14: raise ValueError('synthetic oracle cap')
    allbits=np.array(list(itertools.product((0.,1.),repeat=len(unk))))
    R=np.repeat(L[None,:,:],len(allbits),axis=0).astype(float)
    if len(unk): R[:,unk[:,0],unk[:,1]]=allbits
    W=(1-rho)*p[None,:]+rho*np.eye(L.shape[1])
    gain=np.zeros_like(L); cert=np.zeros_like(L); elig=np.zeros_like(m)
    current=active=certified=reference=0.; outcomes=0
    for s in pairs:
        f=list(s.feasible); a,b,w=s.proposal,s.reference,s.weight
        if not w: continue
        if a==b: reference+=w; continue
        V=R[:,f,:]@W.T; reg=(V.max(axis=1,keepdims=True)-V).max(axis=2)
        diff=reg[:,f.index(a)]-reg[:,f.index(b)]; d=diff.max(); h=max(0.,d+margin); current+=w*h
        if d<=-margin: certified+=w; continue
        active+=w
        for i in f:
            for j in range(L.shape[1]):
                if not m[i,j]: continue
                elig[i,j]=True; prob=.25+.5*prior[i,j]
                ds=[diff[R[:,i,j]==y].max() for y in (0,1)]; outcomes+=2
                gain[i,j]+=w*max(0.,h-(1-prob)*max(0.,ds[0]+margin)-prob*max(0.,ds[1]+margin))
                cert[i,j]+=w*((1-prob)*(ds[0]<=-margin)+prob*(ds[1]<=-margin))
    # independent row-major choice from oracle score arrays
    candidates=[tuple(map(int,x)) for x in np.argwhere(elig)]
    cell=None
    if candidates:
        top=max(gain[x]/cost[x] for x in candidates)
        candidates=[x for x in candidates if gain[x]/cost[x]>=top-TIE]
        top2=max(cert[x]/cost[x] for x in candidates)
        cell=next(x for x in candidates if cert[x]/cost[x]>=top2-TIE)
    gain[~elig]=np.nan; cert[~elig]=np.nan
    return dict(cell=cell,objective=current,gain=gain,cert_gain=cert,eligible=elig,
                active_weight=active,certified_weight=certified,reference_weight=reference,
                completions=len(R),outcomes=outcomes)


def self_test():
    rng=np.random.default_rng(20261209)
    cases=outcomes=completions=cell_checks=selected=zero_gain=none=positive_gain=0
    max_gain_err=max_cert_err=max_obj_err=0.; classes=Counter(); reasons=Counter()
    for rho in (0.,.25,.5,.75,1.):
        for n,q in ((1,1),(2,2),(3,3),(4,3),(5,2)):
            for k in range(12):
                x=rng.integers(0,3,size=(n,q)); L=(x==2).astype(float); U=(x!=0).astype(float)
                if k%6==0: L[:]=0; U[:]=1
                if k%6==1: L=U.copy()
                if k%6==2: L[-1]=L[0]; U[-1]=U[0]
                p=np.ones(q)/q if k%3==0 else rng.random(q) if k%3==1 else np.eye(q)[k%q]
                p=p/p.sum(); m=(L!=U)&(rng.random(L.shape)>.25)
                if k%6==3:m[:]=False
                prior=rng.random(L.shape) if k%2 else rng.choice([0.,.5,1.],size=L.shape)
                cost=np.ones_like(L) if k%2 else rng.choice([.5,1.,2.,3.],size=L.shape)
                f=tuple(range(n)); sub=tuple(map(int,rng.permutation(n)[:max(1,n-1)]))
                a,b=map(int,rng.choice(n,2,replace=n==1)); a2,b2=map(int,rng.choice(sub,2,replace=len(sub)==1))
                pairs=(BudgetPair(f,a,b,.6),BudgetPair(sub,a2,b2,.4),BudgetPair(f,b,a,0.))
                got=binary_acquisition(L,U,p,rho,pairs,m,prior,cost=cost,cache_size=1 if k==0 else 4096)
                ref=exhaustive_oracle(L,U,p,rho,pairs,m,prior,cost)
                if got['cell']!=ref['cell'] or not np.array_equal(got['eligible'],ref['eligible']): raise AssertionError(('choice/mask',rho,n,q,k,got['cell'],ref['cell']))
                for field in ('objective','active_weight','certified_weight','reference_weight'):
                    err=abs(got[field]-ref[field]); max_obj_err=max(max_obj_err,err)
                    if err>1e-9: raise AssertionError((field,err))
                if ref['eligible'].any():
                    for field in ('gain','cert_gain'):
                        err=float(np.nanmax(abs(got[field]-ref[field])))
                        if field=='gain':max_gain_err=max(max_gain_err,err)
                        else:max_cert_err=max(max_cert_err,err)
                        if err>1e-9: raise AssertionError((field,rho,n,q,k,err))
                cases+=1; outcomes+=ref['outcomes']; completions+=ref['completions']; cell_checks+=int(ref['eligible'].sum())
                if got['cell'] is None:none+=1
                else:
                    selected+=1
                    if got['gain'][got['cell']]>TIE:positive_gain+=1
                    else:zero_gain+=1
                classes.update({key:v for key,v in got['stats'].items() if key in ('kernel_calls','logical_outcome_budget_evaluations')})
    # reject fractional endpoints and incorrectly eligible already-scored cells
    rejection=0
    L=np.array([[0.,0.],[1.,0.]]); U=np.ones_like(L); p=np.ones(2)/2; pairs=(BudgetPair((0,1),0,1,1.),)
    for badL,badM in [(L+.25,L!=U),(L,np.ones_like(L,dtype=bool))]:
        try:binary_acquisition(badL,U,p,.5,pairs,badM,np.zeros_like(L))
        except ValueError:rejection+=1
        else:raise AssertionError('invalid input accepted')
    # Synthetic large explicit lattice: few reward-box classes, no empirical data.
    n,q=6561,16; patterns=rng.integers(0,3,size=(7,q)); x=patterns[np.arange(n)%7].copy()
    x[0,:]=0; x[1,:]=1; L=(x==2).astype(float); U=(x!=0).astype(float)
    pairs=tuple(BudgetPair(tuple(range(k)),1,0,1/3) for k in (729,2187,n))
    m=L!=U; prior=rng.random(L.shape); p=np.ones(q)/q
    start=time.perf_counter(); large=binary_acquisition(L,U,p,.5,pairs,m,prior); sec=time.perf_counter()-start
    return dict(status='synthetic_binary_acquisition_probe_passed',seed=20261209,synthetic_cases=cases,
                exhaustive_completion_matrices_across_cases=completions,exhaustive_outcome_budget_checks=outcomes,
                eligible_cell_score_checks=cell_checks,choice_matches=cases,selected_cases=selected,positive_gain_cases=positive_gain,
                zero_or_tiny_gain_cases=zero_gain,no_selection_cases=none,max_gain_error=max_gain_err,max_certification_gain_error=max_cert_err,
                max_objective_or_weight_error=max_obj_err,invalid_input_rejections=rejection,small_case_stats=dict(classes),
                large_synthetic_smoke=dict(rows=n,tasks=q,budgets=3,cell=large['cell'],eligible_cells=int(large['eligible'].sum()),seconds=sec,stats=large['stats']),
                certificate_source_sha256=PIN,model_calls=0,experiment_data_used=False,
                scope='Synthetic exhaustive oracle comparison; large case is a compressed-class smoke test only, not a dense timing comparison. No statistical, downstream, or acquisition-optimality guarantee. Conditional on resolved binary observation; prior is heuristic.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    report=self_test(); data=json.dumps(report,indent=2,allow_nan=False)+'\n'
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(data); print(data,end='')
