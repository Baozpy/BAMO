"""Synthetic exact-arithmetic theory audit. Requires the two pinned Step 29B probes.
No experimental inputs, model inference, or core modifications.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np

PINS = {'probe_step29b_binary_certificate.py':'4aeccac0f21229ca1d7b457c2ae12cbc60b0aa0d1641b02e31c31abb51bb3b4a',
        'probe_step29b_binary_acquisition.py':'ed4cd1847d7cd45b33531b84594290aa48825d32e87a99c237adb77f0d334863'}
for name, digest in PINS.items():
    if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Pinned source mismatch: {name}')
from probe_step29b_binary_certificate import binary_certificate
from probe_step29b_binary_acquisition import binary_acquisition, BudgetPair
MARGIN=F(1,100_000_000)
TOL=1e-10

def enc(x):
    if isinstance(x,F): return {'exact':str(x),'value':float(x)}
    if isinstance(x,dict): return {k:enc(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [enc(v) for v in x]
    return x

class Oracle:
    def __init__(self,L,U,a=0,b=1):
        self.L=np.asarray(L,dtype=int); self.U=np.asarray(U,dtype=int)
        self.a=a; self.b=b; self.q=self.L.shape[1]; self.n=len(self.L)
        self.cells=tuple(map(tuple,np.argwhere(self.L!=self.U).tolist())); self.m=len(self.cells)
        if self.m>12: raise ValueError('synthetic oracle cap')
        self.bits=tuple(itertools.product((0,1),repeat=self.m)); self.values={}
        for bits in self.bits:
            R=self.L.copy()
            for (i,j),v in zip(self.cells,bits): R[i,j]=v
            # Exact scaled utilities: W_j = (1/(2q))*1 + (1/2)*e_j.
            V=R.sum(axis=1)[:,None]+self.q*R
            reg=(V.max(axis=0)-V).max(axis=1)
            self.values[bits]=F(int(reg[a]-reg[b]),2*self.q)
        self.empty=(-1,)*self.m
        self.solver_checks=0; self.gain_checks=0
    def completions(self,s):
        return [v for bits,v in self.values.items() if all(z==-1 or z==y for z,y in zip(s,bits))]
    @lru_cache(None)
    def bound(self,s): return max(self.completions(s))
    def deficit(self,s): return max(F(0),self.bound(s)+MARGIN)
    def branch(self,s,i,y):
        assert s[i]==-1
        return s[:i]+(y,)+s[i+1:]
    def gain(self,s,i):
        return self.deficit(s)-sum((self.deficit(self.branch(s,i,y)) for y in (0,1)),F(0))/2
    def bounds(self,s):
        L=self.L.copy(); U=self.U.copy()
        for (i,j),v in zip(self.cells,s):
            if v!=-1: L[i,j]=U[i,j]=v
        return L,U
    def verify_state(self,s):
        L,U=self.bounds(s); p=np.ones(self.q)/self.q
        d=binary_certificate(L,U,p,.5,self.b)[self.a]
        if abs(d-float(self.bound(s)))>TOL: raise AssertionError(('certificate',s,d,self.bound(s)))
        self.solver_checks+=1
        got=binary_acquisition(L,U,p,.5,(BudgetPair(tuple(range(self.n)),self.a,self.b,1.),),L!=U,np.full_like(L,.5,dtype=float))
        # The actual selector excludes already-certified pairs. No further deficit can be reduced there.
        for k,cell in enumerate(self.cells):
            if s[k]!=-1: continue
            g=self.gain(s,k)
            if self.bound(s)<=-MARGIN:
                assert g==0 and not got['eligible'][cell]
            else:
                assert got['eligible'][cell] and abs(got['gain'][cell]-float(g))<=TOL
            self.gain_checks+=1
        return None if got['cell'] is None else self.cells.index(got['cell'])
    @lru_cache(None)
    def optimal(self,s,k):
        if k==0 or -1 not in s: return self.deficit(s)
        return min(sum((self.optimal(self.branch(s,i,y),k-1) for y in (0,1)),F(0))/2 for i,v in enumerate(s) if v==-1)
    def first_value(self,s,i,k):
        return self.deficit(s)-sum((self.optimal(self.branch(s,i,y),k-1) for y in (0,1)),F(0))/2
    def greedy_terminal(self,s,k):
        if k==0 or -1 not in s: return self.deficit(s)
        i=self.verify_state(s)
        if i is None: return self.deficit(s)
        return sum((self.greedy_terminal(self.branch(s,i,y),k-1) for y in (0,1)),F(0))/2
    def all_states(self):
        for s in itertools.product((-1,0,1),repeat=self.m): self.verify_state(s)
    def info(self): return dict(L=self.L.tolist(),U=self.U.tolist(),proposal=self.a,reference=self.b,cells=self.cells,completions=len(self.bits),certificate_state_checks=self.solver_checks,acquisition_cell_checks=self.gain_checks)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    # Example 1: a and b fixed; the ordinary witness row has two unknown cells.
    o=Oracle([[1,0,0],[0,1,1],[0,0,0]],[[1,0,0],[0,1,1],[1,1,0]])
    o.all_states(); s=o.empty
    initial=o.bound(s); single=[o.gain(s,i) for i in range(2)]
    joint=o.deficit(s)-o.optimal(s,2); conditional=o.gain(o.branch(s,0,1),1)
    assert initial==F(1,3) and single==[0,0] and joint==F(1,24) and conditional==F(1,12)
    sub=dict(**o.info(),initial_bound=initial,completion_table=[{'outcome':z,'regret_difference':o.values[z]} for z in o.bits],single_gains=single,joint_expected_gain=joint,conditional_gain_after_first_one=conditional,non_submodular=True,non_adaptively_submodular=True)
    # Example 2: actual pinned greedy selector versus exact two-step adaptive DP.
    g=Oracle([[0,0,0],[0,0,0],[0,0,0]],[[0,1,0],[0,1,1],[1,1,0]])
    g.all_states(); s=g.empty; one=[g.gain(s,i) for i in range(g.m)]; first=[g.first_value(s,i,2) for i in range(g.m)]
    i=g.verify_state(s); opt=g.deficit(s)-g.optimal(s,2); greedy=g.deficit(s)-g.greedy_terminal(s,2)
    assert i==3 and one.count(max(one))==1 and greedy<opt and greedy==first[i] and opt==max(first)
    gp=dict(**g.info(),initial_bound=g.bound(s),one_step_gains=one,two_step_optimal_continuation_gains=first,greedy_first_cell=g.cells[i],optimal_first_cells=[g.cells[j] for j,v in enumerate(first) if v==opt],greedy_expected_gain=greedy,optimal_expected_gain=opt,greedy_to_optimal_ratio=greedy/opt)
    # Example 3: deterministic worst-case certification query lower bound q.
    # a=all ones, b has exactly one zero in the true completion. Before seeing it,
    # the all-ones completion is still possible. All observed-one prefixes tested.
    lb=[]; checks=0
    for q in (1,2,4,8,16,32,64):
        p=np.ones(q)/q
        for k in range(q):
            L=np.array([[1]*q,[1]*k+[0]*(q-k)]); U=np.ones_like(L)
            assert abs(binary_certificate(L,U,p,.5,1)[0])<=TOL; checks+=1
        L=np.ones((2,q),int); L[1,-1]=0; U=L.copy()
        got=binary_certificate(L,U,p,.5,1)[0]; exact=-F(q+1,2*q)
        assert abs(got-float(exact))<=TOL; checks+=1
        lb.append(dict(tasks=q,worst_case_queries=q,certificate_after_unique_zero=exact))
    report=dict(status='synthetic_binary_theory_audit_passed',source_sha256=PINS,submodularity_counterexample=sub,greedy_counterexample=gp,query_lower_bound=dict(prefix_checks=checks,instances=lb,scope='Deterministic worst case for a fixed pair with exactly one zero in reference row; not an Omega(nq) bound.'),model_calls=0,experiment_data_used=False,scope='Exact rational synthetic oracle; fixed proposal/reference; independent fair binary outcomes, resolved observations, equal acquisition costs, uniform p, rho=1/2, margin=1e-8. No claim about overall adaptive policy approximation ratio or downstream safety.')
    text=json.dumps(enc(report),indent=2); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(text+'\n'); print(text)
if __name__=='__main__': main()
