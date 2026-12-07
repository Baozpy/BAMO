"""Step 27A.4: finite-support BAMO allocator with an explicit acquisition ledger.

No reward oracle, inference client, heldout panel or file access is accepted by
this module. A caller reserves one cell, performs the paid acquisition and
settles it with genuine evidence. Every reservation consumes one logical call.
A failed/ambiguous observation can never be silently retried. The in-memory
state is not a crash-durable execution journal; the experiment driver must
persist requests/observations before external model calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from .utility_proposal import (
    _arms, _feasible, _targets, anchor_predictions, coverage_reference,
    predicted_robust_regret, singleton_anchor_bounds, target_uniform_weights,
)
from .reference_certificate import reference_relative_certificate
from .counterfactual_acquisition import BudgetPair, reference_directed_acquisition

TIE = 1e-10
MARGIN = 1e-8


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _readonly(x):
    out = np.array(x, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class BudgetDecision:
    budget: int
    weight: float
    feasible: tuple[int, ...]
    reference: int
    proposal: int
    selected: int
    proposal_bound: float
    selected_bound: float
    predicted_gain: float
    certified_count: int
    reason: str


@dataclass(frozen=True)
class AcquisitionRequest:
    sequence: int
    row: int
    task: int
    allocation: str
    phase: str
    reason: str
    expected_reduction: float | None = None
    expected_new_certified_weight: float | None = None


@dataclass(frozen=True)
class Observation:
    request: AcquisitionRequest
    lower: float
    upper: float
    status: str


@dataclass(frozen=True)
class AllocatorView:
    arms: tuple[str, ...]
    costs: np.ndarray
    targets: np.ndarray
    p: np.ndarray
    rho: float
    lower: np.ndarray
    upper: np.ndarray
    attempted: np.ndarray
    eligible: np.ndarray
    prior: np.ndarray
    decisions: tuple[BudgetDecision, ...]
    pairs: tuple[BudgetPair, ...]
    calls_used: int
    calls_remaining: int


class BudgetAllocator:
    """One fixed support panel, finite D/L/M pool, shared logical-call cap.

    All 3q singleton anchors must exist in the supplied pool. They are paid
    even when outside every deployment budget. Deployment rows are exactly
    cost-feasible pool rows. Budget weights default to equal; supply explicit
    byte-width weights for a cross-budget integral. Zero-weight budgets are
    reported but do not drive additional acquisition. The reference is fixed
    using only costs/arm names, or explicit predeclared feasible indices.
    """
    def __init__(self, arms, costs, budgets, targets, max_calls, *,
                 weights=None, p=None, rho=.5, references=None,
                 margin=MARGIN, cache_size=4096):
        A = _arms(arms)
        B = tuple(budgets)
        if not B or any(not _integer(b) for b in B) or len(set(B)) != len(B):
            raise ValueError('Budgets must be a nonempty sequence of distinct integer byte caps')
        self.arms = A
        self.costs = _readonly(_feasible(A, costs, B[0])[1])
        self.budgets = tuple(map(int, B))
        self.targets = _readonly(_targets(targets, len(A[0])))
        n, q = len(A), len(self.targets)
        if not _integer(max_calls) or max_calls < 3*q:
            raise ValueError('Logical call cap must pay for all 3q singleton anchors')
        self.max_calls = int(max_calls)
        w = np.ones(len(B))/len(B) if weights is None else np.asarray(weights, float)
        prob = target_uniform_weights(self.targets) if p is None else np.asarray(p, float)
        if (w.shape != (len(B),) or not np.isfinite(w).all() or np.any(w < 0)
                or abs(w.sum()-1) > 1e-12 or prob.shape != (q,)
                or not np.isfinite(prob).all() or np.any(prob < 0) or abs(prob.sum()-1) > 1e-12
                or not np.isfinite(rho) or not 0 <= rho <= 1
                or not np.isfinite(margin) or not 0 < margin <= 1
                or not _integer(cache_size) or cache_size < 1):
            raise ValueError('Invalid weights, risk, margin or cache size')
        self.weights = _readonly(w/w.sum())
        self.p = _readonly(prob/prob.sum())
        self.rho, self.margin, self.cache_size = float(rho), float(margin), int(cache_size)
        self.feasible = tuple(tuple(map(int,_feasible(A,self.costs,b)[2])) for b in B)
        refs = tuple(coverage_reference(A,self.costs,b) for b in B) if references is None else tuple(references)
        if len(refs) != len(B) or any(not _integer(r) or r not in f for r,f in zip(refs,self.feasible)):
            raise ValueError('References must be predeclared feasible row indices')
        self.references = tuple(map(int,refs))
        ix = {a:i for i,a in enumerate(A)}
        anchors = []
        for j,t in enumerate(self.targets):
            for k in 'DLM':
                a = 'D'*int(t)+k+'D'*(len(A[0])-int(t)-1)
                if a not in ix:
                    raise ValueError('Missing paid singleton anchor: '+a)
                anchors.append((ix[a],j))
        self.anchors = tuple(anchors)
        self._L = np.zeros((n,q)); self._U = np.ones((n,q))
        self._attempted = np.zeros((n,q),bool)
        self._ledger = []
        self._pending = None
        self._exposure = np.zeros(n)
        for f,weight in zip(self.feasible,self.weights):
            self._exposure[list(f)] += weight
        self._eligible_rows = self._exposure > 0
        self._decision_cache = None
        self._last_acquisition_stats = None

    @property
    def calls_used(self):
        return len(self._ledger) + int(self._pending is not None)

    @property
    def calls_remaining(self):
        return self.max_calls - self.calls_used

    @property
    def pending(self):
        return self._pending

    @property
    def ledger(self):
        return tuple(self._ledger)

    @property
    def calibration_complete(self):
        return self._pending is None and all(self._attempted[i,j] for i,j in self.anchors)

    @property
    def last_acquisition_stats(self):
        return None if self._last_acquisition_stats is None else dict(self._last_acquisition_stats)

    def _settled(self):
        if self._pending is not None:
            raise RuntimeError('Settle the reserved acquisition before proceeding')

    def evidence(self):
        """Detached read-only arrays, including a distinct attempt mask."""
        return tuple(_readonly(a) for a in (self._L,self._U,self._attempted))

    def _eligible(self):
        return (~self._attempted) & self._eligible_rows[:,None]

    def view(self):
        """Only revealed support evidence; no oracle or heldout input."""
        self._settled()
        if not self.calibration_complete:
            raise RuntimeError('Complete the paid singleton calibration first')
        if self._decision_cache is None:
            al,au = singleton_anchor_bounds(self.arms,self.targets,self._L,self._U)
            P = anchor_predictions(self.arms,self.targets,self._L,self._U,al,au)
            decisions, pairs = [], []
            for budget,w,f,b in zip(self.budgets,self.weights,self.feasible,self.references):
                farr = np.asarray(f,dtype=np.intp)
                bi = f.index(b)
                r = predicted_robust_regret(P[farr],self.p,self.rho)
                tied = np.flatnonzero(r <= r.min()+TIE)
                ai = bi if bi in tied else min(tied,key=lambda i:(int(self.costs[f[i]]),self.arms[f[i]]))
                d = reference_relative_certificate(self._L[farr],self._U[farr],self.p,self.rho,bi)
                certified = np.flatnonzero(d <= -self.margin)
                # Preserve all certified challengers, even if the new point
                # proposal is not yet certified. Re-rank only within the set.
                if len(certified):
                    best = r[certified].min()
                    tied_cert = certified[r[certified]<=best+TIE]
                    si = min(tied_cert,key=lambda i:(float(d[i]),int(self.costs[f[i]]),self.arms[f[i]]))
                    reason = 'strict_support_improvement'
                else:
                    si = bi
                    reason = 'reference_proposed' if ai == bi else 'fallback'
                a,s = f[ai],f[si]
                decisions.append(BudgetDecision(budget,float(w),f,b,a,s,float(d[ai]),float(d[si]),
                    float(r[bi]-r[ai]),len(certified),reason))
                pairs.append(BudgetPair(f,a,b,float(w)))
            self._decision_cache = (P,tuple(decisions),tuple(pairs))
        P,decisions,pairs = self._decision_cache
        L,U,attempted = self.evidence()
        return AllocatorView(self.arms,_readonly(self.costs),_readonly(self.targets),_readonly(self.p),self.rho,
            L,U,attempted,_readonly(self._eligible()),_readonly(P),decisions,pairs,self.calls_used,self.calls_remaining)

    def decisions(self):
        return self.view().decisions

    def _explore(self, eligible):
        # Exposure-weighted support coverage, independent of hidden rewards.
        # Tie-break by fewest row attempts, fewest task attempts, row-major.
        score = self._exposure[:,None]*self.p[None,:]
        best = np.max(score[eligible])
        candidates = np.argwhere(eligible & (score >= best-TIE))
        row_counts = self._attempted.sum(axis=1)
        task_counts = self._attempted.sum(axis=0)
        return tuple(map(int,min(candidates,key=lambda x:(row_counts[x[0]],task_counts[x[1]],x[0],x[1]))))

    def next_request(self, selector: Callable[[AllocatorView],tuple[int,int]] | None = None):
        """Reserve one paid call, or None if cap/eligible set exhausted.

        Optional external selector replaces ONLY post-anchor acquisition, so
        matched baseline selectors share calibration, proposal and deployment.
        It receives a detached support-only view and must choose an eligible
        cell. It cannot end the run early. No selector is invoked for anchors.
        """
        self._settled()
        if self.calls_remaining <= 0:
            return None
        phase, reason, gain, cert_gain = 'anchor','paid_singleton',None,None
        self._last_acquisition_stats = None
        cell = next(((i,j) for i,j in self.anchors if not self._attempted[i,j]),None)
        if cell is None:
            phase = 'adaptive'
            eligible = self._eligible()
            if not eligible.any():
                return None
            v = self.view()
            if selector is not None:
                cell = selector(v)
                reason = 'external_selector'
            else:
                pick = reference_directed_acquisition(v.lower,v.upper,v.p,v.rho,v.pairs,v.eligible,v.prior,
                        margin=self.margin,cache_size=self.cache_size)
                self._last_acquisition_stats = dict(pick.stats)
                cell = pick.cell
                if cell is None:
                    cell = self._explore(eligible)
                    reason = 'coverage_exploration:'+pick.reason
                else:
                    reason = 'reference_directed:'+pick.reason
                    gain = pick.expected_reduction
                    cert_gain = pick.expected_new_certified_weight
            if (not isinstance(cell,(tuple,list,np.ndarray)) or len(cell)!=2 or
                any(not _integer(k) for k in cell) or not 0<=cell[0]<len(self.arms) or
                not 0<=cell[1]<len(self.targets) or not eligible[cell[0],cell[1]]):
                raise ValueError('Selector must return an eligible never-attempted cell')
        i,j = map(int,cell)
        req = AcquisitionRequest(self.calls_used+1,i,j,self.arms[i],phase,reason,gain,cert_gain)
        self._attempted[i,j] = True  # reservation charges the call BEFORE inference
        self._pending = req
        self._decision_cache = None
        return req

    def observe(self, request, lower, upper, *, status='scored'):
        """Settle exactly the outstanding reservation with genuine bounds.

        Full ambiguity/failed/interrupted/context-flagged all retain [0,1].
        Invalid settlement does not refund the reserved call; use abandon().
        """
        if self._pending is None or request != self._pending:
            raise ValueError('Observation must match the pending reservation')
        lo,hi = float(lower),float(upper)
        if (not np.isfinite(lo) or not np.isfinite(hi) or not 0<=lo<=hi<=1 or
                status not in ('scored','uncertain','failed','interrupted','context_flagged') or
                (status != 'scored' and (lo,hi)!=(0.,1.))):
            raise ValueError('Invalid evidence interval or acquisition status')
        i,j = request.row,request.task
        self._L[i,j],self._U[i,j] = lo,hi
        obs = Observation(request,lo,hi,status)
        self._ledger.append(obs)
        self._pending = None
        self._decision_cache = None
        return obs

    def abandon(self, request, *, status='interrupted'):
        if status not in ('failed','interrupted','context_flagged','uncertain'):
            raise ValueError('Abandonment must retain a full uncertainty interval')
        return self.observe(request,0.,1.,status=status)
