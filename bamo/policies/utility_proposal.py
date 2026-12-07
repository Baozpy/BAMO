"""Step 27A.2: budget-feasible reference and anchor-guided utility proposal.

Prediction is a decision heuristic, never a reward enclosure. The caller must
supply genuine evidence bounds for any subsequent reference certificate.
Only fixed support task targets, costs, and revealed reward intervals enter.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

QUALITIES = 'DLM'
TIE = 1e-10


def _arms(arms):
    arms = tuple(arms)
    if (not arms or not all(isinstance(a, str) and a for a in arms)
            or len(set(arms)) != len(arms)
            or len({len(a) for a in arms}) != 1
            or any(set(a) - set(QUALITIES) for a in arms)):
        raise ValueError('Expected unique equal-length D/L/M allocations')
    return arms


def _bounds(lower, upper, shape):
    L, U = np.asarray(lower, float), np.asarray(upper, float)
    if (L.shape != shape or U.shape != shape or not np.isfinite(L).all()
            or not np.isfinite(U).all() or not np.all((0 <= L) & (L <= U) & (U <= 1))):
        raise ValueError('Invalid reward bounds')
    return L, U


def _targets(targets, m):
    t = np.asarray(targets)
    if t.ndim != 1 or t.size == 0 or t.dtype.kind not in 'iu' or np.any((t < 0) | (t >= m)):
        raise ValueError('Support targets must be zero-based integer image indices')
    return t.astype(np.intp, copy=False)


def target_uniform_weights(targets):
    """Uniform mass per represented image, then uniform within its probes."""
    t = np.asarray(targets)
    if t.ndim != 1 or t.size == 0 or t.dtype.kind not in 'iu' or np.any(t < 0):
        raise ValueError('Invalid support targets')
    _, inv, counts = np.unique(t, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[inv])


def singleton_anchor_bounds(arms, targets, lower, upper):
    """Extract q x 3 anchor intervals from full-pool revealed evidence.

    If a singleton is absent from a restricted pool, leave [0,1]. External
    paid calibration can instead be passed explicitly to propose().
    """
    A = _arms(arms); m = len(A[0]); t = _targets(targets, m)
    L, U = _bounds(lower, upper, (len(A), len(t)))
    ix = {a: i for i, a in enumerate(A)}
    lo, hi = np.zeros((len(t), 3)), np.ones((len(t), 3))
    for j, i in enumerate(t):
        for k, s in enumerate(QUALITIES):
            a = 'D'*i + s + 'D'*(m-i-1)
            if a in ix:
                lo[j,k], hi[j,k] = L[ix[a],j], U[ix[a],j]
    return lo, hi


def _feasible(arms, costs, budget):
    A = _arms(arms); c = np.asarray(costs)
    if (c.shape != (len(A),) or c.dtype.kind not in 'iu' or np.any(c < 0)
            or not isinstance(budget, (int, np.integer)) or isinstance(budget, (bool, np.bool_)) or budget < 0):
        raise ValueError('Costs and budget must be nonnegative integer bytes')
    f = np.flatnonzero(c <= budget)
    if not len(f) or 'D'*len(A[0]) not in {A[i] for i in f}:
        raise ValueError('No feasible all-D reference; fixed history text may exceed budget')
    return A, c, f


def coverage_reference(arms, costs, budget):
    """Predeclared quality-coverage baseline, independent of all rewards.

    All-L if feasible; otherwise maximum-count feasible D/L arm, breaking
    ties by byte cost then lexicographic name. Never invent a missing arm.
    All-D must be feasible. M arms are challengers, not reference upgrades.
    """
    A, c, f = _feasible(arms, costs, budget)
    return int(min((i for i in f if 'M' not in A[i]),
                   key=lambda i: (-A[i].count('L'), int(c[i]), A[i])))


def anchor_predictions(arms, targets, lower, upper, anchor_lower, anchor_upper):
    """Anchor midpoint projected onto genuine cell intervals.

    Exact observations override prediction; a [0,1] interval gives no new
    information. Partial observations constrain only the prediction here.
    Never modifies lower/upper or claims that the prediction is correct.
    """
    A = _arms(arms); t = _targets(targets, len(A[0])); q = len(t)
    L, U = _bounds(lower, upper, (len(A), q))
    al, au = _bounds(anchor_lower, anchor_upper, (q, 3))
    # Detect inconsistent external singleton evidence if an anchor is present.
    ix = {a: i for i,a in enumerate(A)}
    m = len(A[0])
    for j,i in enumerate(t):
        for k,s in enumerate(QUALITIES):
            a = 'D'*i + s + 'D'*(m-i-1)
            if a in ix and max(L[ix[a],j], al[j,k]) > min(U[ix[a],j], au[j,k]):
                raise ValueError('External singleton interval conflicts with cell evidence')
    k = np.array([[QUALITIES.index(a[i]) for i in t] for a in A], dtype=np.intp)
    pred = ((al + au)/2)[np.arange(q)[None,:], k]
    return np.clip(pred, L, U)


def predicted_robust_regret(predictions, p, rho):
    """All feasible row regrets under point predictions in O(nq) time."""
    P, p = np.asarray(predictions, float), np.asarray(p, float)
    if (P.ndim != 2 or min(P.shape) < 1 or p.shape != (P.shape[1],)
            or not np.isfinite(P).all() or not np.all((0 <= P) & (P <= 1))
            or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum()-1)>1e-12
            or not np.isfinite(rho) or not 0 <= rho <= 1):
        raise ValueError('Invalid point rewards or robust weights')
    p = p / p.sum()
    V = (1-rho)*(P@p)[:,None] + rho*P
    return (V.max(axis=0)-V).max(axis=1)


@dataclass(frozen=True)
class ProposalDecision:
    reference: int
    proposal: int
    feasible: tuple[int, ...]
    predicted_reference_regret: float
    predicted_proposal_regret: float
    predicted_gain: float


def propose(arms, costs, budget, targets, lower, upper, anchor_lower, anchor_upper,
            p, rho=.5, *, reference=None):
    """Return original-pool indices, never indices into a sorted prefix.

    A caller may use another predeclared feasible reference. Default uses
    coverage_reference. Minimize predicted robust regret, favor reference
    among tied best arms, then cost/name. No uncertainty guarantee here.
    """
    A, c, f = _feasible(arms, costs, budget)
    if reference is None:
        b = coverage_reference(A, c, budget)
    else:
        if (not isinstance(reference, (int, np.integer)) or isinstance(reference,(bool,np.bool_)) or reference not in f):
            raise ValueError('Reference must be feasible')
        b = int(reference)
    P = anchor_predictions(A, targets, lower, upper, anchor_lower, anchor_upper)
    r = predicted_robust_regret(P[f], p, rho)
    best = float(r.min()); tied = f[r <= best+TIE]
    a = int(b if b in tied else min(tied, key=lambda i:(int(c[i]), A[i])))
    rb, ra = float(r[np.flatnonzero(f==b)[0]]), float(r[np.flatnonzero(f==a)[0]])
    return ProposalDecision(b, a, tuple(map(int,f)), rb, ra, rb-ra)
