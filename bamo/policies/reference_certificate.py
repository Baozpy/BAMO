"""Step 27A core: signed reference-relative robust regret certificate.

This module operates on ONE budget-feasible finite action set and ONE fixed
support task panel. L/U must be valid reward bounds, not predicted envelopes.
No inference, training, task transfer, or file access during certification.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _inputs(lower, upper, p, rho, reference):
    L, U, p = (np.asarray(x, dtype=float) for x in (lower, upper, p))
    if (L.ndim != 2 or U.shape != L.shape or min(L.shape) < 1
            or p.shape != (L.shape[1],) or not np.isfinite(L).all()
            or not np.isfinite(U).all() or not np.isfinite(p).all()
            or not np.all((0 <= L) & (L <= U) & (U <= 1))
            or np.any(p < 0) or abs(p.sum() - 1) > 1e-12
            or not np.isfinite(rho) or not 0 <= rho <= 1
            or not isinstance(reference, (int, np.integer))
            or not 0 <= reference < len(L)):
        raise ValueError('Invalid finite reward box, nominal weights, rho or reference')
    # Normalize accepted floating-point probability vectors so capped sums
    # and direct projections use the same nominal distribution.
    return L, U, p / p.sum(), float(rho), int(reference)


def reference_relative_certificate(lower, upper, p, rho, reference):
    """Return signed D(a,b)=max_R [r(a;R)-r(b;R)] for fixed b.

    Exact in real arithmetic for an independent box. Negative values mean
    uniform strict improvement over b on the support panel. Unlike an
    absolute excess certificate, do NOT clamp negative values to zero.
    Time O(n*q*log(q+1)), workspace O(n*q) for a fixed reference.
    """
    L, U, p, rho, b = _inputs(lower, upper, p, rho, reference)
    n, q = L.shape
    alpha = 1 - rho
    project = lambda x: alpha * (x @ p)[..., None] + rho * x
    if n == 1:
        return np.zeros(1)
    if np.array_equal(L, U):
        x = project(L)
        r = (x.max(axis=0) - x).max(axis=1)
        return r - r[b]

    # For a != b: set R_a=L_a, R_b=U_b. All nonactive competitors
    # take lower bounds. c is the active numerator competitor.
    A = L - U[b]
    D = U - U[b]
    lower_witness = project(A).max(axis=1)
    lower_witness[b] = 0.0  # comparator's self witness
    top = int(lower_witness.argmax())
    kb = max(0., float(lower_witness[top]))
    other = lower_witness.copy()
    other[top] = -np.inf
    K = np.full(n, kb)
    K[top] = max(0., float(other.max()))

    # Maximize over R_c. Piecewise linear capped mean and root of g(t)=K.
    order = np.argsort(D, axis=1, kind='stable')
    T = np.take_along_axis(D, order, axis=1)
    P = p[order]
    mass = np.cumsum(P, axis=1)
    capped = np.cumsum(P*T, axis=1) + T * np.maximum(0., 1-mass)
    f = alpha*capped + rho*T
    if q == 1:
        root = T[:, 0]
    else:
        j = np.sum(f < K[:, None], axis=1)
        hi = np.clip(j, 1, q-1)
        lo = hi - 1
        ix = np.arange(n)
        tl, th, fl, fh = T[ix, lo], T[ix, hi], f[ix, lo], f[ix, hi]
        ratio = np.divide(K-fl, fh-fl, out=np.zeros(n), where=fh > fl)
        root = np.where(j == 0, T[:, 0], np.where(j == q, T[:, -1],
                        tl + np.clip(ratio, 0, 1)*(th-tl)))
    t0 = np.maximum(root, A.max(axis=1))
    t = np.maximum(t0[:, None], D)
    base = np.minimum(D, t0[:, None]) @ p
    at_D = np.empty_like(D)
    np.put_along_axis(at_D, order, capped, axis=1)
    mean = alpha * np.maximum(base[:, None], at_D)
    correction = mean + rho*D - np.maximum(K[:, None], mean+rho*t)
    correction[b] = -kb  # c=b, fixed rather than free

    # Exclude c=a from the nonself witness. Preserve the c=a self
    # witness separately: its signed value is -kb, not zero.
    best_id = correction.argmax(axis=0)
    best = correction.max(axis=0)
    second = np.where(np.arange(n)[:, None] == best_id[None, :],
                      -np.inf, correction).max(axis=0)
    chosen = np.where(np.arange(n)[:, None] == best_id[None, :], second, best)
    out = np.maximum(-kb, (project(U[b]-L)+chosen).max(axis=1))
    out[b] = 0.0
    return out


@dataclass(frozen=True)
class GateDecision:
    proposal: int
    reference: int
    selected: int
    signed_bound: float
    reason: str


def reference_gate(lower, upper, p, rho, reference, proposal, *, margin=1e-8):
    """Accept only computed D <= -margin, otherwise keep reference.

    Caller must supply a predeclared feasible reference and a proposal that
    does not use evaluation rewards. Margin is a numerical guard, NOT a
    formal floating-point enclosure. The guarantee is conditional on valid
    bounds and applies only to the same finite support panel and action set.
    """
    d = reference_relative_certificate(lower, upper, p, rho, reference)
    if (not isinstance(proposal, (int, np.integer)) or not 0 <= proposal < len(d)
            or not np.isfinite(margin) or margin <= 0):
        raise ValueError('Invalid proposal or numerical margin')
    proposal, reference = int(proposal), int(reference)
    if proposal == reference:
        return GateDecision(proposal, reference, reference, 0., 'reference_proposed')
    v = float(d[proposal])
    accept = v <= -margin
    return GateDecision(proposal, reference, proposal if accept else reference,
                        v, 'strict_support_improvement' if accept else 'fallback')


def _lp(L, U, p, rho, b):
    """Independent signed full-box LP. Only used in tests."""
    from scipy.optimize import linprog
    n,q = L.shape
    W = (1-rho)*p[None,:]+rho*np.eye(q)
    def witnesses(a):
        v=[]
        for c in range(n):
            for w in W:
                x=np.zeros((n,q)); x[c]+=w; x[a]-=w; v.append(x.ravel())
        return np.unique(v,axis=0)
    vb=witnesses(b)
    out=[]
    for a in range(n):
        if a==b:
            out.append(0.); continue
        best=-np.inf
        for u in witnesses(a):  # include the zero/self witness
            res=linprog(np.r_[np.zeros(n*q),-1.],
                        A_ub=np.column_stack((vb-u,np.ones(len(vb)))),
                        b_ub=np.zeros(len(vb)),
                        bounds=list(zip(L.ravel(),U.ravel()))+[(None,None)],method='highs')
            if not res.success: raise RuntimeError(res.message)
            best=max(best,-res.fun)
        out.append(best)
    return np.array(out)


def self_test(h11_path=None):
    import hashlib, importlib.util, json
    from pathlib import Path
    rng=np.random.default_rng(20261205)
    cases=0; lp_values=0; max_error=0.; cross=0; cross_error=0.; negatives=0
    h11=None
    if h11_path is not None:
        path=Path(h11_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != '881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31':
            raise ValueError('H11d.1 solver hash mismatch')
        spec=importlib.util.spec_from_file_location('h11_pinned',path)
        h11=importlib.util.module_from_spec(spec); spec.loader.exec_module(h11)
    def check(ok):
        if not ok: raise AssertionError('Reference certificate self-test failed')
    for rho in (0.,.25,.5,1.):
        for n,q in ((1,1),(2,1),(2,3),(3,2),(4,3)):
            for mode in ('continuous','exact','discrete','unknown','duplicate'):
                p=rng.random(q);p/=p.sum()
                L=rng.random((n,q)); U=L+(1-L)*rng.random((n,q))
                if mode=='exact': U=L.copy()
                if mode=='discrete':
                    L=np.round(2*L)/2; U=np.maximum(L,np.round(2*U)/2);p=np.eye(q)[0]
                if mode=='unknown': L[:]=0;U[:]=1
                if mode=='duplicate': L[-1]=L[0];U[-1]=U[0]
                cols=[]
                for b in range(n):
                    got=reference_relative_certificate(L,U,p,rho,b)
                    ref=_lp(L,U,p,rho,b)
                    err=float(np.max(abs(got-ref)));max_error=max(max_error,err)
                    check(err<1e-8);lp_values+=n;negatives+=int(np.sum(got < -1e-8))
                    R=L+(U-L)*rng.random(L.shape)
                    actual=reference_relative_certificate(R,R,p,rho,b)
                    check(np.all(actual<=got+1e-8))
                    l=L.copy();u=U.copy();l[0,0]=u[0,0]=R[0,0]
                    check(np.all(reference_relative_certificate(l,u,p,rho,b)<=got+1e-8))
                    cols.append(got)
                if h11 is not None:
                    old=h11.solve(L,U,p,rho)[0]
                    err=float(np.max(abs(np.max(cols,axis=0)-old)));cross_error=max(cross_error,err)
                    check(err<1e-8);cross+=1
                cases+=1
    p=np.array([.5,.5]); L=np.array([[0.,0.],[1.,1.]])
    check(reference_gate(L,L,p,.5,0,1).selected==1)
    check(reference_gate(L,L,p,.5,1,0).selected==1)
    check(reference_gate(np.zeros_like(L),np.ones_like(L),p,.5,0,1).selected==0)
    print(json.dumps(dict(status='self_test_passed',synthetic_matrices=cases,
                          signed_lp_value_checks=lp_values,max_lp_error=max_error,
                          negative_signed_values=negatives,h11_cross_checks=cross,
                          max_h11_error=cross_error,model_calls=0),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['self-test'])
    parser.add_argument('--h11',help='Optional pinned H11d.1 source for cross-check')
    args=parser.parse_args();self_test(args.h11)
