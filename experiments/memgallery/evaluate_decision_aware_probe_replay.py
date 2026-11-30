#!/usr/bin/env python3
"""Development-only LOQO replay of probe-aware cell acquisition.

Fixed support pool and robust objective; screening is charged as observations.
No target rewards enter the acquisition policy. Cached benchmark questions are
anonymous surrogate probes, NOT history-generated probes. No model calls.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

EPS = 1e-10
RHO = .5
FRACTIONS = (0., .1, .25, .5, .75, 1.)
METHODS = ('shared_budget_witness', 'anchor_witness',
           'anchor_spread_witness', 'anchor_diversity_witness')
HASHES = {'train': 'cdef8abd298112fe9be9133cfd17a6a129f3591a9d79cece97840eb700bc3c13',
          'validation': 'adc3e0c2f057c28d632fb4a974b4afe0dce54b38042b346b6faa09b85be40659'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def anchors(domain, n):
    """Zero and maximum-cost rows; one middle-cost lexical baseline.

    If that baseline equals an endpoint, choose the first nonendpoint row
    at the budget nearest the midpoint. Only cost/domain metadata is used.
    """
    check(n >= 2, 'Need at least two allocation rows')
    bmax = domain[-1][0]
    mid = min(domain, key=lambda s: (abs(s[0] - .5*bmax), s[0]))
    chosen = [0, n-1]
    if n > 2:
        # First appearance of a row in feasible sets equals its cost.
        costs = {int(i): b for b, f, _, _ in reversed(domain) for i in f}
        middle = int(mid[3])
        if middle in chosen:
            middle = min((i for i in range(n) if i not in chosen),
                         key=lambda i: (abs(costs[i] - .5*bmax), i))
        chosen.append(middle)
    return tuple(chosen)


def screening_features(L, H, domain, rows):
    """Compute bounded spread and contrast dissimilarity on revealed anchors.

    No claim of predictive accuracy: spread is a lower bound on actual range
    of each probe at each budget, not a lower bound on transfer performance.
    """
    check(np.allclose(L[list(rows)], H[list(rows)], atol=EPS, rtol=0),
          'Screening features require fully observed anchor rows')
    S = L[list(rows)]
    q = S.shape[1]
    spread = np.zeros(q)
    for _, f, w, _ in domain:
        ix = [k for k, a in enumerate(rows) if a in f]
        if ix:
            spread += w*np.ptp(S[ix], axis=0)
    # Contrast profile is invariant to query-specific additive reward shifts.
    contrasts = (S[1:] - S[0]).T
    distance = np.abs(contrasts[:, None, :] - contrasts[None, :, :]).mean(axis=2)/2
    diversity = distance.sum(axis=1)/max(1, q-1)
    check(np.all((spread >= -EPS) & (spread <= 1+EPS)), 'Invalid spread')
    check(np.all((diversity >= -EPS) & (diversity <= 1+EPS)), 'Invalid diversity')
    return spread, diversity


def weighted_select(core, L, H, domain, weight):
    """Same shared-budget witness, bounded probe multiplier; same fallback."""
    states, upper, lower, ud, ld = core.state(L, H, domain, RHO)
    score = np.zeros_like(L)
    for _, f, w, _, a, U, V, _, l in states:
        if len(f) < 2 or U-V <= core.EPS or w <= 0:
            continue
        core.witness_row(score, upper, ud, a, f, RHO, w)
        optimistic = f[l <= V+core.EPS]
        for i in optimistic:
            core.witness_row(score, lower, ld, int(i), f, RHO, w/len(optimistic))
    score *= (H-L)*weight[None, :]
    mask = H > L+core.EPS
    check(mask.any(), 'No unknown cells')
    if score.max() <= core.EPS:
        seen = ~mask
        return min(map(tuple, np.argwhere(mask)), key=lambda ij:
                   (int(seen[ij[0]].sum()), int(seen[:, ij[1]].sum()), ij))
    return tuple(np.argwhere(mask & (score >= score.max()-core.EPS))[0])


def acquire(core, shape, domain, reveal, method, fractions=FRACTIONS):
    """Policy sees only shape, cost/baseline metadata, and queried cells.

    A separate evaluator later sees the full support and held-out target.
    """
    n, q = shape
    check(q >= 1 and method in METHODS, 'Bad acquisition arguments')
    L, H = np.zeros(shape), np.ones(shape)
    aa = anchors(domain, n)
    prefix = [(i, j) for i in aa for j in range(q)] if method != METHODS[0] else []
    trace, snaps = [], []
    weights = np.ones(q)
    spread = diversity = None
    previous_gap = float('inf')
    for frac in fractions:
        target = min(n*q, math.ceil(frac*(n*q)-core.EPS))
        while len(trace) < target:
            if len(trace) < len(prefix):
                i, j = prefix[len(trace)]
                phase = 'screen'
            else:
                if prefix and spread is None:
                    spread, diversity = screening_features(L, H, domain, aa)
                    if method == 'anchor_spread_witness':
                        weights = 1+spread
                    elif method == 'anchor_diversity_witness':
                        weights = 1+.5*(spread+diversity)
                if method == METHODS[0]:
                    i, j = core.select(L, H, domain, RHO, 'shared_budget_witness')
                else:
                    i, j = weighted_select(core, L, H, domain, weights)
                phase = 'witness'
            check(H[i,j] > L[i,j]+EPS, 'Duplicate acquisition')
            reward = float(reveal(int(i), int(j)))
            check(np.isfinite(reward) and 0 <= reward <= 1, 'Invalid revealed reward')
            L[i,j] = H[i,j] = reward
            trace.append(dict(step=len(trace)+1, arm_index=int(i), probe_index=int(j),
                              phase=phase, reward=reward))
        states = core.state(L, H, domain, RHO)[0]
        gap = sum(w*max(0., U-V) for _, _, w, _, _, U, V, _, _ in states)
        check(gap <= previous_gap+1e-8, 'Nonmonotone certificate')
        previous_gap = gap
        if frac == 1.:
            check(gap < 1e-8, 'Full-acquisition gap must vanish')
        snaps.append(dict(fraction=frac, observed=len(trace),
                          screen_cells=min(len(trace),len(prefix)), states=states))
    if prefix and spread is None and len(trace) >= len(prefix):
        spread, diversity = screening_features(L, H, domain, aa)
    return snaps, trace, aa, spread, diversity


def evaluate(core, snaps, support, target):
    """Retrospective only: actual support regret and held-out nominal regret."""
    C = core.contrast(support, support, RHO)[0]
    mu = support.mean(axis=1)
    for s in snaps:
        out = dict(fraction=s['fraction'], observed=s['observed'],
                   available=support.size, screen_cells=s['screen_cells'])
        metrics = defaultdict(float)
        for b, f, w, base, a, U, V, _, _ in s['states']:
            act = float(C[a, f].max())
            opt = float(C[np.ix_(f,f)].max(axis=1).min())
            gap = max(0., U-V)
            check(act <= U+1e-8 and act-opt <= gap+1e-8, 'Certificate failure')
            held = float(target[f].max()-target[a])
            baseline = float(target[f].max()-target[base])
            vals = dict(gap=gap, actual=act, excess=act-opt, upper=U,
                        lower=V, nominal=float(mu[f].max()-mu[a]),
                        heldout_regret=held, baseline_regret=baseline,
                        excess_over_baseline=held-baseline,
                        certified_005=float(gap <= .05+EPS),
                        support_cert_below_target=float(held > U+EPS))
            for key, val in vals.items():
                metrics[key] += w*val
        out.update(metrics)
        yield out


def write_csv(path, rows):
    check(bool(rows), 'Empty output: '+str(path))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def macro(rows):
    # Mean folds within episode, then episodes within scenario, then scenarios.
    keys = ('split','method','fraction')
    cols = [k for k in rows[0] if k not in (*keys,'episode','scenario','heldout_index')]
    def reduce(data, grouping):
        bins = defaultdict(list)
        for r in data:
            bins[tuple(r[k] for k in grouping)].append(r)
        return [dict(zip(grouping, key), **{c: float(np.mean([r[c] for r in rr])) for c in cols})
                for key,rr in sorted(bins.items())]
    ep = reduce(rows, (*keys,'scenario','episode'))
    sc = reduce(ep, (*keys,'scenario'))
    return ep, sc, reduce(sc, keys)


def selftest(core):
    R = np.array([[0.,0.,.5],[.5,0.,0.],[1.,.5,1.],[.5,1.,0.]])
    domain = [(0,np.array([0]),.25,0),(1,np.array([0,1]),.25,1),
              (2,np.array([0,1,2]),.5,2),(4,np.arange(4),0.,3)]
    aa = anchors(domain, len(R))
    check(len(set(aa)) == 3 and aa[:2] == (0,3), 'Anchor test')
    for method in METHODS:
        queried = set()
        def reveal(i,j):
            check((i,j) not in queried,'Double charging'); queried.add((i,j)); return R[i,j]
        snaps, trace, _, s, d = acquire(core, R.shape, domain, reveal, method)
        check(len(trace) == R.size and len(queried) == R.size, 'Incomplete replay')
        vals = list(evaluate(core, snaps, R, R[:,0]))
        check(abs(vals[-1]['gap']) < EPS and abs(vals[-1]['excess']) < EPS, 'Exact optimum test')
        check(all(x['observed'] == math.ceil(x['fraction']*R.size-core.EPS) for x in vals), 'Budget accounting')
        if method != METHODS[0]:
            check(sum(x['phase']=='screen' for x in trace) == len(aa)*R.shape[1], 'Screening accounting')
            check(s is not None and d is not None, 'Missing features')
    # Neutral multiplier must exactly reproduce original witness selection.
    rng=np.random.default_rng(42)
    for _ in range(30):
        known=rng.random(R.shape)<.5; known[0,0]=False
        L=np.where(known,R,0.); H=np.where(known,R,1.)
        check(weighted_select(core,L,H,domain,np.ones(R.shape[1])) ==
              core.select(L,H,domain,RHO,'shared_budget_witness'), 'Neutral witness mismatch')
    # Spread bounded by exact full-pool range, shift-invariant contrast distances.
    s,d=screening_features(R,R,domain,aa)
    exact=sum(w*np.ptp(R[f],axis=0) for _,f,w,_ in domain)
    check(np.all(s <= exact+EPS),'Anchor spread not a lower bound')
    S=np.array([[.2,.3],[.4,.5],[.5,.6],[.4,.5]])
    s,d=screening_features(S,S,domain,aa)
    check(np.allclose(d,0,atol=EPS),'Shift invariance test')
    # Target evaluation may change, but trajectory is independent of it.
    print('Probe-aware replay self-tests passed: acquisition accounting, certificates, neutral witness parity, contrast invariance.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-audit',type=Path)
    p.add_argument('--validation-audit',type=Path)
    p.add_argument('--core-dir',type=Path,default=Path('results/memgallery/certified_replay_design'))
    p.add_argument('--output',type=Path)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--plan',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.core_dir.resolve()))
    import evaluate_bamo_certified_replay as core
    check(abs(core.RHO-RHO)<EPS,'Core rho changed')
    selftest(core)
    if a.self_test: return
    check(a.train_audit and a.validation_audit,'Both exact development archives required')
    for split,path in [('train',a.train_audit),('validation',a.validation_audit)]:
        check(sha(path)==HASHES[split],f'{split} audit hash mismatch')
    eps=core.load('train',a.train_audit)+core.load('validation',a.validation_audit)
    check(len(eps)==10 and len({e['scenario'] for e in eps})==9,'Development inventory changed')
    check(not ({e['scenario'] for e in eps if e['split']=='train'} &
               {e['scenario'] for e in eps if e['split']=='validation'}),'Scenario overlap')
    check(sum(e['R'].shape[1] for e in eps)==52,'Unexpected held-out fold count')
    print('Plan: 10 episodes, 52 LOQO folds, 4 methods, 6 fractions; no model calls.',flush=True)
    for e in eps:
        n,q=e['R'].shape; aa=anchors(e['domain'],n)
        print(e['split'],e['episode'],'arms=',n,'queries=',q,'anchors=',[e['arms'][i] for i in aa],
              'screen_fraction=',round(len(aa)/n,4),flush=True)
    if a.plan: return
    check(a.output and not a.output.exists(),'New --output directory required')
    rows=[]; traces=[]; profiles=[]
    for e in eps:
        R=e['R']; meta={k:e[k] for k in ('split','episode','scenario')}
        for held in range(R.shape[1]):
            support=np.delete(R,held,axis=1)
            for method in METHODS:
                info=dict(meta,heldout_index=held,method=method)
                snaps, trace, aa, spread, diversity=acquire(core,support.shape,e['domain'],
                                                            lambda i,j: support[i,j],method)
                rows.extend(dict(info,**x) for x in evaluate(core,snaps,support,R[:,held]))
                traces.extend(dict(info,**x) for x in trace)
                if method=='anchor_witness':
                    for j in range(support.shape[1]):
                        profiles.append(dict(meta,heldout_index=held,probe_index=j,
                                             anchor_arms=';'.join(e['arms'][i] for i in aa),
                                             spread=float(spread[j]),diversity=float(diversity[j])))
        print('Completed:',e['split'],e['episode'],flush=True)
    check(len(rows)==52*len(METHODS)*len(FRACTIONS),'Replay row count mismatch')
    ep,sc,summary=macro(rows)
    # Reproduce existing deterministic witness reference before interpreting results.
    # Expected values are from the previously completed LOQO experiment.
    reference={('train',.5):(.0783563,.0599795),('train',.75):(0.,.0724476),
               ('validation',.5):(.1200963,.1770254),('validation',.75):(.01823015,.1697081)}
    for r in summary:
        k=(r['split'],r['fraction'])
        if r['method']==METHODS[0] and k in reference:
            g,h=reference[k]
            check(abs(r['gap']-g)<2e-6 and abs(r['heldout_regret']-h)<2e-6,
                  f'Existing witness reference mismatch {k}: {r["gap"]}, {r["heldout_regret"]}')
    a.output.mkdir(parents=True)
    write_csv(a.output/'replay.csv',rows);write_csv(a.output/'acquisition_trace.csv',traces)
    write_csv(a.output/'screening_profiles.csv',profiles)
    write_csv(a.output/'episode_summary.csv',ep);write_csv(a.output/'scenario_summary.csv',sc)
    write_csv(a.output/'summary.csv',summary)
    cfg=dict(protocol='bamo-probe-aware-acquisition-development-v1',rho=RHO,
             fractions=FRACTIONS,methods=METHODS,archive_sha256=HASHES,
             core_sha256=sha(Path(core.__file__)),script_sha256=sha(Path(__file__)),
             scope='LOQO on cached benchmark-derived anonymous support probes; not history-generated deployment evaluation',
             budget='unique revealed reward cells; all anchor observations charged',
             selection='fixed support pool; anchor prefix followed by witness, weights 1 or 1+spread or 1+0.5*(spread+diversity)',
             model_calls=0,test_accessed=False,reference_reproduced=True,
             output_hashes={f.name:sha(f) for f in a.output.iterdir() if f.is_file()})
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('\n=== MACRO SUMMARY (matched observation fractions) ===')
    for r in summary:
        if r['fraction'] in (.25,.5,.75,1.):
            print(f'{r["split"]:10s} {r["method"]:25s} {r["fraction"]:.2f} '
                  f'gap={r["gap"]:.6f} excess={r["excess"]:.6f} '
                  f'heldout={r["heldout_regret"]:.6f} baseline={r["baseline_regret"]:.6f}')
    print('Saved:',a.output)

if __name__=='__main__': main()
