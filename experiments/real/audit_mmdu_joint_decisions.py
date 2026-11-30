"""Post-hoc audit of joint utility reconstruction. No model calls or refitting of VLM.
Uses the original masks, regularization, and budgets; writes separate audit files.
"""
import argparse
import csv
import json
import random
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean

import numpy as np
import evaluate_mmdu_sparse_joint as joint

METHODS = ('additive', 'pairwise', 'full_ridge', 'sparse_joint')
CORE = ('episode_id', 'turn', 'question', 'history', 'reference_answer', 'candidate_answer')


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return tuple(row[k] for k in CORE)


def agreement(old_review, new_review):
    old = defaultdict(list)
    for row in old_review:
        old[key(row)].append(row)
    out = []
    for row in new_review:
        matches = old.get(key(row), [])
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError('Ambiguous reused answer match')
        prev = matches[0]
        if prev['query_eligible'] != '1' or row['query_eligible'] != '1':
            continue
        out.append(dict(episode_id=row['episode_id'], turn=row['turn'],
                        review_id=row['review_id'], previous_id=prev['review_id'],
                        previous_score=float(prev['score']), current_score=float(row['score']),
                        exact_match=int(float(prev['score']) == float(row['score']))))
    return out


def load(source, review):
    # Original loader validates all content, identifiers, eligibility and cube completeness.
    validated = joint.load_cubes(source, review)
    mapping = {r['review_id']: r for r in read_csv(source / 'review_mapping.csv')}
    groups = defaultdict(dict)
    for r in read_csv(review):
        if r['query_eligible'] != '1':
            continue
        m = mapping[r['review_id']]
        x = (int(m['condition'] == 'full'), *(int(a == 'L') for a in m['allocation']))
        groups[(r['episode_id'], r['turn'])][joint.STATES.index(x)] = float(r['score'])
    named = {k: np.array([v[i] for i in range(16)]) for k, v in groups.items()}
    if sum(map(len, validated.values())) != len(named):
        raise ValueError('Query count mismatch')
    return named


def audit(named, costs, trials=32, seed=8026):
    details, contrast, designs = [], [], []
    scenarios = {'all': set(), 'exclude_25_6': {('25', '6')}}
    for scenario, exclude in scenarios.items():
        groups = defaultdict(list)
        for k, y in named.items():
            if k not in exclude:
                groups[k[0]].append(y)
        for eid, ys in sorted(groups.items()):
            y = np.mean(ys, axis=0)
            c = costs[eid]
            cost = np.array([x[0]*c['text_increment_bytes'] + sum(a*b for a,b in zip(x[1:], c['low_bytes'])) for x in joint.STATES])
            if np.any(cost < 0) or cost.max() <= 0:
                raise ValueError('Invalid costs')
            contrast.append(dict(scenario=scenario, episode_id=eid, queries=len(ys),
                fourth=float(sum((-1)**(4-sum(x))*v for x,v in zip(joint.STATES,y)))))
            for trial in range(trials):
                rem = [i for i in range(16) if i not in joint.ANCHORS]
                random.Random(seed+trial).shuffle(rem)
                for l in (8, 12):
                    idx = sorted(joint.ANCHORS + rem[:l-len(joint.ANCHORS)])
                    test = sorted(set(range(16))-set(idx))
                    designs.append(dict(scenario=scenario, episode_id=eid, trial=trial, labels=l,
                        rank_additive=int(np.linalg.matrix_rank(joint.X[idx,:5])),
                        rank_pairwise=int(np.linalg.matrix_rank(joint.X[idx,:11])),
                        rank_full=int(np.linalg.matrix_rank(joint.X[idx]))))
                    fits = {m: joint.fit(idx,y,m)[0] for m in METHODS}
                    for f in (.25,.5,.75):
                        budget = int(cost.max()*f)
                        feas = [i for i in range(16) if cost[i] <= budget]
                        obs = [i for i in idx if i in feas]
                        oracle = joint.choose(y,cost,budget)
                        # Anchor-only and observed-only policies use no fitted prediction.
                        def best(candidates):
                            return max(candidates, key=lambda i:(float(y[i]),-int(cost[i]),-i))
                        ao = best([i for i in joint.ANCHORS if i in feas]); oo = best(obs)
                        gap = float(y[oracle]-y[oo])
                        for method in ('anchor_only','observed_only',*METHODS):
                            mse = ''
                            if method == 'anchor_only':
                                a = ao
                            elif method == 'observed_only':
                                a = oo
                            else:
                                p = fits[method]; mse = float(np.mean((p[test]-y[test])**2))
                                decision = p.copy(); decision[idx] = y[idx]
                                a = joint.choose(decision,cost,budget)
                            assert cost[a] <= budget
                            details.append(dict(scenario=scenario,episode_id=eid,queries=len(ys),trial=trial,labels=l,
                                budget_fraction=f,budget_bytes=budget,method=method,feasible=len(feas),
                                feasible_observed=len(obs),oracle_utility=float(y[oracle]),observed_best=float(y[oo]),
                                headroom=gap,informative=int(gap>1e-10),chosen_utility=float(y[a]),
                                regret=float(y[oracle]-y[a]),gain_over_observed=float(y[a]-y[oo]),
                                chosen_unseen=int(a not in idx),chosen_bytes=int(cost[a]),mse=mse))
    return details, contrast, designs


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['scenario'],r['labels'],r['method'])].append(r)
    out = []
    for (scenario,l,method),rr in groups.items():
        ii=[r for r in rr if r['informative']]
        non=[r for r in rr if not r['informative']]
        out.append(dict(scenario=scenario,labels=l,method=method,decisions=len(rr),informative=len(ii),
            headroom=mean(r['headroom'] for r in rr),
            mse=mean(r['mse'] for r in rr) if rr[0]['mse'] != '' else '',
            regret=mean(r['regret'] for r in rr),
            informative_regret=mean(r['regret'] for r in ii) if ii else '',
            gain_over_observed=mean(r['gain_over_observed'] for r in rr),
            informative_gain=mean(r['gain_over_observed'] for r in ii) if ii else '',
            harm_when_no_headroom=mean(r['regret'] for r in non) if non else '',
            chosen_unseen=mean(r['chosen_unseen'] for r in rr)))
    return out


def self_test():
    named={('2','13'):joint.X[:,1]*.5+joint.X[:,5]*.5,('25','6'):joint.X[:,2],('25','8'):joint.X[:,3]}
    costs={e:dict(text_increment_bytes=100,low_bytes=[20,30,40]) for e in ('2','25')}
    rows,cs,designs=audit(named,costs,trials=2)
    assert len(rows)==2*2*2*2*3*6
    assert len(cs)==4 and len(designs)==16
    for r in rows:
        assert r['regret']>=-1e-10
        if r['method']=='observed_only':
            assert abs(r['regret']-r['headroom'])<1e-10
            assert r['chosen_unseen']==0
        if r['scenario']=='exclude_25_6' and r['episode_id']=='25':
            assert r['queries']==1
    assert len(summarize(rows))==24
    print('Self-test passed: matched masks, observed-only regret, budget feasibility, query exclusion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/mmdu_reward/sparse_joint'))
    p.add_argument('--review',type=Path)
    p.add_argument('--replication-review',type=Path)
    p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/sparse_joint_audit'))
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test(); return
    if a.review is None or a.replication_review is None:
        p.error('--review and --replication-review required')
    if a.output.resolve()==a.source.resolve():
        p.error('Use a separate audit output directory')
    named=load(a.source,a.review)
    cfg=json.loads((a.source/'config.json').read_text())
    costs={str(c['episode_id']):c for c in cfg['costs']}
    pairs=agreement(read_csv(a.replication_review),read_csv(a.review))
    if len(pairs)!=16:
        raise ValueError(f'Expected 16 exact reused content matches, got {len(pairs)}')
    a.output.mkdir(parents=True,exist_ok=True)
    rows,cs,designs=audit(named,costs)
    summary=summarize(rows)
    write_csv(a.output/'score_agreement.csv',pairs)
    write_csv(a.output/'decision_audit.csv',rows)
    write_csv(a.output/'decision_summary.csv',summary)
    write_csv(a.output/'contrast_sensitivity.csv',cs)
    write_csv(a.output/'design_ranks.csv',designs)
    print(f'REUSED SCORE AGREEMENT {sum(r["exact_match"] for r in pairs)}/{len(pairs)}')
    print('DECISION AUDIT (retrospective; repeated masks, not independent episodes)')
    for r in summary:
        if r['method']=='observed_only':
            print(f"{r['scenario']} L={r['labels']} informative={r['informative']}/{r['decisions']} headroom={r['headroom']:.6f}")
        ir=r['informative_regret']; ir='NA' if ir=='' else f'{ir:.6f}'
        mse=r['mse']; mse='NA' if mse=='' else f'{mse:.6f}'
        print(f"{r['scenario']:13s} L={r['labels']:2d} {r['method']:13s} MSE={mse} regret={r['regret']:.6f} informative_regret={ir} gain={r['gain_over_observed']:+.6f}")
    for r in cs: print(r)
    print(f'Saved audit: {a.output}')


if __name__=='__main__':
    main()
