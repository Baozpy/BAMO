#!/usr/bin/env python3
"""Offline H8e.6 replay: anchored interaction diagnostics, no model or target access."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

NAMES = ('yellow', 'greenery', 'spires', 'solar', 'obelisks')
KEYS = ('1e7f00edd72f99aacde1d334016e8fb0a085b1b74c33190052a656e70d778b5a',
        '2407a4a672160d600acc5f1076189a2fe86d34f6819b7d2207aefa3b419c995b',
        '798240d6ac08645e3147acc27c18ef12209c550dc20e47e791bc345f2431d187',
        'dc9fa48d3105507ac7ae847e724c2cd20439184da3d6d7cdabb226c04e16e54e',
        'dcfd8e45a6f392ad3ce1817e72c20daaf5ab843e8527a3a4fe8e3362774f8208')
TARGET = (2, 0, 1, 0, 1)
EXPECTED = {'summary': '2615e6ae343462c2df6cab3663d0a8e2fbbcdab67145b69259973cdc8dfcd7dd',
            'analysis': 'fa8c9bf98a8582e451838d2cd8fc8d2f0e3982e529aeb18414a1356a264f75ce'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path, role):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EXPECTED[role], f'{role} SHA256 mismatch')
    return json.loads(raw)

def run(summary, analysis):
    require(summary['budgets'] == analysis['budgets'], 'budget tables differ')
    require(summary['exact_cells'] == analysis['exact_cells'] == 135, 'incomplete matrix')
    arms = [''.join(z) for z in itertools.product('DLM', repeat=3)]
    rows = {r['allocation']: r for r in analysis['rows']}
    require(len(analysis['rows']) == len(rows) == 27 and set(rows) == set(arms), 'arm inventory')
    R, C = {}, {}
    for z, row in rows.items():
        require(row['exact_cells'] == 5 and set(row['rewards']) == set(KEYS), 'query inventory')
        require(all(len(v) == 2 and v[0] == v[1] and v[0] in (0, .5, 1) for v in row['rewards'].values()), 'reward intervals')
        R[z] = tuple(F(str(row['rewards'][k][0])) for k in KEYS)
        C[z] = row['memory_bytes']
    def restricted(z, inds):
        return ''.join(v if i in inds else 'D' for i, v in enumerate(z))
    S = {z: tuple(R[restricted(z, (TARGET[q],))][q] for q in range(5)) for z in arms}
    Praw = {z: tuple(sum(((-1)**(2-n))*R[restricted(z, inds)][q]
                       for n in range(3) for inds in itertools.combinations(range(3), n))
                    for q in range(5)) for z in arms}
    P = {z: tuple(min(F(1), max(F(0), x)) for x in Praw[z]) for z in arms}
    def utility(matrix, z, w):
        return sum(x*y for x,y in zip(matrix[z], w))
    def mae(matrix, domain):
        return sum(abs(matrix[z][q]-R[z][q]) for z in domain for q in range(5))/(len(domain)*5)
    w5 = (F(1,5),)*5
    w4 = (F(1,4),F(1,4),F(1,8),F(1,4),F(1,8))
    for z,row in rows.items():
        require(abs(float(utility(R,z,w5))-row['observed_interval'][0]) < 1e-12, 'observed mean mismatch')
        require(abs(float(utility(R,z,w4))-row['proposition_balanced_interval'][0]) < 1e-12, 'balanced mean mismatch')
        require(abs(float(utility(S,z,w5))-row['surrogate_mean']) < 1e-12, 'surrogate mean mismatch')
    budgets = sorted(set(C.values()))
    def replay(w):
        decisions=[]
        for b in budgets:
            feasible=[z for z in arms if C[z] <= b]
            def choose(matrix, candidates):
                return min(candidates, key=lambda z: (-utility(matrix,z,w),C[z],z))
            choices={'binary':choose(R,[z for z in feasible if 'M' not in z]), 'quality':choose(R,feasible),
                     'singleton':choose(S,feasible),'pairwise':choose(P,feasible)}
            vals={k:utility(R,z,w) for k,z in choices.items()}
            decisions.append({'budget':b,'arms':choices,'actual':vals,'regret':{k:vals['quality']-v for k,v in vals.items()}})
        width=[b-a for a,b in zip(budgets,budgets[1:])]
        metrics={}
        for k in decisions[0]['actual']:
            metrics[k]={'mean_reward':sum(d['actual'][k] for d in decisions)/len(decisions),
                        'mean_regret':sum(d['regret'][k] for d in decisions)/len(decisions),
                        'max_regret':max(d['regret'][k] for d in decisions),
                        'positive_regret_budgets':sum(d['regret'][k]>0 for d in decisions),
                        'byte_weighted_reward':sum(v*d['actual'][k] for v,d in zip(width,decisions))/sum(width),
                        'byte_weighted_regret':sum(v*d['regret'][k] for v,d in zip(width,decisions))/sum(width)}
        return {'metrics':metrics,'decisions':decisions}
    five=replay(w5)
    for d,b in zip(five['decisions'],analysis['budgets']):
        require(d['budget']==b['budget'],'budget mismatch')
        for k,old in [('binary','binary_oracle'),('quality','quality_oracle'),('singleton','surrogate')]:
            require(d['arms'][k]==b[old+'_arm'],'selection mismatch')
    triple=[z for z in arms if 'D' not in z]
    residuals=[{'allocation':z,'probe':NAMES[q],'prediction':S[z][q],'actual':R[z][q],'residual':R[z][q]-S[z][q]} for z in arms for q in range(5) if S[z][q]!=R[z][q]]
    return {'scope':'retrospective replay of one locked pilot matrix; no independent transfer or raw-response audit',
            'input_sha256':EXPECTED,'cells':135,'residuals':residuals,
            'singleton_mae':mae(S,arms),'pairwise_clipped_mae':mae(P,arms),
            'three_image_holdout':{'cells':len(triple)*5,'singleton_mae':mae(S,triple),'pairwise_clipped_mae':mae(P,triple),
               'pairwise_input_cells':95,'singleton_target_only_input_cells':15,
               'third_order_residuals':[{'allocation':z,'probe':NAMES[q],'residual':R[z][q]-Praw[z][q]} for z in triple for q in range(5) if R[z][q]!=Praw[z][q]]},
            'five_query':five,'four_proposition':replay(w4),'model_calls':0}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path('results/memgallery/h8_joint_quality_v1')
    parser.add_argument('--summary',type=Path,default=root/'summary.json')
    parser.add_argument('--analysis',type=Path,default=root/'analysis.json')
    parser.add_argument('--output',type=Path,default=Path('results/memgallery/h8_quality_interaction_diagnosis_v1/diagnostics.json'))
    args=parser.parse_args()
    report=run(load(args.summary,'summary'),load(args.analysis,'analysis'))
    require(args.output.resolve() not in (args.summary.resolve(),args.analysis.resolve()), 'refusing to overwrite inputs')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,default=float,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:report[k] for k in ('singleton_mae','pairwise_clipped_mae','three_image_holdout')},default=float,indent=2))
    print('Saved',args.output,'; model calls: 0')
if __name__=='__main__':
    main()
