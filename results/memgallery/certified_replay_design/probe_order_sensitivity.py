#!/usr/bin/env python3
"""Post-hoc robustness check: permute anonymous probe order, not probe rewards."""
import argparse
from pathlib import Path
import numpy as np
import evaluate_bamo_certified_replay as core


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train-audit', type=Path, required=True)
    p.add_argument('--validation-audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    core.check(not a.output.exists(), 'Refusing to overwrite existing output directory')
    episodes=core.load('train',a.train_audit)+core.load('validation',a.validation_audit)
    rows=[]
    for e in episodes:
        for seed in range(3100,3105):
            order=np.random.default_rng(seed).permutation(e['R'].shape[1])
            perm=dict(e,R=e['R'][:,order])
            for method in ('single_budget_witness','shared_budget_witness'):
                rows+=core.replay(perm,method,seed,[])
        print(e['episode'],'complete',flush=True)
    a.output.mkdir(parents=True)
    core.writecsv(a.output/'probe_order_replay.csv',rows)
    summary=core.aggregate(rows,('split','method','fraction'),('gap','actual','excess','nominal','certified_005'))
    core.writecsv(a.output/'probe_order_summary.csv',summary)
    for r in summary:
        if r['fraction'] in (.5,.75):
            print(r)


if __name__=='__main__': main()
