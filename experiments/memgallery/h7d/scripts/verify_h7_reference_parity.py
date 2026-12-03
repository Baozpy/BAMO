#!/usr/bin/env python3
"""Compare twelve complete seed-zero replays against the unchanged H6f objective."""
import argparse,csv,json
from pathlib import Path
import evaluate_h7_cross_episode as h

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--results',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    h.require(not a.output.exists(),'Fresh output required')
    E=h.load_archive(a.archive); runs=list(csv.DictReader((a.results/'runs.csv').open())); sels=list(csv.DictReader((a.results/'selections.csv').open())); out=[]
    for i,e in enumerate(E):
        v=h.SCENARIOS[i%3]
        for m in ['additive_mc','joint_mc']:
            h.joint.objective=h.REFERENCE_OBJECTIVE
            d,tr,ss=h.replay(e,v,m,5,0)
            match=lambda x:x['episode']==e['episode'] and x['reward_variant']==v and x['method']==m and x['seed']=='0'
            orig=next(r for r in runs if match(r)); h.require([x['cells'] for x in sels if match(x)]==[x['cells'] for x in ss],'Selection mismatch')
            h.require(all(abs(float(orig[k])-d[k])<1e-8 for k in ['cert_calls','cert_tokens','cert_seconds','gap_auc','max_gap_auc','excess_auc','max_excess_auc']),'Metric mismatch')
            out.append({'episode':e['episode'],'reward_variant':v,'method':m,'seed':0,'batches':len(ss),'same_selections_and_metrics':True})
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)+'\n'); print('Reference parity:',len(out),'full trajectories')
if __name__=='__main__': main()
