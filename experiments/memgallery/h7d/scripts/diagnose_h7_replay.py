#!/usr/bin/env python3
"""Post-hoc certificate lower bound and replay selection/cost integrity checks.
Not part of the pre-locked acquisition policy; reads complete reward matrices.
No model calls or target QA. Outputs diagnostics without changing primary results.
"""
import argparse, csv, json, collections
from pathlib import Path
import numpy as np
import evaluate_h7_cross_episode as h


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--results',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    h.require(not a.output.exists(),'Fresh diagnostic output required')
    E=h.load_archive(a.archive); summary=json.loads((a.results/'summary.json').read_text()); h.require(summary['matrix_sha256']==h.MATRIX_SHA and summary['archive_sha256']==h.ARCHIVE_SHA,'Replay source mismatch')
    rows=[]
    for e in E:
        for v in h.SCENARIOS:
            R=e['R'] if v=='answer' else e['R']*e['A']; known=~e['A'] if v=='gate_known' else np.zeros_like(R,dtype=bool); dom=h.base.domain(e['cost']); mandatory=[]
            for i,q in np.argwhere(~known):
                L=R.copy(); H=R.copy(); L[i,q]=0; H[i,q]=1; st=h.base.state(L,H,dom)[0]; g=max(s[5]-s[6] for s in st)
                if g>h.EPS: mandatory.append(f'A{i:02d}_Q{q+1:02d}')
            rows.append(dict(episode=e['episode'],reward_variant=v,full_cells=R.size,known_zero_cells=int(known.sum()),necessary_cells=len(mandatory),necessary_fraction=len(mandatory)/R.size,necessary_ids=';'.join(mandatory)))
    sel=list(csv.DictReader((a.results/'selections.csv').open())); stats=[]
    for v in h.SCENARIOS:
        q=[r for r in sel if r['reward_variant']==v and r['method']=='joint_mc' and r['joint_vs_additive_predicted_advantage']!='']; adv=np.array([float(r['joint_vs_additive_predicted_advantage']) for r in q]); sup=np.array([float(r['predicted_joint_gain'])-float(r['predicted_additive_sum']) for r in q]); stats.append(dict(reward_variant=v,evaluated_decisions=len(q),sampled_advantage_positive=int((adv>h.EPS).sum()),mean_sampled_advantage=float(adv.mean()),sampled_superadditivity=int((sup>h.EPS).sum()),mean_sampled_superadditivity=float(sup.mean())))
    run=list(csv.DictReader((a.results/'runs.csv').open())); key=lambda r: tuple(r[f] for f in ('episode','reward_variant','method','batch_size','seed')); lookup={key(r):r for r in run}; h.require(len(lookup)==len(run)==4014,'Run inventory mismatch')
    by=collections.defaultdict(list)
    for r in sel: by[key(r)].append(r)
    for e in E:
        for r in [r for r in run if r['episode']==e['episode']]:
            u=set(); calls=0; tokens=0; sec=0.
            for b in by[key(r)]:
                ids=b['cells'].split(';'); h.require(not u.intersection(ids) and len(ids)==len(set(ids)) and len(ids)<=int(r['batch_size']),'Invalid batch inventory'); u.update(ids); calls+=len(ids); h.require(calls==int(b['calls']),'Call count mismatch')
                for cid in ids:
                    i,q=int(cid[1:3]),int(cid[5:])-1; h.require(r['reward_variant']!='gate_known' or e['A'][i,q],'Known zero queried'); tokens+=int(e['T'][i,q]); sec+=e['S'][i,q]
            h.require(calls==int(r['cert_calls']) and tokens==int(r['cert_tokens']) and abs(sec-float(r['cert_seconds']))<1e-8,'Cost or call mismatch')
    # Verify all completed certificate states and their recorded metrics.
    tr=list(csv.DictReader((a.results/'trajectories.csv').open())); grouped=collections.defaultdict(list)
    for t in tr: grouped[key(t)].append(t)
    for k,r in lookup.items():
        tt=grouped[k]; h.require(len(tt)==len(by[k])+1 and int(tt[0]['calls'])==0 and int(tt[-1]['calls'])==int(r['cert_calls']),'Trajectory inventory mismatch')
        h.require(float(tt[-1]['max_gap'])<=h.EPS and float(tt[-1]['max_excess'])<=h.EPS,'Uncertified run')
        for aa,bb in zip(tt,tt[1:]): h.require(float(bb['gap'])<=float(aa['gap'])+h.EPS and float(bb['max_gap'])<=float(aa['max_gap'])+h.EPS,'Nonmonotonic trace')
        for t in tt: h.require(float(t['excess'])<=float(t['gap'])+h.EPS and float(t['max_excess'])<=float(t['max_gap'])+h.EPS,'Excess bound violation')
        for f in ('gap','max_gap','excess','max_excess'):
            x=sum((int(bb['calls'])-int(aa['calls']))*float(aa[f]) for aa,bb in zip(tt,tt[1:]))/int(r['full_cells']); h.require(abs(x-float(r[f+'_auc']))<1e-10,'AUC mismatch')
    a.output.mkdir(parents=True)
    h.base.writecsv(a.output/'certificate_necessary_cells_posthoc.csv',rows); h.base.writecsv(a.output/'joint_sampled_diagnostics.csv',stats)
    diag=dict(protocol='bamo-h7d-posthoc-diagnostics-v1',scope='Retrospective diagnostic, not part of acquisition or policy tuning. Individually necessary cells lower-bound the query count for the specified interval certificate, not all possible certificates. Sampled joint advantage is by construction on common fantasies, not proof of actual outperformance.',matrix_sha256=h.MATRIX_SHA,replay_summary_sha256=h.base.sha((a.results/'summary.json').read_bytes()),script_sha256=h.base.sha(Path(__file__).read_bytes()),validated_runs=len(run),validated_batches=len(sel),validated_trajectory_rows=len(tr),model_calls=0,joint_sampled=stats)
    (a.output/'summary.json').write_text(json.dumps(diag,indent=2)+'\n'); print('Validated',len(run),'runs,',len(sel),'batches,',len(tr),'trajectory rows. Saved:',a.output)
if __name__=='__main__': main()
