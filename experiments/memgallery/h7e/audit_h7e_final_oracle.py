#!/usr/bin/env python3
"""Read-only audit and export of the completed H7e target oracle. No model calls."""
import argparse
import collections
import contextlib
import csv
import fcntl
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile
import acquire_h7e_target_rewards as target

base = target.base
check, sha, canon, load = base.check, base.sha, base.canon, base.load
PROTOCOL = 'bamo-h7e-final-target-oracle-audit-v1'
SCRIPT_SHA = '4700c6ae8cf3943d78a0f81ad92fc419c431615cac92c618fc6293536cc5eee3'
ORDER_SHA = 'ba4b59ce22f788495808282bd4522d3b37ecfba55314cdbbed548e0d0cc03eb1'
PACKETS = ['ba3e6db13ea6ad75888dc24fed189778127c4a31b3219fe8780979133168842b','acadaf1e5836413138c2cf71400267efd7eeb26758f4820dbc050cd9b453bb89']
SCORES = ['c829dbae4cc60e3d663d480eb0fc2f077e52ecd8d97d96484389f0000253dcf9','ed3eebab740c559f4f998bd25fe29f1a201be002d1b69e786e69344cf6e93671']
EXPECTED = {0.0:90,0.5:15,1.0:59}
EP_SUMS = dict(ep01=6.5,ep02=20.,ep03=0.,ep04=12.,ep05=22.,ep06=6.)
SUB_SUMS = dict(novel=41.,overlap=25.5)

def jbytes(x):
    return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()

def stats(rows):
    if not rows: return dict(cells=0)
    return dict(cells=len(rows),max_prompt_tokens=max(r['prompt_tokens'] for r in rows),max_generated_tokens=max(r['generated_tokens'] for r in rows),max_total_tokens=max(r['total_tokens'] for r in rows),min_reported_headroom=min(r['reported_headroom'] for r in rows),flagged=sum(bool(r['flags']) for r in rows))

def validate(pool,out,real_cost=True):
    check(sha(Path(target.__file__).read_bytes())==SCRIPT_SHA,'Acquisition script changed')
    check(pool.lock['order_sha256']==ORDER_SHA,'Order changed')
    check((out/'state.json').is_file(),'Missing completed state')
    s=target.checked_state(pool,out)
    check(len(s['cells'])==164 and all(r['status']=='scored' for r in s['cells'].values()),'Incomplete target oracle')
    check(len(s['batches'])==2 and [len(b['selected']) for b in s['batches']]==[100,64] and all(b['status']=='closed' for b in s['batches']),'Unexpected batch layout')
    seen={}; duplicates=0; rows=[]; matrices={ep:{} for ep in pool.configs}
    for i,b in enumerate(s['batches']):
        bd=out/f"batch_{b['number']:03d}"
        p,mp=base.packet(pool,s,b); d=load(bd/'score_decisions.json')
        check(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json'),'Packet or mapping mismatch')
        check(p['packet_id']==b['packet_id']==d['packet_id']==PACKETS[i]==sha(canon({k:v for k,v in p.items() if k!='packet_id'})),'Packet identity mismatch')
        check(sha(canon(d))==b['score_sha256']==SCORES[i],'Score file differs from reviewed decisions')
        check(d['reviewer']=='chatgpt_model_assisted_single_reviewer' and d['protocol']==target.PROTOCOL,'Reviewer/protocol mismatch')
        dr={r['response_id']:r for r in d['rows']}
        check(len(dr)==len(d['rows'])==len(mp) and set(dr)==set(mp),'Score inventory mismatch')
        check({f.name for f in (bd/'raw').glob('*.json')}=={k.replace('/','__')+'.json' for k in b['selected']},'Raw inventory mismatch')
        for a in p['answers']:
            rid=a['response_id']; k=mp[rid]; r=s['cells'][k]; j=dr[rid]['judgments']; x=pool.cells[k]; ep=x['episode_alias']
            check(r['judgments']==j and r['notes']==dr[rid]['notes'] and r['reviewer']==d['reviewer'] and r['packet_id']==p['packet_id'],'Score provenance mismatch')
            check(isinstance(r['notes'],str) and r['notes'].strip(),'Empty score note')
            lo,hi=base.interval(j); check(lo==hi and r['interval']==[lo,hi],'Non-exact or changed reward')
            check(a['rubric_type']!='atomic' or not(j['criterion_1']=='no' and j['criterion_2']=='yes'),'Atomic judgment mismatch')
            key=canon({k:v for k,v in a.items() if k!='response_id'})
            if key in seen:
                duplicates+=1; check(seen[key]==j,'Identical response judgment conflict')
            seen[key]=j
            raw=load(bd/'raw'/(k.replace('/','__')+'.json'))
            check(raw['model']==base.MODEL and raw['done'] is True and raw['done_reason']==r['done_reason']=='stop','Raw response contract mismatch')
            pt,gt,sec=(r[f] for f in ('prompt_tokens','generated_tokens','seconds'))
            check(type(pt) is int and type(gt) is int and pt>=0 and gt>=0 and isinstance(sec,(float,int)) and math.isfinite(sec) and sec>=0,'Invalid cost')
            fs=target.flags(r)
            rows.append(dict(cell=k,episode=ep,arm_id=x['arm_id'],target_id=x['target_id'],subset=x['subset'],image_count=len(x['image_hashes']),prompt_bytes=x['prompt_bytes'],prompt_tokens=pt,generated_tokens=gt,total_tokens=pt+gt,reported_headroom=8192-pt-gt,seconds=sec,flags=';'.join(fs)))
            matrices[ep][x['cell_id']]=dict(arm_id=x['arm_id'],target_id=x['target_id'],subset=x['subset'],reward=lo,memory_bytes=x['memory_bytes'],prompt_tokens=pt,generated_tokens=gt,seconds=sec,request_sha256=r['request_sha256'],raw_sha256=r['raw_sha256'],batch=b['number'],packet_id=p['packet_id'],response_id=rid)
    check(len(seen)==141 and duplicates==23,'Duplicate inventory mismatch')
    flat=[(ep,r) for ep,m in matrices.items() for r in m.values()]
    check(collections.Counter(r['reward'] for ep,r in flat)==EXPECTED,'Reward counts mismatch')
    check({ep:sum(r['reward'] for r in m.values()) for ep,m in matrices.items()}==EP_SUMS,'Episode reward totals mismatch')
    check({sub:sum(r['reward'] for ep,r in flat if r['subset']==sub) for sub in SUB_SUMS}==SUB_SUMS,'Subset reward totals mismatch')
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        t=Path(tmp); summary=target.report(pool,s,t)
        for name in ('summary.json','reward_intervals.json'):
            check(load(t/name)==load(out/name),'Saved report differs: '+name)
    check(summary['context_flagged']==0 and not any(r['flags'] for r in rows),'Context flag present; diagnose before lock')
    cost=summary['cost']; check(all(v['missing']==0 for v in cost.values()),'Missing cost')
    if real_cost:
        check(cost['prompt_tokens']['known_sum']==116819 and cost['generated_tokens']['known_sum']==7351 and abs(cost['seconds']['known_sum']-2219.574)<1e-6,'Cost differs from uploaded final summary')
    result=dict(protocol=PROTOCOL,status='observed_target_oracle_provenance_validated_context_not_certified',scope='Exploratory original-train cohort; single model-assisted reviewer; no new model calls; no test data; not a transfer performance result',model_calls=0,complete_exact_oracle=True,score_count=164,criterion_count=328,unique_scoring_inputs=len(seen),duplicate_records=duplicates,duplicate_conflicts=0,reward_counts={str(k):v for k,v in sorted(EXPECTED.items())},mean_reward=66.5/164,by_episode=summary['by_episode'],by_subset=summary['by_subset'],cost=cost,order_sha256=ORDER_SHA,locked_targets_sha256=target.TARGETS_SHA,cells_sha256=target.CELLS_SHA,prequery_decision_sha256=target.DECISION_SHA,proxy_matrix_sha256='83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da',state_sha256=sha((out/'state.json').read_bytes()),observed_matrix_sha256=sha(canon(matrices)),reward_matrix_sha256=sha(canon({ep:{k:r['reward'] for k,r in m.items()} for ep,m in matrices.items()})),context=dict(all=stats(rows),by_episode={ep:stats([r for r in rows if r['episode']==ep]) for ep in pool.configs},by_image_count={str(i):stats([r for r in rows if r['image_count']==i]) for i in sorted({r['image_count'] for r in rows})},assurance='Reported counters and stop reasons only; no independent tokenizer or complete server-log evidence; preprocessing truncation not excluded'))
    return result,matrices,rows,s

def export(pool,out,archive,real_cost=True):
    check(not archive.exists(),'Output exists; choose a fresh path')
    check(not any(archive.resolve().is_relative_to(p.resolve()) for p in (pool.root,pool.protocol_dir,out)),'Archive overlaps source directory')
    # The runner already created .lock. A shared lock blocks concurrent writes without creating files.
    with (out/'.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        result,matrices,rows,s=validate(pool,out,real_cost=real_cost)
        files={}; sources={}
        def add(name,p):
            check(name not in files,'Duplicate archive path'); files[name]=p.read_bytes(); sources[name]=p
        for name in sorted(set(load(pool.root/'manifest.json'))|{'manifest.json'}): add('inputs/'+name,pool.root/name)
        for name in ('h7e_target_protocol.json','h7e_prequery_decisions.json'): add('protocol/'+name,pool.protocol_dir/name)
        for name in ('state.json','summary.json','reward_intervals.json'): add('collection/'+name,out/name)
        for b in s['batches']:
            bd=f"batch_{b['number']:03d}"
            for name in ('scoring_packet.json','scoring_mapping_private.json','score_decisions.json'): add(f'collection/{bd}/{name}',out/bd/name)
            for k in b['selected']:
                name=bd+'/raw/'+k.replace('/','__')+'.json'; add('collection/'+name,out/name)
        for p in (Path(__file__),Path(target.__file__),Path(base.__file__)): add('scripts/'+p.name,p)
        files['audit/summary.json']=jbytes(result); files['audit/observed_matrices.json']=jbytes(matrices)
        buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); files['audit/context_diagnostics.csv']=buf.getvalue().encode()
        check(all(p.read_bytes()==files[k] for k,p in sources.items()),'Source changed during export')
        files['manifest.json']=jbytes(dict(protocol=PROTOCOL,files={k:sha(v) for k,v in sorted(files.items())}))
        archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for k,v in sorted(files.items()): z.writestr(k,v)
        with zipfile.ZipFile(archive) as z:
            check(z.testzip() is None and len(z.namelist())==len(files) and all(sha(z.read(k))==sha(v) for k,v in files.items()),'ZIP roundtrip failed')
    print(json.dumps(result,indent=2)); print('Audit archive:',archive); print('Archive SHA256:',sha(archive.read_bytes()))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=target.INPUT); ap.add_argument('--protocol-dir',type=Path,default=target.HERE); ap.add_argument('--collection',type=Path,default=target.OUT); ap.add_argument('--output',type=Path,default=Path.home()/'Downloads'/'bamo_h7e_final_target_oracle_audit_v1.zip'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    target.verify_base(); pool=target.TargetPool(a.inputs,a.protocol_dir)
    check(sha(Path(target.__file__).read_bytes())==SCRIPT_SHA and pool.lock['order_sha256']==ORDER_SHA,'Runner/order lock mismatch')
    if a.self_test:
        check(len(pool.cells)==164 and len(pool.arms)==6,'Input dimensions mismatch')
        check(stats([dict(prompt_tokens=100,generated_tokens=20,total_tokens=120,reported_headroom=8072,flags='')])['min_reported_headroom']==8072,'Diagnostic failed')
        check(base.interval(dict(criterion_1='yes',criterion_2='no'))==[.5,.5],'Scoring failed')
        print('Self-test passed: locked inputs, runner/order hashes, scoring and context diagnostic. No inference; actual collection not audited.')
    else: export(pool,a.collection.resolve(),a.output.resolve())

if __name__=='__main__': main()
