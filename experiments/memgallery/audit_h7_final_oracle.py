#!/usr/bin/env python3
"""Read-only audit and export of H7 observed oracle. No model calls, no target QA.
Context token counts are diagnostic, not proof of no truncation.
"""
import argparse
import collections
import contextlib
import csv
import io
import json
import math
import tempfile
import zipfile
from pathlib import Path
import acquire_h7_rewards as base
import recover_h7_transport_failures as recovery

PROTOCOL = 'bamo-h7-final-oracle-audit-v1'
EXPECTED_ORIGINAL = 'ab83e79ac133341c889c3b558562d9079fdeb98fac56ec907dfda39e8eacbb0e'
EXPECTED_RECOVERY_SCRIPT = '445efaf23edb42788e561f484733f329eb513fe0537dd73ed5fb5a7ed6c0d826'
EXPECTED_RECOVERY_SCORE = 'db8869686969841451538204f01229cc0fe612757824d0cb9c91b850f3721516'
EXPECTED_COUNTS = {0.:426, .5:30, 1.:304}
check = base.check

def same(a,b):
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float) and isinstance(b,(float,int)) and not isinstance(b,bool): return math.isclose(a,b,rel_tol=0,abs_tol=1e-6)
    return a==b

def context_row(k,cell,r,raw,source):
    p,g=r['prompt_tokens'],r['generated_tokens']; ctx=base.OPTIONS['num_ctx']; reserve=base.OPTIONS['num_predict']
    check(type(p) is int and p>=0 and type(g) is int and g>=0, 'Invalid token count '+k)
    check(raw.get('done') is True and raw.get('done_reason')=='stop', 'Incomplete raw response '+k)
    return dict(cell=k,episode=k.split('/')[0],source=source,prompt_bytes=cell['prompt_bytes'],image_count=len(cell['image_hashes']),prompt_tokens=p,generated_tokens=g,total_tokens=p+g,remaining_reported_context=ctx-p-g,prompt_at_reserved_boundary=p>=ctx-reserve,reported_total_at_context=p+g>=ctx,generated_at_cap=g>=reserve,zero_prompt_tokens=p==0,done_reason=raw['done_reason'],raw_model=raw.get('model'),created_at=raw.get('created_at'),raw_keys=';'.join(sorted(raw)))

def group_stats(rows):
    return dict(cells=len(rows),max_prompt_tokens=max(r['prompt_tokens'] for r in rows),max_total_tokens=max(r['total_tokens'] for r in rows),min_reported_headroom=min(r['remaining_reported_context'] for r in rows),prompt_at_reserved_boundary=sum(r['prompt_at_reserved_boundary'] for r in rows),reported_total_at_context=sum(r['reported_total_at_context'] for r in rows),generated_at_cap=sum(r['generated_at_cap'] for r in rows),zero_prompt_tokens=sum(r['zero_prompt_tokens'] for r in rows))

def score_checks(pool,s,path,seen):
    n=duplicates=0
    for b in s['batches']:
        check(b['status']=='closed','Open batch')
        p,mp=base.packet(pool,s,b); bd=path/f"batch_{b['number']:03d}"; d=base.load(bd/'score_decisions.json')
        check(p==base.load(bd/'scoring_packet.json') and mp==base.load(bd/'scoring_mapping_private.json'),'Packet/mapping mismatch')
        check(p['packet_id']==base.sha(base.canon({k:v for k,v in p.items() if k!='packet_id'})),'Packet hash mismatch')
        check(d['protocol']==base.PROTOCOL and d['packet_id']==p['packet_id'] and d['reviewer']=='chatgpt_model_assisted_single_reviewer','Reviewer/protocol mismatch')
        check(base.sha(base.canon(d))==b['score_sha256'],'Score hash mismatch')
        check(len(d['rows'])==len(mp) and {r['response_id'] for r in d['rows']}==set(mp),'Score inventory mismatch')
        scores={r['response_id']:r for r in d['rows']}
        for a in p['answers']:
            rid=a['response_id']; r=s['cells'][mp[rid]]; drow=scores[rid]; j=drow['judgments']
            check(r['status']=='scored' and r['judgments']==j and r['reviewer']==d['reviewer'] and r['notes']==drow['notes'] and r['packet_id']==p['packet_id'],'Score-state mismatch')
            check(isinstance(r['notes'],str) and r['notes'].strip(),'Missing note')
            check(base.interval(j)==r['interval'] and r['interval'][0]==r['interval'][1],'Uncertain/invalid reward')
            check(a['rubric_type']!='atomic' or not(j['criterion_1']=='no' and j['criterion_2']=='yes'),'Atomic inconsistency')
            k=base.canon({k:v for k,v in a.items() if k!='response_id'})
            if k in seen:
                duplicates+=1; check(seen[k]==j,'Identical response disagreement')
            else: seen[k]=j
            n+=1
    return n,duplicates

def audit(args):
    recovery.verify_runner()
    check(base.sha(Path(recovery.__file__).read_bytes())==EXPECTED_RECOVERY_SCRIPT,'Recovery script changed')
    pool=base.Pool(args.pool)
    o,keys,h=recovery.original(pool,args.original)
    check(h==EXPECTED_ORIGINAL,'Original state differs from reported hash')
    sp=args.recovery/'state.json'; sh=base.sha(sp.read_bytes())
    s=recovery.validate(pool,base.load(sp),args.recovery,recovery.lock_for(pool,keys,h))
    check(s['batches'][0]['status']=='closed' and s['batches'][0]['score_sha256']==EXPECTED_RECOVERY_SCORE,'Recovery batch/score hash mismatch')
    check(collections.Counter(r['status'] for r in s['cells'].values())=={'scored':51},'Incomplete recovery')
    seen={}; n1,d1=score_checks(pool,o,args.original,seen); n2,d2=score_checks(pool,s,args.recovery,seen)
    check((n1,n2,d1+d2)==(709,51,95),'Unexpected score inventory/duplicate count')
    # Rebuild reports in temporary directory only, never modify source state.
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        t=Path(td); base.report(pool,o,t/'original'); summary=recovery.report(pool,o,s,t/'recovery')
        for root,sub,files in [(args.original,'original',['summary.json','reward_intervals.json']),(args.recovery,'recovery',['summary.json','combined_reward_intervals.json'])]:
            for f in files: check(same(base.load(root/f),base.load(t/sub/f)),'Rebuilt report mismatch '+sub+'/'+f)
        combined=base.load(t/'recovery'/'combined_reward_intervals.json')
    check(summary['combined_exact']==760 and summary['combined_attempts']==811,'Combined coverage mismatch')
    check(collections.Counter(r['lower'] for r in combined)==EXPECTED_COUNTS,'Reward distribution mismatch')
    check(summary['total_recorded_cost']['prompt_tokens']=={'known_sum':610973,'missing':51} and summary['total_recorded_cost']['generated_tokens']=={'known_sum':35950,'missing':51},'Token accounting mismatch')
    check(abs(summary['total_recorded_cost']['seconds']['known_sum']-11208.616)<1e-6,'Timing mismatch')
    rows=[]; matrices={}
    for k,row in zip(pool.order,combined):
        ep,cid=k.split('/'); check((row['episode'],row['cell_id'])==(ep,cid),'Combined order mismatch')
        src='recovery' if k in s['cells'] else 'original'; r=(s if src=='recovery' else o)['cells'][k]; root=args.recovery if src=='recovery' else args.original
        raw=base.load(root/f"batch_{r['batch']:03d}"/'raw'/(k.replace('/','__')+'.json'))
        check(row['reward_source']==src and row['lower']==row['upper']==r['interval'][0],'Reward/source mismatch')
        rows.append(context_row(k,pool.cells[k],r,raw,src))
        matrices.setdefault(ep,{})[cid]=dict(reward=row['lower'],source=src,**{f:r[f] for f in recovery.FIELDS})
    by_ep={ep:group_stats([r for r in rows if r['episode']==ep]) for ep in pool.configs}
    by_images={str(i):group_stats([r for r in rows if r['image_count']==i]) for i in sorted({r['image_count'] for r in rows})}
    all_stats=group_stats(rows)
    flags=[r['cell'] for r in rows if any(r[f] for f in ('prompt_at_reserved_boundary','reported_total_at_context','generated_at_cap','zero_prompt_tokens'))]
    result=dict(protocol=PROTOCOL,status='observed_oracle_provenance_validated_context_not_certified',model_calls=0,original_state_sha256=h,recovery_state_sha256=sh,config_hashes=pool.configs,order_sha256=pool.lock['order_sha256'],score_count=n1+n2,criterion_count=2*(n1+n2),unique_scoring_inputs=len(seen),duplicate_records=d1+d2,duplicate_conflicts=0,reward_counts={str(k):v for k,v in sorted(EXPECTED_COUNTS.items())},observed_matrix_sha256=base.sha(base.canon(matrices)),context=dict(configured_context=base.OPTIONS['num_ctx'],max_generated_tokens=base.OPTIONS['num_predict'],all=all_stats,by_episode=by_ep,by_image_count=by_images,flagged_cells=flags,assurance='Reported counters and stop reason only; caching/truncation before counting is not excluded. No server-log coverage or input-tokenizer proof.'),cost=summary['total_recorded_cost'],original_attempts=760,recovery_attempts=51,complete_exact_oracle=True,scope='Observed rubric reward, single model-assisted reviewer. No policy efficiency measured; no target QA.')
    # Export all verified input files needed for independent offline reconstruction.
    check(not args.output.exists(),'Output exists; choose a fresh path')
    check(not any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.pool,args.original,args.recovery)),'Archive must be outside source directories')
    files={}
    def add(name,path):
        check(name not in files,'Duplicate archive path'); files[name]=path.read_bytes()
    add('pool/summary.json',args.pool/'summary.json')
    for ep in pool.configs:
        c=base.load(args.pool/ep/'config.json'); add(f'pool/{ep}/config.json',args.pool/ep/'config.json')
        for name in c['files']: add(f'pool/{ep}/{name}',args.pool/ep/name)
    for label,root,st,report in [('original',args.original,o,'reward_intervals.json'),('recovery',args.recovery,s,'combined_reward_intervals.json')]:
        for name in ('state.json','summary.json',report): add(f'{label}/{name}',root/name)
        for b in st['batches']:
            bd=f"batch_{b['number']:03d}"
            for name in ('scoring_packet.json','scoring_mapping_private.json','score_decisions.json'): add(f'{label}/{bd}/{name}',root/bd/name)
            for k in b['selected']:
                if 'raw_sha256' in st['cells'][k]:
                    name=bd+'/raw/'+k.replace('/','__')+'.json'; add(f'{label}/{name}',root/name)
    for path in (Path(__file__),Path(base.__file__),Path(recovery.__file__)):
        add('scripts/'+path.name,path)
    def jbytes(x): return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
    files['audit/summary.json']=jbytes(result); files['audit/observed_matrices.json']=jbytes(matrices)
    buff=io.StringIO(); w=csv.DictWriter(buff,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); files['audit/context_diagnostics.csv']=buff.getvalue().encode()
    check(base.sha((args.original/'state.json').read_bytes())==h and base.sha(sp.read_bytes())==sh,'Source state changed during audit')
    files['manifest.json']=jbytes(dict(protocol=PROTOCOL,files={k:base.sha(v) for k,v in sorted(files.items())}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,b in sorted(files.items()): z.writestr(name,b)
    with zipfile.ZipFile(args.output) as z:
        check(z.testzip() is None,'ZIP CRC failure'); check(all(base.sha(z.read(k))==base.sha(v) for k,v in files.items()),'ZIP roundtrip failure')
    print(json.dumps(result,indent=2)); print('Audit archive:',args.output); print('Archive SHA256:',base.sha(args.output.read_bytes()))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--pool',type=Path,default=base.ROOT); p.add_argument('--original',type=Path,default=base.OUT); p.add_argument('--recovery',type=Path,default=recovery.OUT); p.add_argument('--output',type=Path,default=Path.home()/'Downloads'/'bamo_h7_final_oracle_audit_v1.zip'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test:
        assert same({'a':[1.,2.]},{'a':[1.,2.00000000001]}) and not same([1],[2])
        c=dict(prompt_bytes=42,image_hashes=['a']); r=dict(prompt_tokens=7800,generated_tokens=400); raw=dict(done=True,done_reason='stop')
        row=context_row('ep02/A00_Q01',c,r,raw,'original'); assert row['prompt_at_reserved_boundary'] and row['reported_total_at_context'] and not row['generated_at_cap']; assert group_stats([row])['max_total_tokens']==8200
        r.update(prompt_tokens=100,generated_tokens=20); row=context_row('ep02/A00_Q01',c,r,raw,'recovery'); assert not row['prompt_at_reserved_boundary'] and not row['reported_total_at_context']; assert group_stats([row])['min_reported_headroom']==8072
        recovery.verify_runner(); check(base.sha(Path(recovery.__file__).read_bytes())==EXPECTED_RECOVERY_SCRIPT,'Recovery script mismatch'); pool=base.Pool(a.pool); assert len(pool.cells)==760
        print('Audit self-test passed: locked pool, script hashes, report comparison and context flags; no real inference. Full audit requires actual local states.')
    else: audit(a)
if __name__=='__main__': main()
