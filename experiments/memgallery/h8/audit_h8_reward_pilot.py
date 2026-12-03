#!/usr/bin/env python3
"""H8e.3/4: read-only provenance audit and posthoc single-episode reward diagnostics.
Run in BAMO root. No inference, no target QA, no re-scoring or prior-file edits.
"""
import argparse, collections, contextlib, fcntl, io, itertools, json, math, tempfile, zipfile
from fractions import Fraction as F
from pathlib import Path
import run_h8_reward_pilot as pilot
base=pilot.base
require,sha,digest,load,dump=pilot.require,pilot.sha,pilot.digest,pilot.load,pilot.dump
canon=base.canon
PROTOCOL='bamo-h8-reward-pilot-audit-v1'
RUNNER='afb03228e419ee8fbbf18f1876bbf97b30e30ffed5838674b0107c58c58a3387'
FINAL='d7025049e329cf77703a8456311a3c0fefc7e545dba24ef98897babf2686bc13'
PLAN='72242dcdf7ba24e8569e903cf29ed4156e2e4641da2ab1aee901ce2f05f250c9'
ORDER='221d11c1091f100600716abeb6084fb428f74631d36cde902e03bc2ec4c7b682'
PACKETS=['a6e27cdc6b68c46e8ad8eed20ca9d877be83e2e971bc63d0df0255eec6eda309','b7d8cb325b110437ff983be913b7e65114502efc86feb996dc5c1e04a92b078f','2c526e0625fbe91af95f365f3413b30edd8ef82475d88d2a441bda31db291c5a']
SCORES=['fce120cab750cdc79e99969e18d53d12456c1b88f330a4e762fabff22b1bc064','85c7d49deb54682768451df114a3581cd9aab6e7551bc76ad44b1a9626c383c8','ed1ce56f80cdcec4518f71baa1307b3d9693c71f0f20c009bffbb195b4f47a67']
EXPECTED=[{0.:42,.5:2,1.:36},{0.:47,.5:1,1.:32},{0.:41,.5:4,1.:35}]
METHODS=pilot.gen.METHODS

def check_scores(p,d,i,seen):
    require(p['protocol']==d['protocol']==pilot.PROTOCOL and p['batch']==i+1,'Packet protocol/batch')
    require(p['packet_id']==d['packet_id']==PACKETS[i]==sha(canon({k:v for k,v in p.items() if k!='packet_id'})),'Packet ID mismatch')
    require(sha(canon(d))==SCORES[i] and d['reviewer']=='chatgpt_model_assisted_single_reviewer','Decisions changed')
    rr={r['response_id']:r for r in d['rows']}; ids=[r['response_id'] for r in p['answers']]
    require(len(rr)==len(d['rows'])==80 and ids==[f'R{j:03d}' for j in range(1,81)] and set(ids)==set(rr),'Score inventory')
    counts=collections.Counter()
    for a in p['answers']:
        r=rr[a['response_id']];j=r['judgments'];require(set(j)=={'criterion_1','criterion_2'} and set(j.values())<={'yes','no'} and r['notes'].strip(),'Invalid judgment')
        require(a['rubric_type']!='atomic' or j['criterion_2']!='yes' or j['criterion_1']=='yes','Atomic nesting')
        k=canon({k:v for k,v in a.items() if k!='response_id'});require(k not in seen or seen[k]==j,'Duplicate conflict');seen[k]=j
        lo,hi=base.interval(j);require(lo==hi,'Not exact');counts[lo]+=1
    require(counts==EXPECTED[i],'Reward distribution changed');return rr

def validate(pool,out):
    require(digest(Path(pilot.__file__))==RUNNER,'Pilot runner changed')
    require(pool.lock['full_plan_sha256']==PLAN and pool.lock['order_sha256']==ORDER,'Plan/order changed')
    require(load(out/'request_plan_private.json')==pool.plan(),'Private plan changed')
    require(digest(out/'summary.json')==FINAL,'Final summary changed')
    require((out/'state.json').is_file(),'Missing state')
    s=pilot.runner.checked_state(pool,out)
    require(len(s['cells'])==240 and all(r['status']=='scored' for r in s['cells'].values()),'Incomplete state')
    require(len(s['batches'])==3 and all(b['status']=='closed' and len(b['selected'])==80 for b in s['batches']),'Batch layout')
    seen={}; rows=[]; logical=[]
    for i,b in enumerate(s['batches']):
        bd=out/f'batch_{i+1:03d}';p,mp=base.packet(pool,s,b);d=load(bd/'score_decisions.json')
        require(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json'),'Packet/mapping mismatch')
        rr=check_scores(p,d,i,seen)
        require(b['packet_id']==PACKETS[i] and b['score_sha256']==SCORES[i],'State packet/score lock')
        require({f.name for f in (bd/'raw').glob('*.json')}=={k.replace('/','__')+'.json' for k in b['selected']},'Raw inventory mismatch')
        for a in p['answers']:
            rid=a['response_id'];k=mp[rid];r=s['cells'][k];x=pool.cells[k];j=rr[rid]['judgments'];lo,hi=base.interval(j)
            require(r['judgments']==j and r['notes']==rr[rid]['notes'] and r['reviewer']==d['reviewer'] and r['packet_id']==p['packet_id'] and r['interval']==[lo,hi],'Score provenance')
            raw=load(bd/'raw'/(k.replace('/','__')+'.json'));require(raw['model']==base.MODEL and raw['done'] is True and raw['done_reason']==r['done_reason']=='stop','Response contract')
            pt,gt,sec=(r[f] for f in ('prompt_tokens','generated_tokens','seconds'));require(type(pt) is int and type(gt) is int and pt>0 and gt>=0 and isinstance(sec,(int,float)) and math.isfinite(sec) and sec>=0,'Invalid cost')
            require(not pilot.runner.flags(r),'Context flag')
            body=pool.body(k);require(sha(canon(body))==x['request_sha256']==r['request_sha256'],'Request bytes changed')
            row=dict(cell_key=k,arm_id=x['arm_id'],query_key=x['query_key'],review_ids=x['review_ids'],memory_bytes=x['memory_bytes'],reward=lo,request_sha256=r['request_sha256'],raw_sha256=r['raw_sha256'],batch=i+1,packet_id=p['packet_id'],response_id=rid,prompt_tokens=pt,generated_tokens=gt,total_tokens=pt+gt,seconds=sec,image_count=len(body['messages'][0].get('images',[])))
            rows.append(row)
            for q in x['review_ids']:
                logical.append(dict(review_id=q,method=pool.by[q]['method'],arm_id=x['arm_id'],source_cell_key=k,reward=lo))
    require(len(seen)==211 and len(rows)==240 and len(logical)==272,'Scoring/mapping inventory')
    require(len({(r['review_id'],r['arm_id']) for r in logical})==272,'Duplicate logical cell')
    require({(r['review_id'],r['arm_id']) for r in logical}=={(q['review_id'],a['arm_id']) for q in pool.by.values() if q['episode_alias']==pilot.PILOT for a in pool.arms[pilot.PILOT]},'Incomplete logical matrix')
    with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
        t=Path(td);summary=pilot.report(pool,s,t)
        for name in ('summary.json','reward_intervals.json','logical_reward_intervals.json'):
            require(load(t/name)==load(out/name),'Saved report changed: '+name)
    require(summary['cost']['prompt_tokens']['known_sum']==210040 and summary['cost']['generated_tokens']['known_sum']==11452 and abs(summary['cost']['seconds']['known_sum']-3208.968)<1e-6,'Cost mismatch')
    bybody=collections.defaultdict(list)
    for r in rows:bybody[r['request_sha256']].append(r)
    require(len(bybody)==224,'Distinct body inventory')
    repeated=[v for v in bybody.values() if len(v)>1]
    # Different scoring contracts intentionally remain separate; disagreement is descriptive only.
    repeated_diagnostics=[dict(request_sha256=v[0]['request_sha256'],cells=[r['cell_key'] for r in v],answer_equal=len({s['cells'][r['cell_key']]['answer'] for r in v})==1,reward_equal=len({r['reward'] for r in v})==1) for v in repeated]
    return rows,logical,dict(protocol=PROTOCOL,status='pilot_provenance_validated_context_not_certified',scope='posthoc h8ep01 feasibility pilot; single model-assisted reviewer; no target or test evaluation',physical_cells=240,logical_cells=272,distinct_request_bodies=224,unique_scoring_records=211,duplicate_scoring_records=29,duplicate_scoring_conflicts=0,criterion_judgments=480,reward_counts={'0':130,'0.5':7,'1':103},mean_reward=106.5/240,cost=summary['cost'],context=dict(max_prompt=max(r['prompt_tokens'] for r in rows),max_generated=max(r['generated_tokens'] for r in rows),max_reported_total=max(r['total_tokens'] for r in rows),flagged=0,certified=False),same_body_diagnostics=repeated_diagnostics,physical_matrix_sha256=sha(canon(sorted(rows,key=lambda r:r['cell_key']))),logical_matrix_sha256=sha(canon(sorted(logical,key=lambda r:(r['review_id'],r['arm_id'])))),model_calls=0)

def fraction(x):return F(x['numerator'],x['denominator'])
def mean(xs):return sum(xs,F())/len(xs) if xs else None

def metrics(ids,arms,pairs,rewards,avail):
    require(bool(ids),'Empty method')
    structural=F();realized=F();contrast=F();both=F();only_s=F();only_r=F();neither=F();all_covered=positive_covered=0
    for a,b,w in pairs:
        sg=any(avail[q][a]!=avail[q][b] for q in ids);rg=any(rewards[q][a]!=rewards[q][b] for q in ids)
        structural+=w*sg;realized+=w*rg;contrast+=w*mean([abs(rewards[q][a]-rewards[q][b]) for q in ids]);both+=w*(sg and rg);only_s+=w*(sg and not rg);only_r+=w*(rg and not sg);neither+=w*(not sg and not rg)
        all_covered+=rg;positive_covered+=bool(w and rg)
    require(both+only_s+only_r+neither==1,'Pair partition')
    classes=collections.defaultdict(list)
    for a in arms:classes[tuple(rewards[q][a] for q in ids)].append(a)
    return dict(structural_coverage=float(structural),reward_coverage=float(realized),indistinguishability=float(1-realized),mean_reward_contrast=float(contrast),structural_and_reward=float(both),structural_only=float(only_s),reward_only=float(only_r),neither=float(neither),all_pairs_covered=all_covered,positive_pairs_covered=positive_covered,equivalence_classes=list(classes.values()),class_count=len(classes))

def analyze(arms,candidates,weights,probes,logical):
    aids=[a['arm_id'] for a in arms];require(len(aids)==len(set(aids))==16,'Arm inventory')
    ix={a:i for i,a in enumerate(aids)};cs={c['candidate_id']:c for c in candidates};by={q['review_id']:q for q in probes}
    pairs=[(p['a'],p['b'],fraction(p['weight'])) for p in weights];require(len(pairs)==120 and {frozenset((a,b)) for a,b,w in pairs}=={frozenset(p) for p in itertools.combinations(aids,2)} and all(w>=0 for a,b,w in pairs) and sum((w for a,b,w in pairs),F())==1 and sum(w>0 for a,b,w in pairs)==105,'Pair weights')
    rewards={q:{} for q in by};avail={q:{a:cs[p['candidate_id']]['availability'][ix[a]] for a in aids} for q,p in by.items()}
    for r in logical:
        q,a=r['review_id'],r['arm_id'];require(r['method']==by[q]['method'] and a not in rewards[q] and r['reward'] in (0,.5,1),'Logical identity');rewards[q][a]=F(r['reward'])
    require(all(set(v)==set(aids) for v in rewards.values()),'Incomplete matrix')
    perq=[];methods={};subsets=[]
    for q,p in sorted(by.items()):
        r=rewards[q];g=avail[q];yes=mean([r[a] for a in aids if g[a]]);no=mean([r[a] for a in aids if not g[a]])
        perq.append(dict(review_id=q,method=p['method'],candidate_id=p['candidate_id'],question=p['question'],reference_answer=p['reference_answer'],reward_mean=float(mean(list(r.values()))),constant=len(set(r.values()))==1,all_zero=all(v==0 for v in r.values()),evidence_available_arms=sum(g.values()),mean_reward_available=None if yes is None else float(yes),mean_reward_unavailable=None if no is None else float(no),evidence_sensitivity=None if yes is None or no is None else float(yes-no),**metrics([q],aids,pairs,rewards,avail)))
    for m in METHODS:
        ids=sorted(q for q,p in by.items() if p['method']==m);require(len(ids)=={'direct_generation':5,'uniform_evidence':3,'structured_evidence':4,'allocation_discriminative':5}[m],'Method count')
        rs=[r for r in perq if r['method']==m];d=metrics(ids,aids,pairs,rewards,avail);d.update(probes=len(ids),constant_probes=sum(r['constant'] for r in rs),all_zero_probes=sum(r['all_zero'] for r in rs),mean_evidence_sensitivity=sum(r['evidence_sensitivity'] for r in rs if r['evidence_sensitivity'] is not None)/sum(r['evidence_sensitivity'] is not None for r in rs) if any(r['evidence_sensitivity'] is not None for r in rs) else None)
        zz=[dict(method=m,review_ids=list(sub),**metrics(sub,aids,pairs,rewards,avail)) for sub in itertools.combinations(ids,3)];subsets.extend(zz)
        d['equal_count_3']={k:dict(mean=sum(r[k] for r in zz)/len(zz),min=min(r[k] for r in zz),max=max(r[k] for r in zz)) for k in ('structural_coverage','reward_coverage','mean_reward_contrast','class_count')};d['equal_count_subsets']=len(zz);methods[m]=d
    return dict(protocol='bamo-h8-posthoc-pilot-discrimination-v1',scope='h8ep01 only; descriptive, observed proxy reward; no target transfer or population inference',method_metrics=methods,probe_metrics=perq,equal_count_subsets=subsets,model_calls=0)

def export(a):
    pilot.setup();pool=pilot.actual_pool(a);out=a.collection;archive=a.output
    require(not archive.exists(),'Output exists; choose new --output')
    require(not any(archive.resolve().is_relative_to(p.resolve()) for p in (a.pool,a.selection,a.semantic,a.diagnosis,out)),'Output overlaps input')
    with (out/'.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        rows,logical,summary=validate(pool,out)
        ep=pilot.PILOT;d=a.pool/ep
        probes=[q for q in pool.by.values() if q['episode_alias']==ep]
        analysis=analyze(pool.arms[ep],load(d/'candidate_evidence.json'),load(d/'pair_weights.json'),probes,logical)
        files={};sources={}
        def add(n,p):require(n not in files,'Duplicate archive name');files[n]=p.read_bytes();sources[n]=p
        # Compact pilot-only export: full local manifests verified above; raw original images and other-episode payloads are not exported.
        for p in sorted(d.rglob('*')):
            if p.is_file() and p.suffix=='.json' or p.is_file() and p.parent.name in ('prefixes','images'):
                add('inputs/'+p.relative_to(a.pool).as_posix(),p)
        for label,root in [('pool',a.pool),('selection',a.selection),('semantic',a.semantic),('diagnosis',a.diagnosis)]:
            add('locks/'+label+'/summary.json',root/'summary.json')
            if (root/'manifest.json').is_file():add('locks/'+label+'/manifest.json',root/'manifest.json')
        for name in ('locked_probes.json','exact_query_groups.json','semantic_audit.json','review_decisions.json'):add('semantic/'+name,a.semantic/name)
        for name in ('request_plan_private.json','state.json','summary.json','reward_intervals.json','logical_reward_intervals.json'):add('collection/'+name,out/name)
        for i in range(1,4):
            bd=out/f'batch_{i:03d}'
            for n in ('scoring_packet.json','scoring_mapping_private.json','score_decisions.json'):add('collection/'+bd.name+'/'+n,bd/n)
            for p in sorted((bd/'raw').glob('*.json')):add('collection/'+bd.name+'/raw/'+p.name,p)
        for mod in (pilot,pilot.runner,base,pilot.gen,pilot.sem,pilot.sem.ex):
            p=Path(mod.__file__);add('scripts/'+p.name,p)
        add('scripts/'+Path(__file__).name,Path(__file__))
        summary['script_sha256']=digest(Path(__file__));summary['archive_scope']='compact pilot payloads + full plan and local source manifest locks; not a standalone reconstruction of all five input pools'
        for n,obj in [('audit/summary.json',summary),('audit/physical_rewards.json',sorted(rows,key=lambda r:r['cell_key'])),('audit/logical_rewards.json',sorted(logical,key=lambda r:(r['review_id'],r['arm_id']))),('analysis/discrimination.json',analysis)]:files[n]=(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
        require(all(p.read_bytes()==files[n] for n,p in sources.items()),'Source changed during export')
        files['manifest.json']=(json.dumps({'protocol':PROTOCOL,'files':{n:sha(b) for n,b in sorted(files.items())}},indent=2,sort_keys=True)+'\n').encode()
        archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n,b in sorted(files.items()):
                info=zipfile.ZipInfo(n,date_time=(2026,12,2,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
        with zipfile.ZipFile(archive) as z:require(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(n)==b for n,b in files.items()),'Archive verification failed')
        print(json.dumps(dict(audit=summary,method_metrics=analysis['method_metrics'],archive=str(archive),archive_sha256=digest(archive),archive_files=len(files)),indent=2,ensure_ascii=False))

def selftest(a):
    pilot.setup();seen={}
    for i,p in enumerate(a.packets):check_scores(load(p),load(a.score_dir/f'h8_score_decisions_batch_{i+1:03d}.json'),i,seen)
    require(len(seen)==211,'Actual score inventory')
    # Known weighted pair case: structure splits a/b and a/c; rewards split a/c and b/c.
    arms=['a','b','c'];pairs=[('a','b',F(1,2)),('a','c',F(1,3)),('b','c',F(1,6))];r={'q':{'a':F(0),'b':F(0),'c':F(1)}};g={'q':{'a':0,'b':1,'c':1}}
    v=metrics(['q'],arms,pairs,r,g)
    require(v['structural_coverage']==5/6 and v['reward_coverage']==.5 and v['mean_reward_contrast']==.5 and v['structural_only']==.5 and v['reward_only']==1/6 and v['class_count']==2,'Weighted metric test')
    # Exact score tamper must fail.
    p=load(a.packets[0]);d=load(a.score_dir/'h8_score_decisions_batch_001.json');d['rows'][0]['notes']+=' tampered'
    try:check_scores(p,d,0,{})
    except ValueError:pass
    else:raise ValueError('Tamper not rejected')
    print('H8 audit self-test passed: actual 240 scores, 211 unique records, 29 duplicates, no conflicts; synthetic weighted metrics and score tamper rejection. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--packets',nargs=3,type=Path);p.add_argument('--score-dir',type=Path,default=Path.home()/'Downloads');p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--decisions',type=Path,default=Path.home()/'Downloads/h8_semantic_review_decisions_v1.json');p.add_argument('--output',type=Path,default=Path.home()/'Downloads/bamo_h8_reward_pilot_audit_v1.zip');a=p.parse_args()
    root=pilot.ROOT;a.pool=root/'h8_allocation_evidence_v1';a.selection=root/'h8_evidence_selection_v1';a.semantic=root/'h8_semantic_lock_v1';a.diagnosis=root/'h8_probe_failure_diagnosis_v1';a.collection=root/'h8_reward_pilot_v1'
    if a.self_test:
        if a.packets is None:a.packets=[a.collection/f'batch_{i:03d}'/'scoring_packet.json' for i in range(1,4)]
        selftest(a)
    else:export(a)
if __name__=='__main__':main()
