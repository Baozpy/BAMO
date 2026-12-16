#!/usr/bin/env python3
"""Step40B. Test eight combinations of three groups of whole notes on two old cases.
No new QA, image access, or sketch writing. Local calls only via explicit run/resume.
"""
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

BASE = Path('results/step33')
LOCK = BASE/'yanami_step40b_sketch_subsets_lock_v1'
RUN = BASE/'yanami_step40b_sketch_subsets_run_v1'
PARENT = '18bbe63b0016544c120bd8da5c8611233fff61f26a6a9301ad4e259807a46909'
LOCK_A = '57078009fc5a1d12221cffac6cb1a717a5e0dbe55e12c41c073bfe42bcaa2d7d'
RUN_A = '6d22efefcac70cc80577a8548026dc78a0d732afafd63c3021ff348998055ee1'
N = 24
ARMS = ('text','target_only','peer_only','same_turn','others_only','without_peer','without_target','full')
PLAN = {
    'scope':'Two selected historical cases. Two alias schemes per case, not independent replications.',
    'groups':'Three bits in increasing order denote target I3, peer I2, and all remaining notes as a bundle. Names refer to original physical aliases. Keep note order, wording, history, question and response contract fixed.',
    'primary':'For each case check whether the two notes first uploaded together suffice under both alias schemes. This candidate uses history structure only. The hypothesis was formed after seeing both cases.',
    'secondary':'Target only and all except target probe sufficiency and leave-one-out dependence. Target-dependent subsets are retrospective diagnostics. Minimum cost refers only to the eight tested combinations.',
    'scoring':'One exact alias, or UNKNOWN (abstention, not correct). Invalid format and operational failures unresolved. Require both aliases correct for robust success. A known failure precludes robust success.',
    'accounting':'UTF-8 bytes of canonical history plus the exact serialized notes block including header and line breaks. Excludes other task framing. Specific to Step40. Also report prompt bytes and observed prompt_eval_count.',
    'limits':'Subset size, wording, placement and omitted aliases may cue answers. No equal-token claim. No claim about generalization, actual write savings, or the original free-response score. No prospective authorization.',
    'parent_script_sha256':PARENT,'parent_lock':LOCK_A,'parent_run':RUN_A,'new_cap':N,'arms':list(ARMS)
}

def check(c,msg):
    if not c: raise ValueError(msg)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def script_sha():
    return digest(Path(__file__).read_bytes())

def parent():
    path=Path(__file__).resolve().with_name('run_step40a_sketch_ablation.py')
    check(path.is_file() and not path.is_symlink(),'Keep original Step40A script beside Step40B')
    data=path.read_bytes()
    check(digest(data)==PARENT,'Step40A script changed')
    ns={'__name__':'verified40a','__file__':str(path)}
    exec(compile(data,str(path),'exec'),ns)
    return SimpleNamespace(**ns)

def prior(root,p,items):
    lock=p.reader(root/p.LOCK,LOCK_A)
    run=p.reader(root/p.RUN,RUN_A)
    jobs,bodies=p.schedule(items)
    check(lock('protocol.json')==p.protocol() and lock('jobs_private.json')==jobs,'Step40A lock replay')
    check(run('authorization.json')==dict(lock_manifest_sha256=LOCK_A,script_sha256=PARENT,authorized_generation=16),'Step40A authorization')
    old={}
    for j in jobs:
        key=j['request_sha256']
        intent=run('generation/intents/'+key+'.json')
        receipt=run('generation/receipts/'+key+'.json')
        check(intent==receipt['intent']==dict(cell=key,model=p.TAG,digest=p.DIGEST,request_sha256=key)
              and digest(p.pack(bodies[key]))==key,'Step40A request link')
        old[key]=receipt['result']
    report=p.report(jobs,old)
    summary=run('summary.json')
    check(summary['lock_manifest_sha256']==LOCK_A and summary['status']=='step40a_exploratory_complete'
          and all(summary[k]==v for k,v in report.items()),'Step40A summary replay')
    check(report['strict_cases']==1 and report['unresolved_cases']==0 and report['outcomes']['room/both_schemes'] is True,'Step40A pattern')
    return old

def joint_upload(history):
    seen=set()
    joint=[]
    for t in history:
        fresh=[]
        for part in t['parts']:
            if part['type']=='image' and part['alias'] not in seen:
                seen.add(part['alias'])
                fresh.append(part['alias'])
        if t['role']=='user' and len(fresh)>1:
            joint.append(fresh)
    check(len(joint)==1 and set(joint[0])=={'I2','I3'},'Unexpected same-turn image group')
    return set(joint[0])

def design(p,items):
    jobs=[]; bodies={}
    header='Stored image notes:\n'
    for name,c in p.CASES.items():
        x=items[name]
        together=joint_upload(x['history'])
        original=[i['alias'] for i in x['images']]
        blocks=[{'I3'},together-{'I3'},set(original)-together]
        check(all(blocks) and len(original)==len(set(original)),'Three nonempty physical groups')
        for order in p.ORDERS:
            plain,target,aliases=p.make(x,c,order,'text')
            full,t2,a2=p.make(x,c,order,'full')
            check(target==t2 and aliases==a2,'Target mismatch')
            msg=full['messages'][0]['content']
            left,mid,tail=msg.partition(header)
            check(mid and msg.count(header)==1,'Notes header')
            encoded,sep,right=tail.partition('\n')
            notes=json.loads(encoded)
            check(sep and left+right==plain['messages'][0]['content'],'Unexpected text change')
            check(len(notes)==len(original) and {n['alias'] for n in notes}==set(aliases),'Note coverage')
            rename={'I2':'I3','I3':'I2'} if order=='relabel' else {}
            for tag,note in zip(original,notes):
                check(note==dict(alias=rename.get(tag,tag),note=x['sketches'][tag]),'Alias-to-note mismatch')
            history=json.loads(left.split('\nHistory:\n',1)[1].strip())
            check(len(p.pack(history))==len(p.pack(x['history'])),'History cost changed')
            for bit,arm in enumerate(ARMS):
                kept=set().union(*(g for i,g in enumerate(blocks) if bit & (1<<i)))
                selected=[n for tag,n in zip(original,notes) if tag in kept]
                block=header+p.pack(selected).decode()+'\n' if selected else ''
                request=copy.deepcopy(plain)
                request['messages'][0]['content']=left+block+right
                if bit in (0,7):
                    check(request==(plain if bit==0 else full),'Parent endpoint changed')
                key=digest(p.pack(request))
                check(key not in bodies,'Request collision')
                bodies[key]=request
                jobs.append(dict(case=name,order=order,arm=arm,expected=target,aliases=aliases,
                    original_notes=[t for t in original if t in kept],request_sha256=key,reused=bit in (0,7),
                    memory_bytes=len(p.pack(history))+len(block.encode()),notes_bytes=len(block.encode()),
                    prompt_bytes=len(request['messages'][0]['content'].encode())))
    check(len(jobs)==32 and sum(not j['reused'] for j in jobs)==N,'Workload')
    for case in p.CASES:
        for arm in ARMS:
            pair=[j for j in jobs if j['case']==case and j['arm']==arm]
            check(len(pair)==2 and len({(j['memory_bytes'],j['prompt_bytes']) for j in pair})==1,'Alias cost mismatch')
    return sorted(jobs,key=lambda j:j['request_sha256']),bodies

def inputs(root,p):
    items=p.sources(root)
    old=prior(root,p,items)
    jobs,bodies=design(p,items)
    check({j['request_sha256'] for j in jobs if j['reused']}==set(bodies)&set(old),'Prior request reuse')
    return jobs,bodies,{k:old[k] for k in bodies if k in old}

def protocol():
    return dict(PLAN,script_sha256=script_sha())

def costs(p,jobs):
    out={}
    for case in p.CASES:
        opts={j['arm']:j for j in jobs if j['case']==case and j['order']=='original'}
        full=opts['full']; both=opts['same_turn']
        out[case]=dict(memory_bytes={k:opts[k]['memory_bytes'] for k in ARMS},
              same_turn_notes=2,full_notes=len(full['original_notes']),
              same_turn_note_bytes_saved_pct=round(100*(1-both['notes_bytes']/full['notes_bytes']),4),
              same_turn_total_bytes_saved_pct=round(100*(1-both['memory_bytes']/full['memory_bytes']),4))
    return out

def lock(root,p):
    p.deps(root)
    jobs,_,reuse=inputs(root,p)
    summary=dict(status='step40b_locked_authorization_pending',parent_replay_slots=16,cases=2,
            subsets_per_case=8,logical_slots=len(jobs),reused_slots=len(reuse),
            generation_authorization_required=N,model_calls=0,case_costs=costs(p,jobs),**p.FLAGS)
    files={'protocol.json':p.pack(protocol()),'jobs_private.json':p.pack(jobs),'summary.json':p.pack(summary)}
    files['manifest.json']=p.pack({k:digest(v) for k,v in files.items()})
    dest=root/LOCK
    check(not dest.is_symlink(),'Unsafe lock')
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/'new';stage.mkdir()
            for k,data in files.items(): (stage/k).write_bytes(data)
            stage.rename(dest)
    check(dest.is_dir() and {f.name for f in dest.iterdir()}==set(files) and
          all(not (dest/k).is_symlink() and (dest/k).read_bytes()==v for k,v in files.items()),'Prior lock preserved')
    return dict(summary,lock_manifest_sha256=digest(files['manifest.json']))

def report(p,jobs,results):
    check(set(results)=={j['request_sha256'] for j in jobs},'Result coverage')
    data={}
    for case in p.CASES:
        table={}
        for arm in ARMS:
            js={j['order']:j for j in jobs if j['case']==case and j['arm']==arm}
            ans={}; correct=[]; tokens={}
            for order in p.ORDERS:
                j=js[order];v=results[j['request_sha256']]
                ans[order]=p.label(j,v)
                tokens[order]=v.get('telemetry',{}).get('prompt_eval_count')
                correct.append(None if ans[order] in ('unresolved','invalid_format') else ans[order]==j['expected'])
            ok=False if False in correct else (None if None in correct else True)
            table[arm]=dict(answers=ans,both_correct=ok,memory_bytes=js['original']['memory_bytes'],
                prompt_bytes=js['original']['prompt_bytes'],prompt_eval_count=tokens)
        valid=[v['memory_bytes'] for v in table.values() if v['both_correct'] is True]
        possible=[v['memory_bytes'] for v in table.values() if v['both_correct'] is not False]
        best=min(valid) if valid else None
        without=table['without_target']['both_correct']
        data[case]=dict(same_turn_sufficient=table['same_turn']['both_correct'],
            target_only_sufficient=table['target_only']['both_correct'],
            without_target_both_correct=without,
            cheapest_confirmed=[k for k,v in table.items() if v['both_correct'] is True and v['memory_bytes']==best],
            minimum_tested_bytes_bounds=[min(possible) if possible else None,best],
            unresolved_slots=sum(a in ('invalid_format','unresolved') for v in table.values() for a in v['answers'].values()),
            by_arm=table)
    return data

def execute(out,p,a,diag,jobs,bodies,api,verify,resume,verbose=True):
    pending=[j['request_sha256'] for j in jobs if not j['reused']]
    check(len(pending)==N and len(set(pending))==N,'New job count')
    gen=out/'generation'
    check(not gen.is_symlink(),'Unsafe journal')
    for s in ('intents','receipts'):
        d=gen/s
        check(not d.is_symlink(),'Unsafe journal directory')
        d.mkdir(exist_ok=True,parents=True)
        check(all(f.is_file() and not f.is_symlink() for f in d.iterdir()),'Unsafe journal entry')
    files=lambda s:{f.name for f in (gen/s).iterdir()}
    order=[k+'.json' for k in pending]
    existing=files('intents')
    check(files('receipts')<=existing and existing==set(order[:len(existing)]),'Invalid journal prefix')
    ident=dict(tag=p.TAG,digest=p.DIGEST)
    results={}
    for i,k in enumerate(pending,1):
        body=bodies[k]
        check(digest(p.pack(body))==k and body['model']==p.TAG and body['messages'][0]['images']==[],'Request mismatch')
        if k+'.json' not in existing:verify()
        v=a.call_once(out,'generation',k,body,ident,api,
            lambda raw,ps,idn:a.parse_generation(raw,ps,idn,{'diag':diag}),resume,N)
        results[k]=v
        if verbose:print(json.dumps(dict(completed=i,total=N,status=v['status'])),flush=True)
    check(files('intents')==files('receipts')==set(order),'Incomplete journal')
    return results

def run(root,p,pin,cap,resume):
    check(pin and cap==N,'Pass lock manifest and authorize exactly 24 new generation calls')
    locked=p.reader(root/LOCK,pin)
    check(locked('protocol.json')==protocol(),'Changed protocol')
    jobs,bodies,old=inputs(root,p)
    check(locked('jobs_private.json')==jobs and locked('summary.json')['generation_authorization_required']==N,'Changed schedule')
    a,diag=p.deps(root)
    check((a.TAG,a.GDIG)==(p.TAG,p.DIGEST),'Generator mismatch')
    api,verify=p.api_for(diag)
    out=root/RUN
    auth=dict(lock_manifest_sha256=pin,script_sha256=script_sha(),authorized_generation=N)
    with (root/BASE/'.step40b_guard').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Sealed result preserved')
        if resume:
            check(out.is_dir() and a.read(out/'authorization.json')==auth,'Resume requires same unsealed run')
        else:
            check(not out.exists(),'Run exists. Only use resume for unfinished work.')
            verify()
            out.mkdir()
            a.journal(out/'authorization.json',auth)
        try:
            new=execute(out,p,a,diag,jobs,bodies,api,verify,resume)
        except a.Paused:
            return dict(status='step40b_paused_attempt_consumed',resume_only=True,**p.FLAGS)
        result=dict(status='step40b_exploratory_complete',lock_manifest_sha256=pin,prior_run_sha256=RUN_A,
            generation_attempt_slots=len(new),reused_slots=len(old),logical_slots=len(jobs),
            interrupted_without_receipt=sum(v['status']=='interrupted' for v in new.values()),
            outcomes=report(p,jobs,dict(old,**new)),scope=PLAN['limits'],**p.FLAGS)
        a.save_equal(out/'summary.json',result)
        return dict(result,run_manifest_sha256=a.seal(out))

def selftest(root,p):
    a,diag=p.deps(root)
    items={}
    for name,c in p.CASES.items():
        imgs=[dict(alias='I'+str(i),source_image_index=c['source'] if i==3 else str(i))
              for i in range(1,6 if name=='room' else 5)]
        notes={x['alias']:'Note '+x['alias'] for x in imgs}
        notes['I3']='. '.join(c['cue']+c['control'])
        h=[dict(role='user' if i==1 else 'assistant',parts=[dict(type='image',**x) for x in group])
           for i,group in enumerate((imgs[:1],imgs[1:3],imgs[3:]))]
        items[name]=dict(images=imgs,history=h,sketches=notes,question='Which image? '+name,reference_answer='Do not leak this text')
    jobs,bodies=design(p,items)
    old_keys=set(p.schedule(items)[1])
    check(set(bodies)&old_keys=={j['request_sha256'] for j in jobs if j['reused']},'Endpoint reuse')
    old={j['request_sha256']:dict(scoreable=True,candidate_answer='UNKNOWN' if j['arm']=='text' else j['expected']) for j in jobs if j['reused']}
    calls=set()
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=p.TAG,digest=p.DIGEST,context_length=32768)])
        k=digest(p.pack(body))
        check(k not in calls|old_keys,'Repeated POST')
        calls.add(k)
        j=next(j for j in jobs if j['request_sha256']==k)
        answer=j['expected'] if 'I3' in j['original_notes'] else 'UNKNOWN'
        return dict(model=p.TAG,done=True,done_reason='stop',prompt_eval_count=250,eval_count=1,message=dict(content=answer))
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        r=execute(out,p,a,diag,jobs,bodies,mock,lambda:None,False,False)
        test=report(p,jobs,dict(old,**r))
        check(all(t['cheapest_confirmed']==['target_only'] and t['same_turn_sufficient'] and not t['without_target_both_correct'] for t in test.values()),'Scoring')
        k=next(j['request_sha256'] for j in jobs if j['arm']=='same_turn')
        (out/'generation'/'receipts'/(k+'.json')).unlink()
        r=execute(out,p,a,diag,jobs,bodies,mock,lambda:None,True,False)
        test=report(p,jobs,dict(old,**r))
        check(len(calls)==N and sum(t['same_turn_sufficient'] is None for t in test.values())==1,'Resume or missing outcome')
    return dict(status='step40b_self_test_passed',synthetic_slots=32,reused=8,mock_new=N,
                identity_and_cost_checks=True,interruption_no_retry=True,model_calls=0,**p.FLAGS)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['self-test','lock','run','resume'])
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--lock-manifest')
    parser.add_argument('--authorize-generation-calls',type=int)
    args=parser.parse_args()
    root=args.root.resolve()
    p=parent()
    if args.action=='self-test':result=selftest(root,p)
    elif args.action=='lock':result=lock(root,p)
    else:result=run(root,p,args.lock_manifest,args.authorize_generation_calls,args.action=='resume')
    print(json.dumps(result,indent=2))
