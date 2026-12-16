#!/usr/bin/env python3
"""BAMO Step40D. Old 40-component free-response QA. No new source data or image writes."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
LOCK=BASE/'yanami_step40d_joint_upload_qa_lock_v1'
RUN=BASE/'yanami_step40d_joint_upload_qa_run_v1'
C_SHA='9ba9ad5f3e2a942d79b367315643d4ac3734ee2ce059e2e1920a558b34a72220'
AUDIT='c1ab9f405e5bd6126ce251fc9400baca358267d19f28f8c16019bc56435f859e'
SELECTION='9955c042623de8f1b8013fb5bce88d88f8c909b48ab895ff579ee420698619ba'
G,J=80,84
ARMS=('D','S','trigger_full','joint','first')
FLAGS=dict(test_qa_read=0,new_pool_histories_decoded=0,new_source_qa_read=0,network_downloads=0,
           new_sketch_writes=0,original_results_changed=False,prospective_evidence=False,
           calibration_authorized=False,independent_human_gold=False,context_truncation_certified=False)
PLAN=dict(version='step40d_joint_upload_qa_v1',step40c_manifest=AUDIT,selection=SELECTION,
    allocation='Step40C union of fresh joint user uploads. No trigger gives D. First selects the earliest k distinct images per episode, matching k exactly. Trigger_full chooses S on the same trigger.',
    primary='Paired joint minus first original free-response correct count across 38 old components excluding the two discovery cases. Report all 152 questions and the five components with differing sets.',
    secondary='Compare joint with D, trigger_full and S. Report fixes and losses, all 40, discovery cases, and capability details. Count each episode-question once. All costs use Step35 block serialization, without model RAM or token costs.',
    scoring='Original automatic labels on sealed D/S. Same Step35 renderer and Step33 judge for new answers. Reuse exact old D/S judge bodies when labels agree. Conflicting old labels for one body give unknown. Shared unknowns cancel. Keep unscoreable generation as unknown. No retries.',
    scope='Post hoc on reused data. Equal image writes need not mean equal bytes. No significance, held-out, human gold, calibration, or equivalence claim. No Step39C relabel or Step40 alias answers used as original QA outcomes.',
    generation_cap=G,judge_cap_including_four_smokes=J)

def check(value,msg):
    if not value: raise ValueError(msg)

def pack(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()

def sha(data):return hashlib.sha256(data).hexdigest()

def load(path,pin):
    check(path.is_file() and not path.is_symlink() and sha(path.read_bytes())==pin,'Missing or changed '+str(path))
    spec=importlib.util.spec_from_file_location('verified40d_'+path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def modules(root):
    src=root/'experiments/step33'
    c=load(src/'audit_step40c_joint_uploads.py',C_SHA)
    z,b,r,ctx,w=c.dependencies()
    p=z.parent()
    s=load(src/'run_step34_static_calibration.py',w.STATIC_SHA)
    q=load(src/'run_step33_development_qa.py',s.QA_SHA)
    a=q.load_acq(root)
    co=a.module(root,'cohort')
    ms=dict(cohort=co,context=ctx,judge=a.module(root,'judge'),diag=co.mod(root,'diag'),identity=co.mod(root,'identity'))
    return SimpleNamespace(c=c,b=b,r=r,p=p,w=w,s=s,q=q,a=a,ms=ms)

def selected(root,m):
    # Recompute and bind both deterministic rules before decoding old QA.
    c,b,r,p,w=m.c,m.b,m.r,m.p,m.w
    get=p.reader(root/c.OUT,AUDIT)
    rows=c.histories(root,b,m.ms['context'])
    check(sha(pack(rows))==SELECTION and rows==get('selection_private.json'),'Selection replay')
    detail=get('details_private.json')
    sm=get('summary.json')
    check(sm['script_sha256']==C_SHA and sm['selection_sha256']==SELECTION and set(detail)==set(rows),'Audit identity')
    seeds={e for e,t in detail.items() if t['discovery']}
    ids=b.source(root,'static_calibration_lock','binding_private.json')
    index={(v['scenario'],v['sample_id']):v for v in b.source(root,'context_plan','context_plans_private.json')}
    plans={e:index[t['scenario'],t['sample_id']] for e,t in ids.items()}
    records=b.extract(b.source(root,'history_inventory','histories_private.json',True),
                      {v['source_history_sha256'] for v in plans.values()},400)
    notes=p.reader(root/w.WR,r.EXTRA[r.W])('sketches_private.json')
    c.price(rows,notes,w)
    eps={}
    for e,t in rows.items():
        check(all(detail[e][k]==v for k,v in t.items()),'Step40C price or allocation')
        plan=plans[e]
        h,aliases=m.ms['context'].materialize(records[plan['source_history_sha256']])
        check(len(t['first'])==len(t['keep'])<t['q'] and t['first']==list(aliases.values())[:len(t['keep'])],'First-k control')
        eps[e]=dict(history=h,aliases=aliases,levels={},plan=plan,sketches=notes[e])
    check(len(seeds)==2 and all(rows[e]['groups']==[['I2','I3']] for e in seeds),'Discovery scope')
    return rows,eps,seeds

def schedule(m,rows,eps,seeds,qa):
    # gen_body receives history and question only. Neither metadata nor labels select notes.
    jobs={}; bodies={}; links=[]; costs={}
    for e,t in sorted(rows.items()):
        x=eps[e]; keys=t['all_images']
        sets={'D':[],'S':keys,'trigger_full':keys if t['keep'] else [],'joint':t['keep'],'first':t['first']}
        notes={k:{a:x['sketches'][a] for a in v} for k,v in sets.items()}
        costs[e]={k:dict(images=len(v),memory_bytes=t['D_bytes']+len(m.w.block(notes[k]).encode())) for k,v in sets.items()}
        check(costs[e]['joint']['memory_bytes']==t['subset_bytes'] and costs[e]['S']['memory_bytes']==t['S_bytes']
              and all(v['memory_bytes']<=min(x['plan']['budget_caps']) for v in costs[e].values()),'Byte accounting')
        check([z['qa_index'] for z in qa[e]]==list(range(4)) and {z['capability'] for z in qa[e]}==m.a.CAPABILITIES,'QA scope')
        for i,z in enumerate(qa[e]):
            mapping={'D':m.s.key(e,'D'*len(keys),i),'S':m.w.key(e,i)}
            mapping['trigger_full']=mapping['S' if t['keep'] else 'D']
            for policy in ('joint','first'):
                keep=sets[policy]
                if not keep:
                    mapping[policy]=mapping['D']
                    continue
                body=m.w.eval_body(m.q,m.a,m.ms,dict(x,sketches=notes[policy]),z['question'])
                check(body['messages'][0]['images']==[] and body['model']==m.a.TAG,'Payload')
                digest=sha(pack(body)); k=sha(pack(['step40d',e,i,keep]))
                job=dict(group=k,episode=e,qa_index=i,aliases=keep,request_sha256=digest)
                check(jobs.setdefault(k,job)==job and bodies.setdefault(k,body)==body,'Allocation alias collision')
                mapping[policy]=k
            links.append(dict(e=e,i=i,cap=z['capability'],discovery=e in seeds,groups=mapping))
    return [jobs[k] for k in sorted(jobs)],bodies,links,costs

def totals(costs,episodes):
    return {arm:{field:sum(costs[e][arm][field] for e in episodes) for field in ('images','memory_bytes')} for arm in ARMS}

def baseline(m,eps,qa,links,dread,sread,el,spec):
    # Only consumed groups are decoded from the sealed journals.
    old={}; cache={}; judge_ids={}; endpoints=set()
    for arm,read,plan in [('D',dread,dread('bound_generation_plan_private.json')),('S',sread,el('generation_plan_private.json'))]:
        by={v['group']:v for v in plan}
        obs=read('group_results_private.json')
        prior_links=read('judge_links_private.json')
        check(len(by)==len(plan)==(480 if arm=='D' else 160) and set(obs)==set(by),'Prior coverage')
        for link in links:
            e,i=link['e'],link['i'];x=eps[e];z=qa[e][i];k=link['groups'][arm];g=by[k]
            body=(m.q.gen_body(m.a,m.ms,x,'D'*x['plan']['q'],z) if arm=='D'
                  else m.w.eval_body(m.q,m.a,m.ms,x,z['question']))
            h=sha(pack(body));endpoints.add(h)
            check((g['episode'],g['qa_index'],g['capability'],g['request_sha256'])==(e,i,z['capability'],h),'Old request')
            def receipt(kind,key,digest,model):
                intent=read(kind+'/intents/'+key+'.json')
                rec=read(kind+'/receipts/'+key+'.json')
                check(rec['intent']==intent==dict(cell=key,model=model['tag'],digest=model['digest'],request_sha256=digest),'Prior intent')
                return rec['result']
            gen=receipt('generation',k,h,spec['identity']['generator'])
            check(gen['scoreable'],'Expected resolved endpoint')
            jb=m.q.judge_body(m.a,m.ms,spec['identity'],x,z,gen['candidate_answer'])
            j=sha(pack(jb))
            check(prior_links[k]==j,'Judge binding')
            score=receipt('judge',j,j,spec['identity']['judge'])
            check(obs[k]==m.a.observation(gen,score) and obs[k]['interval'] in ([0,0],[1,1]),'Old verdict')
            old[k]=obs[k];judge_ids[k]=j
            cache.setdefault(j,set()).add(obs[k]['interval'][0])
    return old,cache,judge_ids,endpoints

def paired(links,arm,res,judge_ids):
    net=[0,0]; count=Counter(); loss=set(); win=set()
    for z in links:
        k=z['groups']['joint']; j=z['groups'][arm]
        a,b=res[k]['interval'],res[j]['interval']
        if k==j or (judge_ids.get(k) is not None and judge_ids.get(k)==judge_ids.get(j) and a==b):
            lo=hi=0
        else:lo,hi=a[0]-b[1],a[1]-b[0]
        net[0]+=lo; net[1]+=hi
        label='fix' if lo>0 else 'loss' if hi<0 else 'tie' if lo==hi==0 else 'unknown'
        count[label]+=1
        if label=='loss':loss.add(z['e'])
        if label=='fix':win.add(z['e'])
    return dict(n=len(links),net_correct=net,fix=count['fix'],loss=count['loss'],tie=count['tie'],
                unknown=count['unknown'],components_any_fix=len(win),components_any_loss=len(loss))

def panel(links,costs,res,judge_ids):
    episodes={z['e'] for z in links}
    scores={k:[sum(res[z['groups'][k]]['interval'][i] for z in links) for i in (0,1)] for k in ARMS}
    return dict(components=len(episodes),questions=len(links),correct=scores,cost=totals(costs,episodes),
                joint_minus={arm:paired(links,arm,res,judge_ids) for arm in ('first','D','trigger_full','S')})

def prepare(root,m):
    rows,eps,seeds=selected(root,m)
    p,r,w=m.p,m.r,m.w
    d=p.reader(root/m.s.RUN,w.STATIC_RUN)
    s=p.reader(root/w.ER,r.EXTRA[r.S])
    el=p.reader(root/w.EL,m.b.PINS[r.L])
    spec=el('protocol.json')
    check(spec['write_run_manifest_sha256']==r.EXTRA[r.W] and spec['script_sha256']==w.digest(w.__file__)
          and spec['static_run']==w.STATIC_RUN and pack(spec['official_protocol'])==pack(m.a.official_protocol(m.ms)),'Step35 protocol')
    check(s('summary.json')['eval_lock_manifest_sha256']==m.b.PINS[r.L],'S run')
    qa=d('qa_private.json')
    check(set(qa)==set(eps),'Old questions')
    jobs,bodies,links,costs=schedule(m,rows,eps,seeds,qa)
    old,cache,judge_ids,endpoints=baseline(m,eps,qa,links,d,s,el,spec)
    check(len(jobs)==len(bodies)==len({j['request_sha256'] for j in jobs})==G and
          not endpoints.intersection(j['request_sha256'] for j in jobs),'Generation count or collision')
    check(len(links)==160 and sum(z['groups']['joint']!=z['groups']['first'] for z in links)==28 and
          sum(z['groups']['joint']!=z['groups']['first'] and not z['discovery'] for z in links)==20,'Control overlap')
    cost=totals(costs,rows)
    check([cost[a]['images'] for a in ARMS]==[0,183,64,28,28] and
          [cost[a]['memory_bytes'] for a in ARMS[:4]]==[126618,189732,148365,136939],'Cost replay')
    base={a:sum(old[z['groups'][a]]['interval'][0] for z in links) for a in ARMS[:3]}
    check(list(base.values())==[151,154,154],'Original endpoint results')
    protocol=dict(PLAN,script_sha256=sha(Path(__file__).read_bytes()),audit_script_sha256=C_SHA,
        static_run=w.STATIC_RUN,sketch_run=r.EXTRA[r.S],sketch_lock=m.b.PINS[r.L],write_run=r.EXTRA[r.W],
        identity=spec['identity'],official_protocol=spec['official_protocol'])
    info=dict(status='step40d_locked_authorization_pending',components=40,old_qa_questions=160,
        triggered=13,unchanged_D_questions=108,joint_new=52,first_additional=28,
        outside_discovery_differing_components=5,planned_costs=cost,old_correct=base,
        generation_authorization_required=G,judge_authorization_required=J,model_calls=0,**FLAGS)
    files={'protocol.json':protocol,'jobs_private.json':jobs,'links_private.json':links,'costs_private.json':costs,'summary.json':info}
    return SimpleNamespace(**locals())

def execute(m,x,out,api,resume,verbose=True):
    a,q,ms=m.a,m.q,m.ms
    ident=x.spec['identity']
    for i,(e,z,answer,expected) in enumerate(q.smoke_cases(),1):
        body=q.judge_body(a,ms,ident,e,z,answer)
        v=a.call_once(out,'smoke',f'{i:02d}',body,ident['judge'],api,ms['judge'].parse_response,resume,4)
        check(v['operational_compatible'] and v['verdict']==expected,'Smoke failed. Keep all records.')
    gen={}; pending={}; refs={}
    for i,job in enumerate(x.jobs,1):
        k=job['group']; body=x.bodies[k]
        check(sha(pack(body))==job['request_sha256'],'Generation hash')
        v=a.call_once(out,'generation',k,body,ident['generator'],api,lambda raw,ps,idn:a.parse_generation(raw,ps,idn,ms),resume,G)
        gen[k]=v
        if v['scoreable']:
            e=job['episode'];z=x.qa[e][job['qa_index']]
            jb=q.judge_body(a,ms,ident,x.eps[e],z,v['candidate_answer'])
            h=sha(pack(jb));refs[k]=h
            if h not in x.cache:check(pending.setdefault(h,jb)==jb,'Judge collision')
        if verbose and (i%10==0 or i==len(x.jobs)):a.emit(dict(phase='generation',completed=i,total=len(x.jobs)))
    a.save_equal(out/'judge_links_private.json',refs)
    judges={}
    for i,(h,body) in enumerate(sorted(pending.items()),1):
        judges[h]=a.call_once(out,'judge',h,body,ident['judge'],api,ms['judge'].parse_response,resume,G)
        if verbose and (i%10==0 or i==len(pending)):a.emit(dict(phase='judge',completed=i,total=len(pending)))
    q.check_receipts(out,'smoke',{'01','02','03','04'})
    q.check_receipts(out,'generation',gen)
    q.check_receipts(out,'judge',judges)
    result={}
    for k,v in gen.items():
        h=refs.get(k)
        if h in x.cache:
            values=x.cache[h]
            result[k]=dict(status='reused_judge' if len(values)==1 else 'old_judge_conflict',interval=[min(values),max(values)])
        else:result[k]=a.observation(v,judges.get(h))
    return result,refs,len(judges)

def report(x,new,refs,nj):
    res=x.old|new;ids=x.judge_ids|refs
    ext=[z for z in x.links if not z['discovery']]
    diff=[z for z in ext if z['groups']['first']!=z['groups']['joint']]
    check(len(new)==G and len(diff)==20 and len(ext)==152 and nj<=G,'Report coverage')
    return dict(status='step40d_joint_upload_qa_exploratory_complete',
        primary_joint_minus_first_outside_discovery=paired(ext,'first',res,ids),
        five_differing_components_outside_discovery=paired(diff,'first',res,ids),
        excluding_discovery=panel(ext,x.costs,res,ids),all_old=panel(x.links,x.costs,res,ids),
        discovery_only=panel([z for z in x.links if z['discovery']],x.costs,res,ids),
        joint_minus_first_by_capability_excluding_discovery={cap:paired([z for z in ext if z['cap']==cap],'first',res,ids) for cap in sorted({z['cap'] for z in ext})},
        generation_attempts=len(new),new_judge_attempts=nj,synthetic_judge_attempts=4,attempt_slots=len(new)+4+nj,
        new_group_status_counts=dict(Counter(v['status'] for v in new.values())),scope=PLAN['scope'],**FLAGS)

def run(root,m,pin,ga,ja,resume):
    check(pin and ga==G and ja==J,'Supply the lock hash and exact 80/84 caps')
    lock=m.p.reader(root/LOCK,pin)
    x=prepare(root,m)
    check(all(pack(lock(n))==pack(v) for n,v in x.files.items()),'Changed lock or inputs')
    out=root/RUN
    auth=dict(lock_manifest_sha256=pin,script_sha256=x.protocol['script_sha256'],generation_authorized=G,judge_authorized=J)
    def verify():check(pack(m.a.live(root,m.ms))==pack(x.spec['identity']),'Local runtime or identity changed')
    with (root/BASE/'.step40d_guard').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Sealed result preserved')
        verify()
        m.w.start_run(m.a,out,auth,resume,('smoke','generation','judge'))
        try:new,refs,nj=execute(m,x,out,m.w.api_factory(m.a,m.ms,x.spec['identity']),resume)
        except m.a.Paused:
            return dict(status='step40d_paused_attempt_consumed',resume_only=True,**FLAGS)
        verify()
        result=report(x,new,refs,nj)|dict(lock_manifest_sha256=pin)
        m.a.save_equal(out/'group_results_private.json',new)
        m.a.save_equal(out/'summary.json',result)
        return dict(result,run_manifest_sha256=m.a.seal(out))

def selftest(m):
    a,q=m.a,m.q
    ident=dict(generator=dict(tag=a.TAG,digest=a.GDIG),judge=dict(tag=a.JD,digest=a.JDIG,think_setting=None),ollama_version='0.40.18')
    spec=dict(identity=ident,official_protocol=a.official_protocol(m.ms))
    rows={};eps={};qa={};seeds={'C001','C002'}
    for j in range(40):
        e=f'C{j+1:03d}'
        seq=['I1','I2','I3','I4','I5']
        groups=([seq[:1],seq[1:3],seq[3:4],seq[4:]] if j<7 else
                [seq[:2],seq[2:4],seq[4:]] if j==7 else [seq[:2],*[[k] for k in seq[2:]]] if j<13 else [[k] for k in seq])
        h=[]
        for t,items in enumerate(groups):
            parts=[dict(type='image',alias=k,source_image_index='src'+k) for k in items]
            h.extend([dict(round=t,role='user',parts=parts),dict(round=t,role='assistant',parts=[])])
        rows[e]=dict(m.c.select(h),D_bytes=len(pack(h)),q=len(seq))
        eps[e]=dict(history=h,aliases={k:k for k in seq},levels={},plan=dict(q=len(seq),budget_caps=[5000]*3),sketches={k:'note-'+k+' 雪' for k in seq})
        qa[e]=[dict(question=e+' question '+str(i),answer='SECRET',qa_index=i,capability=cap) for i,cap in enumerate(sorted(a.CAPABILITIES))]
    m.c.price(rows,{k:v['sketches'] for k,v in eps.items()},m.w)
    jobs,bodies,links,costs=schedule(m,rows,eps,seeds,qa)
    check(len(jobs)==G and sum(v['joint']['images'] for v in costs.values())==28,'Synthetic schedule')
    check(all(b'SECRET' not in pack(b) and not b['messages'][0]['images'] for b in bodies.values()),'Payload isolation')
    check(sum(z['groups']['joint']==z['groups']['first'] for z in links)==132,'Reuse count')
    old={z['groups'][k]:dict(status='scored',interval=[1,1]) for z in links for k in ('D','S')}
    cache={}
    for j in jobs[:2]:
        e=j['episode']
        body=q.judge_body(a,m.ms,ident,eps[e],qa[e][j['qa_index']],j['group'])
        cache[sha(pack(body))]={1} if not cache else {0,1}
    x=SimpleNamespace(jobs=jobs,bodies=bodies,links=links,costs=costs,spec=spec,eps=eps,qa=qa,old=old,cache=cache,judge_ids={})
    seen=set();counts=Counter();last={}
    index={j['request_sha256']:j['group'] for j in jobs}
    def mock(path,body):
        if path=='/api/ps':
            g=last['model']==a.TAG
            return dict(models=[dict(name=last['model'],digest=a.GDIG if g else a.JDIG,context_length=32768 if g else 8192)])
        k=sha(pack(body))
        check(path=='/api/chat' and k not in seen and k not in cache,'Repeated or unplanned call')
        seen.add(k)
        tag=last['model']=body['model']
        counts[tag]+=1
        if tag==a.TAG:
            if counts[tag]==6:raise TimeoutError('synthetic')
            answer=index[k]
        else:
            v=['yes','no','no','no'][counts[tag]-1] if counts[tag]<=4 else 'yes'
            answer=json.dumps(dict(verdict=v,reason='synthetic'))
        return dict(model=tag,done=True,done_reason='stop',prompt_eval_count=300,eval_count=4,message=dict(content=answer))
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/'run'
        m.w.start_run(a,out,{},False,('smoke','generation','judge'))
        try:execute(m,x,out,mock,False,False)
        except a.Paused:check(counts[a.TAG]==6,'Premature failure')
        else:raise ValueError('Missing simulated pause')
        new,refs,nj=execute(m,x,out,mock,True,False)
        check(counts[a.TAG]==G and nj==G-3 and counts[a.JD]==nj+4,'Interrupted slot or duplicate judge')
        check(new[jobs[0]['group']]['status']=='reused_judge' and new[jobs[1]['group']]['interval']==[0,1],'Judge reuse')
        check((new,refs,nj)==execute(m,x,out,mock,True,False),'Journal replay')
        summary=report(x,new,refs,nj)
        check(summary['primary_joint_minus_first_outside_discovery']['n']==152,'Panel scope')
        k=next(t for t in links if t['groups']['first']==t['groups']['joint'])
        check(paired([k],'first',{k['groups']['first']:{'interval':[0,1]}},{})['net_correct']==[0,0],'Cancellation')
        diff=next(t for t in links if t['groups']['first']!=t['groups']['joint'])
        test={diff['groups']['joint']:{'interval':[1,1]},diff['groups']['first']:{'interval':[0,0]}}
        check(paired([diff],'first',test,{})['net_correct']==[1,1],'Contrast orientation')
    return dict(status='step40d_self_test_passed',synthetic_components=40,synthetic_joint_groups=52,
                synthetic_additional_first_groups=28,question_only=True,prior_judge_reuse=True,
                conflict_unknown=True,interruption_no_retry=True,shared_unknown_cancellation=True,model_calls=0,**FLAGS)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['self-test','lock','run','resume'])
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--lock-manifest')
    ap.add_argument('--authorize-generation-calls',type=int)
    ap.add_argument('--authorize-judge-calls',type=int)
    args=ap.parse_args();root=args.root.resolve();m=modules(root)
    if args.action=='self-test':out=selftest(m)
    elif args.action=='lock':
        x=prepare(root,m)
        pin=m.r.seal(root/LOCK,{n:pack(v) for n,v in x.files.items()})
        out=x.info|dict(lock_manifest_sha256=pin)
    else:
        out=run(root,m,args.lock_manifest,args.authorize_generation_calls,args.authorize_judge_calls,args.action=='resume')
    m.a.emit(out)

if __name__=='__main__':main()
