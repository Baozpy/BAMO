#!/usr/bin/env python3
"""BAMO Step40C, retrospective feasibility audit. No model API or QA input."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

BASE=Path('results/step33')
OUT=BASE/'yanami_step40c_joint_uploads_v1'
SCRIPTS={
 'run_step40b_sketch_subsets.py':'b92ec946581630687b11836aef945e5c9b0d2526b7d21d0c83450825a9dd9f88',
 'audit_step39b_history_routing.py':'9231e5221d599706edd73e57683dd223b7a0b71a667af729d20323bc4702bd6c',
 'review_step39c_evidence.py':'319746b0d3df2801171da6073cf15d2d7130e0522e1c72658548ef91fbd6af0c',
 'prepare_step33_yanami_context.py':'6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55',
 'run_step35_semantic_sketch_pilot.py':'721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8'}
LOCK='01f9c7b75c5ad82ca9b8af282c3a60de32dbeeb9166cf49e5011185628d4195b'
RUN='afd0dcfd31346f13b28feea946a743f6d84bf1a19848fd0fb78b305731445385'
PLAN={
 'scope':'Post hoc on the 40 previously observed C components. Excluding the discovery cases does not create an independent sample.',
 'rule':'Scan chronologically. Keep the union of images first seen in user turns introducing at least two distinct new images. No trigger gives text only. Assistant introductions count as seen. Repeated mentions cannot trigger.',
 'matching':'First k, last k and first k user introductions have the same count k per dialogue. Compare sets only, excluding k=0 and k=q. Stored bytes can differ.',
 'cost':'Step35 serialized history plus its exact sketch block. Costs are projections on stored notes. One selection per dialogue. No actual writes saved in this audit.',
 'outcomes':'Only D and full S endpoints have observed original scores. The full-on-trigger comparator uses all S on triggered dialogues and D otherwise. Its gain is not a subset score. Guard applies Step39C partial relabeling, leaving 144 other pairs unchanged.',
 'limits':'The 16 reviewed questions were chosen by outcome. Both reviews are model assisted. No significance, prospective, calibration or risk claim. Alias probes are not used as free-response labels.'}

def check(ok,why):
    if not ok: raise ValueError(why)

def pack(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()

def sha(x):return sha256(x).hexdigest()

def dependencies():
    out=[]
    for name,pin in SCRIPTS.items():
        path=Path(__file__).resolve().with_name(name)
        check(path.is_file() and not path.is_symlink(),'Missing original script '+name)
        data=path.read_bytes()
        check(sha(data)==pin,'Changed dependency '+name)
        ns={'__name__':'verified40c','__file__':str(path)}
        exec(compile(data,str(path),'exec'),ns)
        out.append(SimpleNamespace(**ns))
    return out

def select(history):
    seen=[]; users=[]; groups=[]
    for i,t in enumerate(history):
        check(t['role']==('user','assistant')[i%2] and t['round']==i//2,'Turn order')
        fresh=[]
        for x in t['parts']:
            if x['type']=='text': continue
            check(x['type']=='image','Unknown modality')
            tag=x['alias']
            if tag not in seen:
                seen.append(tag); fresh.append(tag)
        if t['role']=='user':
            users.extend(fresh)
            if len(fresh)>=2: groups.append(fresh)
    keep=[a for g in groups for a in g]
    k=len(keep)
    return dict(all_images=seen,groups=groups,keep=keep,first=seen[:k],
                last=seen[len(seen)-k:],user_first=users[:k])

def histories(root,b,ctx):
    read=lambda s,n,raw=False:b.source(root,s,n,raw)
    ids=read('static_calibration_lock','binding_private.json')
    plans=read('context_plan','context_plans_private.json')
    by={(p['scenario'],p['sample_id']):p for p in plans}
    check(len(plans)==len(by)==377 and set(ids)=={f'C{i:03d}' for i in range(1,41)},'Old panel')
    bound={e:by[v['scenario'],v['sample_id']] for e,v in sorted(ids.items())}
    wanted={v['source_history_sha256'] for v in bound.values()}
    check(len(wanted)==len({p['component_id'] for p in bound.values()})==40,'Duplicate component')
    raw=read('history_inventory','histories_private.json',True)
    records=b.extract(raw,wanted,400)
    rows={}
    for e,p in bound.items():
        r=records[p['source_history_sha256']]
        check(ids[e]['episode']==e and ids[e]['component_id']==p['component_id'] and p['offline_cost_eligible']
              and all(r[k]==p[k] for k in ('scenario','sample_id','history_image_paths')),'Binding')
        h,aliases=ctx.materialize(r)
        sel=select(h)
        check(sha(pack(h))==p['history_sha256'] and len(pack(h))==p['history_bytes']
              and list(aliases.values())==sel['all_images'] and len(aliases)==p['q'],'History replay')
        rows[e]=dict(sel,scenario=p['scenario'],q=p['q'],D_bytes=p['history_bytes'])
    check(sum(r['q'] for r in rows.values())==183 and sum(r['D_bytes'] for r in rows.values())==126618,'History totals')
    return rows

def replay(root,z,p):
    lock=p.reader(root/z.LOCK,LOCK)
    run=p.reader(root/z.RUN,RUN)
    prev=p.reader(root/p.RUN,z.RUN_A)
    check(lock('protocol.json')==z.protocol(),'Step40B protocol')
    jobs=lock('jobs_private.json')
    check(len(jobs)==len({j['request_sha256'] for j in jobs})==32 and sum(j['reused'] for j in jobs)==8,'Job count')
    check(run('authorization.json')==dict(lock_manifest_sha256=LOCK,script_sha256=z.script_sha(),authorized_generation=24),'Authorization')
    results={}
    for j in jobs:
        check(j['reused']==(j['arm'] in ('text','full')),'Endpoint')
        source=prev if j['reused'] else run
        key=j['request_sha256']
        intent=source('generation/intents/'+key+'.json')
        r=source('generation/receipts/'+key+'.json')
        check(intent==r['intent']==dict(cell=key,model=p.TAG,digest=p.DIGEST,request_sha256=key),'Intent')
        results[key]=r['result']
    report=z.report(p,jobs,results)
    summary=run('summary.json')
    check(summary['outcomes']==report and summary['prior_run_sha256']==z.RUN_A and
          summary['lock_manifest_sha256']==LOCK and summary['status']=='step40b_exploratory_complete','Receipt replay')
    for j in jobs:
        answer=report[j['case']]['by_arm'][j['arm']]['answers'][j['order']]
        check(answer==(j['expected'] if 'I3' in j['original_notes'] else 'UNKNOWN'),'Observed Step40B pattern')
    return dict(slots_replayed=32,with_target_correct=16,without_target_unknown=16,
                selected_cases=2,independent_replications_claimed=False)

def price(rows,sketches,writer):
    check(set(rows)==set(sketches),'Sketch coverage')
    for e,r in rows.items():
        notes=sketches[e]
        check(set(notes)==set(r['all_images']) and all(isinstance(t,str) and 0<len(t.encode())<=writer.LIMIT for t in notes.values()),'Note binding')
        def cost(keys):
            return r['D_bytes']+len(writer.block({a:notes[a] for a in keys}).encode())
        r['S_bytes']=cost(r['all_images'])
        r['subset_bytes']=cost(r['keep'])
        check(r['D_bytes']<=r['subset_bytes']<=r['S_bytes'],'Subset price')

def guarded(root,c,p,rows,gains):
    packet=p.reader(root/p.REVIEW,p.RP)
    analysis=p.reader(root/p.ANALYSIS,p.AP)
    bindings=packet('private.json')
    forms={role:c.validate(role,analysis(role+'_private.json'),bindings[role]) for role in ('answers','evidence')}
    aa,ee=forms['answers'],forms['evidence']
    review=c.analyze(aa,ee)
    ref=analysis('summary.json')
    check(all(ref[k]==v for k,v in review.items()) and ref['review_manifest_sha256']==p.RP,'Review replay')
    seeds={bindings['evidence']['bindings'][v['id']]['e'] for v in p.CASES.values()}
    check(len(seeds)==2 and all(rows[e]['groups']==[['I2','I3']] for e in seeds),'Discovery cases')
    for e,r in rows.items():
        r.update(gain=gains[e],guard=[0,0],reviewed=False,discovery=e in seeds)
    original=Counter()
    for key,(x,v) in aa.items():
        e=key[0]; r=rows[e]; r['reviewed']=True
        original[e]+=x['original'][1]-x['original'][0]
        supported=v['reference_status']==ee[key][1]['reference_status']=='supported'
        lo,hi=c.gap(v) if supported or v['shared'] else (-1,1)
        r['guard'][0]+=lo; r['guard'][1]+=hi
    check(len(aa)==16 and len(original)==15 and all(original[e]==gains[e] for e in rows),'All discordances covered')
    check([sum(r['guard'][i] for r in rows.values()) for i in (0,1)]==[-1,7],'Sensitivity replay')

def summarize(rows):
    xs=list(rows.values())
    active=[r for r in xs if r['keep']]
    partial=[r for r in active if len(r['keep'])<r['q']]
    cost=sum(r['subset_bytes'] for r in xs)
    full=sum(r['S_bytes'] for r in xs)
    writes=sum(len(r['keep']) for r in xs)
    images=sum(r['q'] for r in xs)
    return dict(components=len(xs),triggered=len(active),multiple_joint_turns=sum(len(r['groups'])>1 for r in xs),
        no_trigger_D=len(xs)-len(active),all_notes_S=len(active)-len(partial),strict_subsets=len(partial),
        kept_images=writes,all_images=images,projected_writes_avoided=images-writes,
        projected_subset_bytes=cost,full_S_bytes=full,projected_saving_pct=round(100*(1-cost/full),4) if full else None,
        different_sets_among_strict_subsets={a:sum(r['keep']!=r[a] for r in partial) for a in ('first','last','user_first')},
        original_QA_slots_requiring_new_generations=4*len(partial),
        full_S_on_trigger_else_D=dict(image_writes=sum(r['q'] for r in active),
           total_bytes=sum(r['S_bytes'] if r['keep'] else r['D_bytes'] for r in xs),
           observed_net_correct_vs_D=sum(r['gain'] for r in active),
           guarded_net_correct_vs_D=[sum(r['guard'][i] for r in active) for i in (0,1)],
           helpful_components=sum(r['gain']>0 for r in active),harmful_components=sum(r['gain']<0 for r in active)),
        subset_accuracy_evaluated=False)

def audit(root,mods):
    z,b,c,ctx,w=mods
    p=z.parent()
    rows=histories(root,b,ctx)
    selection=pack(rows)
    old=replay(root,z,p)
    notes=p.reader(root/BASE/'yanami_semantic_sketch_write_run_v1',c.EXTRA[c.W])('sketches_private.json')
    price(rows,notes,w)
    features={e:dict(stratum=(r['scenario'],r['q']),cost=r['D_bytes']) for e,r in rows.items()}
    gains,costs=b.outcomes(root,features)
    check(all(costs[e]==r['S_bytes'] for e,r in rows.items()),'Step35 block cost mismatch')
    guarded(root,c,p,rows,gains)
    rev=[r for r in rows.values() if r['reviewed']]
    check((len(rev),sum(r['q'] for r in rev),sum(bool(r['keep']) for r in rev),sum(len(r['keep']) for r in rev))==(15,76,8,18),'Review structure')
    def review_structure(xs):
        return dict(components=len(xs),triggered=sum(bool(r['keep']) for r in xs),
            all_images=sum(r['q'] for r in xs),kept_images=sum(len(r['keep']) for r in xs),
            full_S_bytes=sum(r['S_bytes'] for r in xs),projected_subset_bytes=sum(r['subset_bytes'] for r in xs))
    review_check=dict(all_reviewed=review_structure(rev),
                      other_reviewed=review_structure([r for r in rev if not r['discovery']]))
    check(review_check['all_reviewed']==dict(components=15,triggered=8,all_images=76,kept_images=18,
             full_S_bytes=75922,projected_subset_bytes=56241) and
          review_check['other_reviewed']==dict(components=13,triggered=6,all_images=67,kept_images=14,
             full_S_bytes=65896,projected_subset_bytes=47972),'Step39C packet cost cross-check')
    groups={}
    for scenario in sorted({r['scenario'] for r in rows.values()}):
        sub=[r for r in rows.values() if r['scenario']==scenario]
        groups[scenario]=dict(n=len(sub),triggered=sum(bool(r['keep']) for r in sub),
              strict_outside_discovery=sum(0<len(r['keep'])<r['q'] and not r['discovery'] for r in sub))
    summary=dict(status='step40c_joint_upload_audit_complete',step40b=old,all_old=summarize(rows),
        excluding_two_discovery=summarize({e:r for e,r in rows.items() if not r['discovery']}),
        review_packet_crosscheck=review_check,by_scenario=groups,selection_sha256=sha(selection),script_sha256=sha(Path(__file__).read_bytes()),
        step40b_run=RUN,model_calls=0,new_sketch_writes=0,raw_QA_values_read=0,test_qa_read=0,
        new_pool_histories_decoded=0,network_downloads=0,original_results_changed=False,
        inference_authorized=False,prospective_evidence=False,scope=PLAN['outcomes'])
    pins=dict(step40b_lock=LOCK,step40b_run=RUN,step40a_run=z.RUN_A,step39c_packet=p.RP,step39c_analysis=p.AP,
        step35_write=c.EXTRA[c.W],**{s:b.PINS[s] for s in ('static_calibration_lock','context_plan','history_inventory','step38b_prewrite_routing','semantic_sketch_eval_lock')})
    manifest=c.seal(root/OUT,{'protocol.json':pack(dict(PLAN,sources=pins,dependencies=SCRIPTS)),
        'selection_private.json':selection,'details_private.json':pack(rows),'summary.json':pack(summary)})
    return dict(summary,audit_manifest_sha256=manifest)

def selftest(mods):
    z,b,c,ctx,w=mods
    p=z.parent()
    check(z.script_sha()==SCRIPTS['run_step40b_sketch_subsets.py'] and p.own()==z.PARENT,'Parent binding')
    def turns(arr):
        return [dict(round=i//2,role=('user','assistant')[i%2],parts=[dict(type='image',alias=a) for a in aliases])
                for i,aliases in enumerate(arr)]
    a=select(turns(['11','2','123','','3445','','67','']))
    check(a['groups']==[['4','5'],['6','7']] and a['keep']==list('4567'),'First occurrence and union')
    d=select(turns(['11','2','21','']))
    s=select(turns(['123','']))
    check(d['last']==d['keep']==[] and s['keep']==s['all_images'],'D and S edges')
    rows={k:dict(r,q=len(r['all_images']),D_bytes=17,gain=v,guard=[v,v]) for k,r,v in [('x',a,1),('y',d,-1),('z',s,0)]}
    notes={k:{a:'雪🎱'+a for a in r['all_images']} for k,r in rows.items()}
    price(rows,notes,w)
    t=summarize(rows)
    check(t['triggered']==2 and t['strict_subsets']==1 and t['kept_images']==7 and t['original_QA_slots_requiring_new_generations']==4
        and t['full_S_on_trigger_else_D']['observed_net_correct_vs_D']==1 and rows['y']['subset_bytes']==17,'Panel summary')
    check(rows['x']['subset_bytes']==17+len((w.HEADER+pack({a:notes['x'][a] for a in '4567'}).decode()).encode()),'UTF8')
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'test'
        pin=c.seal(d,{'x':b'1'})
        check(pin==c.seal(d,{'x':b'1'}),'Seal stability')
        try:c.seal(d,{'x':b'2'})
        except ValueError:pass
        else:raise ValueError('Overwrite guard')
    return dict(status='step40c_self_test_passed',first_occurrence_only=True,multiple_turn_union=True,
        D_and_S_endpoints=True,exact_step35_bytes=True,overwrite_guard=True,model_calls=0,raw_QA_values_read=0)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['self-test','audit'])
    cli.add_argument('--root',type=Path,default=Path.cwd())
    args=cli.parse_args()
    deps=dependencies()
    print(json.dumps(selftest(deps) if args.action=='self-test' else audit(args.root.resolve(),deps),indent=2))
