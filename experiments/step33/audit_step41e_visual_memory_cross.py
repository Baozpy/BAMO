#!/usr/bin/env python3
"""BAMO Step41E: replay the sealed Step41D visual diagnostic and separate
correct answers, wrong answers and abstentions. Zero model/network calls.
Run from the BAMO repository root, beside existing Step41D script.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
OUT=BASE/'yanami_step41e_visual_memory_cross_audit_v1'
PARENT='41bc076e12dc0f77882e3a0541352f3362aec562721f3b7cfa209038468dd3a7'
DEC='11f1dd8dc40fd9c1328ee43a71844b114ecf5733096359022e91796b097c1d00'
LOCK='e7abbd3f21b8f4cbfdc72fb1d2baa3ee55efa26ecae2a4b3bb2c435c326ef63e'
RUN='009679300668e8087b688751ec32e23373639f3e99e8670d4a299207b01a89d3'
Q=('A','B')
ARMS=('D','note_A','note_B','both')
METHODS=ARMS+('target','peer')
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
           raw_source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,
           original_results_changed=False,prospective_evidence=False,calibration_authorized=False,
           independent_human_gold=False,context_truncation_certified=False)
SCOPE=('Post hoc descriptive audit on the frozen 38 old components and the 76 new image-grounded '
       'questions. Fixed allocation must serve both questions per episode; target uses the known '
       'question identity. Uniform random policy and hindsight capacity are computed on fixed '
       'outcomes. Fair completion of UNKNOWN is a hypothetical scoring sensitivity, not an '
       'observed forced-choice run. No new selection rule is fitted. No new benchmark efficacy claim.')

def require(c,msg):
    if not c:raise ValueError(msg)
def enc(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def checked(p,h):
    require(p.is_file() and not p.is_symlink(),'Missing or unsafe '+str(p))
    b=p.read_bytes();require(sha(b)==h,'Hash mismatch '+str(p));return b
def load_parent(root):
    p=root/'experiments/step33/run_step41d_visual_memory_cross.py'
    ns=dict(__name__='pinned41d',__file__=str(p))
    exec(compile(checked(p,PARENT),str(p),'exec'),ns)
    d=SimpleNamespace(**ns)
    require(d.ARMS==ARMS and d.Q==Q,'Parent protocol mismatch')
    return d

def tree_reader(d,pin):
    require(d.is_dir() and not d.is_symlink(),'Missing stage '+str(d))
    table=json.loads(checked(d/'manifest.json',pin))
    actual=set()
    for p in d.rglob('*'):
        require(not p.is_symlink(),'Symlink in stage')
        if p.is_file():actual.add(p.relative_to(d).as_posix())
        else:require(p.is_dir(),'Unsafe stage entry')
    require(actual==set(table)|{'manifest.json'} and 'manifest.json' not in table,'Sealed member coverage')
    data={k:checked(d/k,h) for k,h in table.items()}
    def read(k):return json.loads(data[k])
    return data,read

def replay(d,x,lock_data,lock_read,run_data,run_read,decision,lock_pin):
    require(set(lock_data)==set(x.files),'Lock members')
    for f,v in x.files.items():require(lock_read(f)==v,'Lock reconstruction '+f)
    require(run_read('authorization.json')==dict(lock_manifest_sha256=lock_pin,decision_manifest_sha256=decision,
        script_sha256=d.own(),authorized_generation=len(x.jobs),authorized_judge=0),'Authorization binding')
    expected={'authorization.json','scores_private.json','summary.json'}
    results={}
    for j in x.jobs:
        k=j['request_sha256'];body=x.bodies[k]
        require(k not in results and sha(enc(body))==k,'Exact request hash')
        i='generation/intents/'+k+'.json';r='generation/receipts/'+k+'.json'
        expected.update([i,r])
        intent=run_read(i);receipt=run_read(r)
        require(intent==receipt['intent']==dict(cell=k,model=d.TAG,digest=d.DIGEST,request_sha256=k),'Receipt binding')
        v=receipt['result'];require(v['scoreable'] is True and v['operational_compatible'] is True and v['status']=='generated','Unexpected unresolved receipt')
        t=v['telemetry']
        require(t['operational_compatible'] is True and t['done_reason']=='stop' and all(t['checks'].values()) and
                t['reported_model']['digest']==d.DIGEST and t['reported_model']['context_length']==32768 and
                t['reported_model']['identity_matches'] is True,'Telemetry mismatch')
        require(t['output_sha256']==sha(v['candidate_answer'].encode()) and
                t['output_bytes']==len(v['candidate_answer'].encode()),'Stored response text mismatch')
        require(isinstance(v.get('wall_seconds'),(int,float)) and v['wall_seconds']>=0,'Latency receipt')
        require(isinstance(v.get('response_sha256'),str) and len(v['response_sha256'])==64,'Missing response digest')
        results[k]=v
    require(set(run_data)==expected,'Run member set')
    summary,scores=d.report(x.jobs,results,x.cost)
    summary.update(lock_manifest_sha256=lock_pin,decision_manifest_sha256=decision)
    require(run_read('summary.json')==summary and run_read('scores_private.json')==scores,'Summary or scoring replay differs')
    return summary,scores,results

def categories(j,s):
    require(s['interval'] in ([1,1],[0,0]),'Expected resolved binary outcomes')
    require(s['answer'] in ('A','B','UNKNOWN'),'Unexpected response')
    y=int(s['answer']==j['expected'])
    require(s['interval']==[y,y] and s['status']==('abstain' if s['answer']=='UNKNOWN' else 'scored'),'Exact scoring')
    return 'U' if s['answer']=='UNKNOWN' else ('C' if y else 'W')
def arm_for(q,name):
    if name=='target':return 'note_'+q
    if name=='peer':return 'note_'+('B' if q=='A' else 'A')
    return name

def count_report(rows):
    n=len(rows);require(n>0,'Empty group')
    c=Counter(v['class'] for v in rows)
    yes,wrong,unknown=[c[k] for k in ('C','W','U')]
    return dict(n=n,correct=yes,wrong=wrong,abstain=unknown,captured_accuracy=yes/n,
                answer_coverage=(yes+wrong)/n,correct_given_answer=yes/(yes+wrong) if yes+wrong else None,
                fair_completion_expected_accuracy=(yes+unknown/2)/n,
                predicted_options={k:sum(v['answer']==k for v in rows) for k in ('A','B','UNKNOWN')})

def random_distribution(score_pairs):
    hist=Counter({0:1})
    for a,b in score_pairs:
        nxt=Counter()
        for k,v in hist.items():
            nxt[k+a]+=v;nxt[k+b]+=v
        hist=nxt
    total=2**len(score_pairs);require(sum(hist.values())==total,'Random policy coverage')
    mean=Fraction(sum(k*v for k,v in hist.items()),total)
    def quantile(num,den):
        c=0
        for k,v in sorted(hist.items()):
            c+=v
            if c*den>=total*num:return k
        raise ValueError('Distribution')
    return dict(assignments=total,expected_correct=float(mean),min_correct=min(hist),max_correct=max(hist),
                central_90_pct_correct=[quantile(5,100),quantile(95,100)],
                count_by_correct={str(k):v for k,v in sorted(hist.items())})

def analyze(jobs,scores,results,cost):
    by={};rows=[]
    for j in jobs:
        k=j['request_sha256'];s=scores[k];v=results[k];e,q,arm=j['episode'],j['question_role'],j['arm']
        row=dict(episode=e,question_role=q,scenario=j['scenario'],arm=arm,key=j['expected'],answer=s['answer'],
                 **{'class':categories(j,s)},prompt_eval_count=v['telemetry']['prompt_eval_count'],
                 prompt_eval_cached_count=v['telemetry'].get('prompt_eval_cached_count'),wall_seconds=v['wall_seconds'])
        require((e,q,arm) not in by,'Repeated cell');by[e,q,arm]=row;rows.append(row)
    episodes=sorted({e for e,q,a in by})
    require(len(rows)==8*len(episodes) and len(by)==len(rows),'Incomplete evaluation')
    def select(name,es=episodes,keys=('A','B'),roles=Q):
        return [by[e,q,arm_for(q,name)] for e in es for q in roles if by[e,q,arm_for(q,name)]['key'] in keys]
    summary={a:count_report(select(a)) for a in METHODS}
    transition_patterns=Counter()
    transitions={}
    names=('D','target','peer','both')
    for e in episodes:
        for q in Q:
            pattern=''.join(by[e,q,arm_for(q,a)]['class'] for a in names)
            transition_patterns[pattern]+=1
    for a,b in [('D','target'),('peer','target'),('D','peer'),('target','both')]:
        trans=Counter()
        for e in episodes:
            for q in Q:
                v=by[e,q,arm_for(q,a)]['class'];w=by[e,q,arm_for(q,b)]['class']
                trans[v+'->'+w]+=1
        transitions[a+'_to_'+b]=dict(trans)
    n=2*len(episodes)
    contrasts={}
    for a,b in [('target','peer'),('target','D'),('peer','D'),('both','target'),('both','D')]:
        x,y=summary[a],summary[b]
        inc_c=x['correct']-y['correct'];inc_w=x['wrong']-y['wrong'];inc_coverage=inc_c+inc_w
        contrasts[a+'_minus_'+b]=dict(net_correct=inc_c,accuracy_gap=inc_c/n,net_explicit_wrong=inc_w,
                                     net_answered=inc_coverage,coverage_gap=inc_coverage/n,
                                     fair_completion_expected_gap=(inc_c-inc_w)/(2*n))
    pair_values=[];details=[];hist=Counter();oracle_cost=0
    oracle_answers=0;tie_count=0;uniform=0
    for e in episodes:
        c={a:sum(by[e,q,arm_for(q,a)]['class']=='C' for q in Q) for a in METHODS}
        pair_values.append((c['note_A'],c['note_B']))
        options=[a for a in ('note_A','note_B') if c[a]==max(c['note_A'],c['note_B'])]
        tie_count+=len(options)>1
        selected=min(options,key=lambda a:(cost[e][a],a))
        oracle_cost+=cost[e][selected];oracle_answers+=c[selected];uniform+=(c['note_A']+c['note_B'])/2
        hist[str(c['target']-c[selected])]+=1
        details.append(dict(episode=e,correct=c,hindsight_fixed_note=selected,hindsight_fixed_correct=c[selected],
                 target_minus_hindsight=c['target']-c[selected],memory_bytes=cost[e]))
    rd=random_distribution(pair_values)
    require(rd['max_correct']==oracle_answers and rd['expected_correct']==uniform,'Fixed note capacity mismatch')
    capacity=dict(uniform_random_single_note=rd,
        hindsight_best_fixed_one_note_correct=oracle_answers,hindsight_best_fixed_one_note_accuracy=oracle_answers/n,
        hindsight_total_memory_bytes=oracle_cost,hindsight_tied_episodes=tie_count,
        target_correct=summary['target']['correct'],target_minus_hindsight=summary['target']['correct']-oracle_answers,
        target_minus_hindsight_by_episode=dict(hist),
        oracle_policy='Best by actual two-question scores within each component, then smaller storage bytes. Label-informed ceiling; no deployable selector.')
    key_breakdown={k:{a:count_report(select(a,keys=(k,))) for a in METHODS} for k in Q}
    role_breakdown={q:{a:count_report(select(a,roles=(q,))) for a in METHODS} for q in Q}
    # Count explicit answer positions/response asymmetry, report both parity groups without fitting.
    token_stats={}
    for a in METHODS:
        rs=select(a)
        pc=[v['prompt_eval_count'] for v in rs]
        cached=[v['prompt_eval_cached_count'] for v in rs]
        token_stats[a]=dict(prompt_eval_count_min=min(pc),prompt_eval_count_max=max(pc),prompt_eval_count_sum=sum(pc),
             known_cache_count=sum(type(v) is int for v in cached),
             prompt_eval_cached_count_sum=sum(v for v in cached if type(v) is int),
             wall_seconds_total=sum(v['wall_seconds'] for v in rs))
    costs={a:sum(v[a] for v in cost.values()) for a in ARMS}
    mean_one=(costs['note_A']+costs['note_B'])/2
    bytes_report=dict(text_total=costs['D'],mean_single_note_total=mean_one,both_total=costs['both'],
        single_vs_both_total_memory_saving=1-mean_one/costs['both'],
        single_vs_both_incremental_note_saving=1-(mean_one-costs['D'])/(costs['both']-costs['D']))
    info=dict(components=len(episodes),questions=n,receipts=len(rows),physical_three_way_counts=count_report(rows),
        per_policy=summary,contrasts=contrasts,transitions=transitions,
        ternary_patterns_D_target_peer_both=dict(transition_patterns),fixed_one_note_capacity=capacity,
        by_expected_option=key_breakdown,by_question_role=role_breakdown,
        telemetry=token_stats,storage=bytes_report,scope=SCOPE)
    return info,details

def audit(root):
    require(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    d=load_parent(root);m=d.dependencies(root)
    ld,lr=tree_reader(root/d.LOCK,LOCK);rd,rr=tree_reader(root/d.RUN,RUN)
    x=d.prepare(root,m,DEC)
    sm,sc,rs=replay(d,x,ld,lr,rd,rr,DEC,LOCK)
    info,details=analyze(x.jobs,sc,rs,x.cost)
    require(info['physical_three_way_counts']['n']==304 and
        [info['physical_three_way_counts'][k] for k in ('correct','wrong','abstain')]==[139,4,161],'Unexpected terminal counts')
    for a,n in {'D':19,'note_A':30,'note_B':37,'both':53,'target':52,'peer':15}.items():
        require(info['per_policy'][a]['correct']==n,'Unexpected terminal policy score')
    require(sm['overall']['contrasts']['target_minus_peer']['net_correct']==[37,37],'Primary contrast')
    info.update(status='step41e_visual_memory_cross_audit_complete',script_sha256=sha(Path(__file__).read_bytes()),
                source_run_manifest_sha256=RUN,source_lock_manifest_sha256=LOCK,decision_manifest_sha256=DEC,
                reconstructed_requests=304,verified_lock_members=len(ld),verified_run_members=len(rd),
                exact_summary_replay=True,raw_response_bytes_available=False,
                descriptive_primary_bootstrap=sm['overall']['contrasts']['target_minus_peer']['descriptive_bootstrap_outer_95_pct'],**FLAGS)
    files={'summary.json':enc(info),'episode_capacity_private.json':enc(details)}
    pin=m.rv.a.seal(root/OUT,files)
    return dict(info,audit_manifest_sha256=pin)

def selftest():
    # Four cases with exact C/W/U outcomes. Verify the random distribution,
    # causal contrast arithmetic, policy capacity and label accounting.
    jobs=[];sc={};rs={};cost={}
    patterns=[('CUUC','WCUC'),('UUUC','CUCC'),('WCUC','UUUU'),('CWCU','CCUC')]
    for i,p in enumerate(patterns):
        e=f'T{i}';cost[e]=dict(D=100,note_A=125,note_B=130,both=145)
        for q,pat,key in zip(Q,p,Q):
            for name,c in zip(('D','target','peer','both'),pat):
                arm=arm_for(q,name);k=sha(enc([e,q,arm]));jobs.append(dict(episode=e,scenario='synthetic',question_role=q,arm=arm,expected=key,request_sha256=k))
                answer=key if c=='C' else ('B' if key=='A' else 'A') if c=='W' else 'UNKNOWN'
                sc[k]=dict(answer=answer,status='abstain' if c=='U' else 'scored',interval=[int(c=='C')]*2)
                rs[k]=dict(telemetry=dict(prompt_eval_count=123+len(jobs),prompt_eval_cached_count=0),wall_seconds=1.0)
    out,detail=analyze(jobs,sc,rs,cost)
    from itertools import product
    hist=Counter(sum(x['correct'][a] for x,a in zip(detail,seq)) for seq in product(('note_A','note_B'),repeat=len(detail)))
    require(hist=={int(k):v for k,v in out['fixed_one_note_capacity']['uniform_random_single_note']['count_by_correct'].items()},'Exact random enumeration')
    require(out['fixed_one_note_capacity']['hindsight_best_fixed_one_note_correct']==max(hist),'Hindsight capacity')
    for x,y in [('target','peer'),('target','D'),('peer','D'),('both','target')]:
        a,b=out['per_policy'][x],out['per_policy'][y];z=out['contrasts'][x+'_minus_'+y]
        require(z['fair_completion_expected_gap']==a['fair_completion_expected_accuracy']-b['fair_completion_expected_accuracy'],'Sensitivity arithmetic')
        require(z['net_answered']==a['correct']+a['wrong']-b['correct']-b['wrong'],'Coverage decomposition')
    with TemporaryDirectory() as td:
        stage=Path(td);(stage/'data.json').write_bytes(enc(out))
        table={'data.json':sha((stage/'data.json').read_bytes())}
        (stage/'manifest.json').write_bytes(enc(table));pin=sha(enc(table))
        require(tree_reader(stage,pin)[1]('data.json')==out,'Tree replay')
        (stage/'data.json').write_bytes(b'{}')
        try:tree_reader(stage,pin)
        except ValueError:pass
        else:raise ValueError('Changed member accepted')
    return dict(status='step41e_self_test_passed',synthetic_components=4,synthetic_receipts=32,
                exact_random_enumeration=16,coverage_decomposition=True,changed_member_rejected=True,**FLAGS)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','audit'])
    p.add_argument('--root',type=Path,default=Path.cwd());args=p.parse_args()
    result=selftest() if args.action=='self-test' else audit(args.root.resolve())
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
