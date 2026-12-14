#!/usr/bin/env python3
"""Read-only Step28 QA integrity audit and paired outcome analysis.
No model calls, allocation selection, or score changes. Packet-only mode is a
partial audit of uploaded artifacts, never a substitute for local raw audit.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, importlib.util, io, json, math, random, sys, tempfile, zipfile
from pathlib import Path

AUDIT='070a97ab284675b256b7b859b72f016b4e0aeccef93f8f77a3b987043f8cdad8'
DECISION='3522213d350f64f8a47bc7f115027ee12e784c87eb8279ee8b8a8a3d45630068'
PLAN='9d8e24bf99fb980ac385b85868065a8241959226c9a3814887a842106017685e'
RUNNER='528fd19424b339f67f8f5b2c1803e0a4a49d6cfdd59d5437d2d25251abae2d9a'
PACKETS=['a51a681b2ecfe9ca05c6dc1dfd8eea4a27495786d4631a92a887353711852dff','c971194108ae8ceab784334d72255d9e3fdc48d1f7f7e3aa2fe09bdd9c51c0da','11e6b61984e39eab465d6a50f2524d6c621448d7fac561f93b086d186ea8e9e5','a41618ec39ae52f76a8cfac53d222bd6d7946a4013bf781badfaf04743d1d29d']
# Hash the normalized files as written by the pinned runner's save().
SCORES=['3243a767f79f96386a91d7d9412ef7af86e551e3dbb7a2b113314345fb36d027','515861c8d5f03e86ad27e2f454ba7c14480b3097d5b2896f0580cb801df06e6d','07a21e4bd0aa63682fe757f13573cbd1debff8cb5ab58be84ce4f27ef3dde2fb','6d230e47394dd4bfafac95fb0419a44920cd28bf6f5167cd88735472af92a839']
BASE='results/step28/'
LOCK=BASE+'support_acquisition_recovery_v1/decision_lock/'
P='bamo-step28-official-qa-v1'
METHODS=('random','active_witness','coupled_expected_shared','exploration_only','reference_directed')
POLICIES=[(m,p) for m in METHODS for p in ('certified','ungated')]+[('fixed_reference','fixed_reference')]
REF=POLICIES[-1]; BAMO=('reference_directed','certified')
EXPECTED_STATUS={'scored':81,'context_flagged':1}

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def pretty(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def key(r):return sha(canon([r['episode'],r['selected']]))
def label(p):return '/'.join(p)
def verify_archive(path):
    req(sha(path.read_bytes())==AUDIT,'Audit archive SHA mismatch')
    with zipfile.ZipFile(path) as z:
        req(z.testzip() is None,'Archive CRC');m=json.loads(z.read('audit/archive_manifest.json'))
        req(len(m)==1479 and len(z.namelist())==1480 and set(z.namelist())==set(m)|{'audit/archive_manifest.json'},'Archive coverage')
        req(all(sha(z.read(k))==v for k,v in m.items()),'Archive member mismatch')
        req(sha(z.read(LOCK+'manifest.json'))==DECISION,'Decision manifest pin')
        dm=json.loads(z.read(LOCK+'manifest.json'));req(len(dm)==4 and all(sha(z.read(LOCK+k))==v for k,v in dm.items()),'Decision members')
        d=json.loads(z.read(LOCK+'final_decisions.json'));c=json.loads(z.read(BASE+'support_annotation_lock_v1/cohort.json'));r=json.loads(z.read('audit/audit_report.json'))
    req(r['status']=='support_decision_replay_audit_passed' and r['decision_manifest_sha256']==DECISION and r['budget_violations']==r['unsafe_certified_deployments']==0,'Decision audit status')
    return d,c,r

def mapping(ds,cohort):
    budgets={e['alias']:sorted(e['budgets']) for e in cohort};req(len(budgets)==29 and all(len(set(b))==3 for b in budgets.values()),'Cohort budgets')
    g={};pairs=collections.defaultdict(list)
    for i,r in enumerate(ds):
        p=(r['method'],r['policy']);e=r['episode'];b=r['budget'];k=(e,b,p)
        req(k not in g and e in budgets and b in budgets[e] and p in POLICIES and r['memory_bytes']<=b,'Deployment key/budget')
        g[k]=r;pairs[key(r)].append(i)
    req(set(g)=={(e,b,p) for e,bs in budgets.items() for b in bs for p in POLICIES} and len(ds)==957 and len(pairs)==82,'Deployment coverage')
    return budgets,g,dict(pairs)

def packets_and_scores(pfiles,sfiles,pairs):
    y={};prior={};qa={};counts=[];items_by_key={};all_p=[];all_s=[]
    for n,(pf,sf) in enumerate(zip(pfiles,sfiles)):
        pb=pf.read_bytes();p=json.loads(pb);s=read(sf)
        req(sha(pb)==PACKETS[n] and sha(pretty(s))==SCORES[n],'Pinned packet/score mismatch '+str(n))
        req(p['protocol']==s['protocol']==P and p['batch']==s['batch']==n and p['plan_sha256']==PLAN and s['packet_sha256']==sha(pb) and s['independent_review'] is False,'Packet provenance')
        rows={r['item_id']:r for r in s['rows']};items={r['item_id']:r for r in p['items']}
        req(len(rows)==len(s['rows'])==len(items)==len(p['items']) and set(rows)==set(items),'Rows coverage')
        for k,r in rows.items():
            i=items[k];req(k in pairs and k not in y and r['answer_sha256']==i['answer_sha256']==sha(i['answer'].encode()) and r['verdict'] in ('yes','no') and r['reason'].strip(),'Score binding')
            t=(i['question'],i['reference_answer'],i['answer_sha256']);req(t not in prior or prior[t]==r['verdict'],'Semantic consistency');prior[t]=r['verdict'];y[k]=int(r['verdict']=='yes');items_by_key[k]=i
        counts.append(dict(collections.Counter(r['verdict'] for r in rows.values())));all_p.append(p);all_s.append(s)
    req(counts==[{'yes':13,'no':11},{'yes':15,'no':9},{'yes':12,'no':11},{'yes':6,'no':4}] and len(y)==81,'Batch verdict ledger')
    unknown=sorted(set(pairs)-set(y));req(len(unknown)==1,'Unknown outcomes')
    # The unscored request is inferred by complement only in packet-only mode.
    return y,unknown[0],items_by_key,all_p,all_s,counts

def local_raw_audit(root,archive,ds,pairs,y,unknown,items,source_dir):
    runner=root/'experiments/step28/run_step28_official_qa.py';req(sha(runner.read_bytes())==RUNNER,'QA runner changed')
    spec=importlib.util.spec_from_file_location('locked_qa_runner',runner);q=importlib.util.module_from_spec(spec);sys.modules[spec.name]=q;spec.loader.exec_module(q)
    out=root/q.OUT;req(not (out/'execution.lock').exists(),'Active QA process')
    state_hash=sha((out/'state.json').read_bytes());plan_hash=sha((out/'plan.json').read_bytes());req(plan_hash==PLAN,'QA plan file pin')
    plan,h,pre,inv=q.setup(root,archive);req(read(out/'plan.json')==plan,'Rebuilt plan differs')
    s=read(out/'state.json');q.validate(out,plan,s);summary=q.summarize(plan,s)
    req(summary['status']=='official_qa_settled' and summary['physical_attempts']==82 and summary['statuses']==EXPECTED_STATUS and summary['batches']==4 and summary['official_qa_fields_used']==58,'Final ledger')
    req(summary['known_prompt_tokens']==833110 and summary['known_generated_tokens']==8960 and abs(summary['known_inference_seconds']-9086.361675829045)<1e-6,'Final cost ledger')
    req({k:v['decision_indices'] for k,v in plan['cells'].items()}==pairs,'Plan mapping differs')
    req(all(k==sha(canon([v['episode'],v['allocation']])) for k,v in plan['cells'].items()),'Cell key binding')
    qa=read(out/'qa_private.json');req(len(qa)==29 and sha((out/'qa_private.json').read_bytes())==s['qa_sha256'],'Private QA binding')
    def fetch(task):
        if source_dir is not None:return (source_dir/task).read_bytes()
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(plan['source_repo'],task,repo_type='dataset',revision=plan['source_revision'],local_files_only=True)).read_bytes()
    req(q.load_qa(plan,inv,fetch)==qa,'Source QA mismatch')
    order=sorted(pairs);req([b['keys'] for b in s['batches']]==[order[i:i+24] for i in range(0,82,24)],'Batch reservation order')
    flags=[]
    for k,x in s['cells'].items():
        req(x['request_sha256']==sha(q.canon(q.body(root,plan,h,pre,k,qa))),'Request hash mismatch '+k)
        f=out/f'raw/{k}.json';req(sha(f.read_bytes())==x['raw_sha256'],'Raw hash mismatch');raw=read(f);cl=q.classify(raw)
        for field in ('prompt_tokens','generated_tokens','done_reason','answer_sha256'):req(cl[field]==x[field],'Raw classification field '+field)
        if k==unknown:
            req(x['status']==cl['status']=='context_flagged' and x['interval']==[0,1],'Flagged classification');flags.append(dict(key=k,episode=plan['cells'][k]['episode'],allocation=plan['cells'][k]['allocation'],**cl))
        else:
            i=items[k];qq=qa[plan['cells'][k]['episode']];req(i['question']==qq['question'] and i['reference_answer']==qq['reference_answer'] and i['answer']==raw['message']['content'],'Raw/QA/packet binding')
            req(x['status']=='scored' and cl['status']=='awaiting_score' and x['interval']==[y[k],y[k]] and x['verdict']==('yes' if y[k] else 'no'),'Score state binding')
    req(sha((out/'state.json').read_bytes())==state_hash and sha((out/'plan.json').read_bytes())==plan_hash and not (out/'execution.lock').exists(),'Input changed during audit')
    evidence={str(p.relative_to(root)):p.read_bytes() for p in [out/'plan.json',out/'state.json',out/'qa_private.json',*sorted((out/'raw').glob('*.json')),*sorted((out/'packets').glob('*.json')),*sorted((out/'scores').glob('*.json'))]}
    req(len(list((out/'raw').glob('*.json')))==82,'Unexpected raw files')
    return dict(status='official_qa_raw_audit_passed',request_hashes_verified=82,raw_responses_reclassified=82,source_records_verified=29,source_files_verified=len(plan['source_file_sha256']),score_bindings_verified=81,summary=summary,flagged=flags,state_sha256=state_hash),evidence

def quantile(a,p):
    a=sorted(a);h=(len(a)-1)*p;i=math.floor(h);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(h-i)
def signflip(v):
    # Integer episode differences are in units of one budget success.
    counts={0:1};n=0
    for a in v:
        if not a:continue
        n+=1;out=collections.Counter()
        for t,c in counts.items():out[t+a]+=c;out[t-a]+=c
        counts=dict(out)
    observed=abs(sum(v));return sum(c for t,c in counts.items() if abs(t)>=observed)/2**n

def analyze(ds,budgets,g,pairs,y,u):
    episodes=sorted(budgets);n=len(episodes);full=[dict(y,**{u:j}) for j in (0,1)]
    # Same shared outcome is completed globally, not separately per policy.
    policy=[];mapped=[];lookup={};ep_rows=[]
    for p in POLICIES:
        rows=[g[e,b,p] for e in episodes for b in budgets[e]]
        sums=[sum(yy[key(r)] for r in rows) for yy in full];lookup[p]=sums
        rec=dict(method=p[0],policy=p[1],decisions=87,correct_if_unknown_0=sums[0],correct_if_unknown_1=sums[1],accuracy_interval=[min(sums)/87,max(sums)/87],mean_memory_bytes=sum(r['memory_bytes'] for r in rows)/87,unknown_decisions=sum(key(r)==u for r in rows),changed_vs_reference=sum(r['selected']!=g[r['episode'],r['budget'],REF]['selected'] for r in rows),budget_results=[])
        for j in range(3):
            rr=[g[e,budgets[e][j],p] for e in episodes];v=[sum(yy[key(r)] for r in rr) for yy in full];rec['budget_results'].append(dict(level=('low','medium','high')[j],accuracy_interval=[min(v)/n,max(v)/n],mean_memory_bytes=sum(r['memory_bytes'] for r in rr)/n))
        policy.append(rec)
    for i,r in enumerate(ds):
        k=key(r);mapped.append(dict(decision_index=i,episode=r['episode'],budget=r['budget'],budget_level=('low','medium','high')[budgets[r['episode']].index(r['budget'])],method=r['method'],policy=r['policy'],allocation=r['selected'],memory_bytes=r['memory_bytes'],qa_key=k,reward_lower=y.get(k,0),reward_upper=y.get(k,1)))
    contrast=[(BAMO,REF,'primary')]+[(BAMO,(m,'certified'),'secondary') for m in METHODS if m!='reference_directed']+[((m,'certified'),(m,'ungated'),'secondary_gate') for m in METHODS]+[(('reference_directed','ungated'),REF,'secondary')]+[(('reference_directed','ungated'),(m,'ungated'),'secondary') for m in METHODS if m!='reference_directed']
    result=[]
    rng=random.Random(20261208);draws=[rng.choices(range(n),k=n) for _ in range(20000)]
    for a,b,kind in contrast:
        scenarios=[];vectors=[]
        for j,yy in enumerate(full):
            v=[sum(yy[key(g[e,bb,a])]-yy[key(g[e,bb,b])] for bb in budgets[e]) for e in episodes];vectors.append(v)
            boot=[sum(v[i] for i in draw)/(3*n) for draw in draws]
            scenarios.append(dict(unknown_reward=j,mean_difference=sum(v)/(3*n),bootstrap_percentile_95=[quantile(boot,.025),quantile(boot,.975)],episode_wins=sum(t>0 for t in v),episode_ties=sum(t==0 for t in v),episode_losses=sum(t<0 for t in v),signflip_two_sided_p=signflip(v)))
        result.append(dict(a=label(a),b=label(b),kind=kind,sharp_identification_interval=[min(s['mean_difference'] for s in scenarios),max(s['mean_difference'] for s in scenarios)],scenarios=scenarios,bootstrap_sensitivity_envelope=[min(s['bootstrap_percentile_95'][0] for s in scenarios),max(s['bootstrap_percentile_95'][1] for s in scenarios)],changed_nodes=sum(key(g[e,bb,a])!=key(g[e,bb,b]) for e in episodes for bb in budgets[e]),changed_episodes=sum(any(key(g[e,bb,a])!=key(g[e,bb,b]) for bb in budgets[e]) for e in episodes)))
        for i,e in enumerate(episodes):ep_rows.append(dict(a=label(a),b=label(b),kind=kind,episode=e,difference_if_unknown_0=vectors[0][i]/3,difference_if_unknown_1=vectors[1][i]/3))
    return dict(policy_results=policy,contrasts=result,primary=result[0],statistical_scope='Post-outcome exploratory uncertainty analysis. Episode-equal and budget-equal primary contrast was locked; bootstrap and sign-flip are supplemental, not preregistered. Bootstrap resamples 29 episodes, 20000 draws seed 20261208, percentile interpolation. Scenario envelope is sensitivity summary, not a guaranteed population confidence interval. Sign-flip p-values assume independent symmetric episode differences under the null; not randomized assignment evidence. No multiplicity-adjusted confirmatory secondary claims. Unknown shared reward completed globally in {0,1}; observed cohort bounds are sharp.'),mapped,ep_rows

def csv_bytes(rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return f.getvalue().encode()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--audit',type=Path,default=Path.home()/'Downloads/step28_decision_audit_v1.zip');ap.add_argument('--output',type=Path,required=True);ap.add_argument('--packets-dir',type=Path,help='Partial audit of uploaded packet_NNN(1).json and step28_official_qa_scores_NNN.json; skips raw checks');ap.add_argument('--source-dir',type=Path,help='Directory containing exact original source files; otherwise use local HF cache only');a=ap.parse_args()
    req(not a.output.exists(),'Output already exists; preserve it');root=a.root.resolve();ds,cohort,support=verify_archive(a.audit);budgets,g,pairs=mapping(ds,cohort)
    if a.packets_dir is not None:
        pfiles=[a.packets_dir/f'packet_{i:03d}(1).json' for i in range(4)];sfiles=[a.packets_dir/f'step28_official_qa_scores_{i:03d}.json' for i in range(4)]
    else:
        out=root/(BASE+'official_qa_v1');pfiles=[out/f'packets/packet_{i:03d}.json' for i in range(4)];sfiles=[out/f'scores/scores_{i:03d}.json' for i in range(4)]
    y,u,items,ps,ss,counts=packets_and_scores(pfiles,sfiles,pairs)
    if a.packets_dir is not None:
        raw=dict(status='packet_mapping_audit_only',request_hashes_verified=0,raw_responses_reclassified=0,source_records_verified=0,score_bindings_verified=81,scope='Raw QA state and responses not available; unknown key inferred from complement.');evidence={f'packets/packet_{i:03d}.json':p.read_bytes() for i,p in enumerate(pfiles)}|{f'scores/scores_{i:03d}.json':pretty(s) for i,s in enumerate(ss)}
    else:raw,evidence=local_raw_audit(root,a.audit,ds,pairs,y,u,items,a.source_dir)
    analysis,mapped,ep_rows=analyze(ds,budgets,g,pairs,y,u)
    report=dict(protocol='bamo-step28-official-qa-audit-v1',status=raw['status'],audit_archive_sha256=AUDIT,decision_manifest_sha256=DECISION,qa_plan_sha256=PLAN,script_sha256=sha(Path(__file__).read_bytes()),archive_members_verified=1479,decision_members_verified=4,logical_decisions=957,unique_requests=82,scored=81,yes=46,no=35,unknown=1,batch_counts=counts,unknown_key=u,unknown_episode=ds[pairs[u][0]]['episode'],unknown_allocation=ds[pairs[u][0]]['selected'],unknown_mapped_decisions=len(pairs[u]),raw_audit=raw,analysis=analysis,model_calls=0,context_certified=False,independent_semantic_review=False,independent_algorithm_implementation=False,protocol_deviation=support['protocol_deviation'])
    files=evidence|{'analysis/report.json':pretty(report),'analysis/mapped_decisions.csv':csv_bytes(mapped),'analysis/episode_contrasts.csv':csv_bytes(ep_rows),'analysis/audit_step28_official_qa.py':Path(__file__).read_bytes()};files['analysis/manifest.json']=pretty({k:sha(v) for k,v in files.items()})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
    with zipfile.ZipFile(a.output) as z:
        req(z.testzip() is None and all(sha(z.read(k))==v for k,v in json.loads(z.read('analysis/manifest.json')).items()),'Output archive verification')
    print(json.dumps({k:report[k] for k in ('status','logical_decisions','unique_requests','scored','yes','no','unknown','unknown_episode','unknown_allocation','unknown_mapped_decisions','raw_audit')},indent=2));print(json.dumps(analysis['primary'],indent=2));print(json.dumps(dict(output=str(a.output),sha256=sha(a.output.read_bytes()),members=len(files)-1),indent=2))
if __name__=='__main__':main()
