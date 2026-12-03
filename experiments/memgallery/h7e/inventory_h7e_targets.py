#!/usr/bin/env python3
"""H7e.1: verify locked inputs and inventory structural target eligibility only.
Raw selected TRAIN JSON files contain QAs and are parsed for structural metadata.
Question/reference values are not accessed or exported. No inference or test data.
"""
import argparse, collections, hashlib, json, math, tempfile, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROTOCOL_SHA='a5db21a07832ef4254fbda13ff5aa6c7845c4a78672dec762c0867e4db2ab632'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def load(p,expected=None):
    b=p.read_bytes()
    require(expected is None or sha(b)==expected,f'Hash mismatch: {p}')
    return json.loads(b)
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()

def compare(actual,ref,path=''):
    if isinstance(ref,dict):
        require(isinstance(actual,dict) and set(actual)==set(ref),'Keys differ: '+path)
        for k in ref:
            if k=='planning_seconds_mean':
                require(isinstance(actual[k],(int,float)) and math.isfinite(actual[k]) and actual[k]>=0,'Invalid timing');continue
            compare(actual[k],ref[k],path+'/'+k)
    elif isinstance(ref,list):
        require(isinstance(actual,list) and len(actual)==len(ref),'Length differs: '+path)
        for i,(a,b) in enumerate(zip(actual,ref)): compare(a,b,path+'/'+str(i))
    elif isinstance(ref,float):
        require(isinstance(actual,(int,float)) and math.isclose(actual,ref,rel_tol=0,abs_tol=1e-10),'Value differs: '+path)
    else: require(actual==ref,'Value differs: '+path)

def inputs(cohort_path,local_summary,archive):
    p=load(HERE/'h7e_target_protocol.json',PROTOCOL_SHA)
    decisions=load(HERE/'h7e_prequery_decisions.json',p['decision_lock_sha256'])
    ref=load(HERE/'h7d_reference_summary.json',p['reference_summary_sha256'])
    compare(load(local_summary),ref)
    cohort=load(cohort_path/'summary.json',p['cohort_sha256'])
    require(cohort['status']=='locked' and cohort['selected_episodes']==p['selected_episodes'],'Cohort mismatch')
    for name,h in cohort['output_hashes'].items(): require(sha((cohort_path/name).read_bytes())==h,'Cohort output mismatch: '+name)
    obs=load(cohort_path/'observations.json');require(len(obs)==6,'History count mismatch')
    require(sha(archive.read_bytes())==p['oracle_archive_sha256'],'Oracle archive hash mismatch')
    with zipfile.ZipFile(archive) as z:
        mat=json.loads(z.read('audit/observed_matrices.json'));require(sha(canon(mat))==p['matrix_sha256'],'Matrix mismatch')
        for e in p['selected_episodes']:
            ep=e['episode_alias']; arms=json.loads(z.read(f'pool/{ep}/allocations.json')); rows=decisions[ep]['budgets']; ids=[a['arm_id'] for a in arms]
            require(len(arms)==len(rows) and decisions[ep]['episode_id']==e['episode_id'],'Decision shape mismatch')
            for i,r in enumerate(rows):
                require(r['budget']==arms[i]['memory_bytes'] and r['feasible']==ids[:i+1],'Budget mismatch')
                require(all(r[k] in r['feasible'] for k in ('proxy_robust','proxy_nominal','recent_first')) and all(v['arm'] in r['feasible'] for v in r['wtm'].values()),'Infeasible locked decision')
    return p,cohort,{o['episode_id']:o for o in obs}

def classify(q,sid,rounds):
    # DO NOT access question or answer values in this stage.
    if not isinstance(q,dict): return 'malformed_qa'
    sessions=q.get('session_id')
    if not isinstance(sessions,list) or not all(isinstance(s,str) for s in sessions): return 'malformed_session_id'
    if sid not in sessions: return 'other_session'
    if sessions!=[sid]: return 'multi_session'
    clue=q.get('clue'); point=q.get('point')
    if not isinstance(clue,list) or not all(isinstance(c,str) for c in clue): return 'malformed_clue'
    if not clue: return 'no_clue'
    if not set(clue)<=rounds: return 'clue_outside_session'
    if not isinstance(point,str) or not point.strip(): return 'invalid_point'
    if point in {'AR','KR','CD'}: return 'excluded_point'
    if q.get('question_image'): return 'query_image_required'
    return 'candidate'

def inventory(doc,e,observation):
    sid=e['session_id']; sessions=[s for s in doc['multi_session_dialogues'] if s['session_id']==sid]
    require(len(sessions)==1,'Selected session missing or duplicated')
    hist=[dict(round=r['round'],user=r['user'],assistant=r['assistant'],image_ids=r.get('image_id',[])) for r in sessions[0]['dialogues']]
    require(hist==observation['history'] and len(hist)==e['rounds'],'History differs from cohort lock')
    rounds={r['round'] for r in hist}; require(len(rounds)==len(hist) and all(isinstance(r,str) for r in rounds),'Invalid round IDs')
    qas=doc['human-annotated QAs'];require(isinstance(qas,list),'Unexpected QA container')
    counts=collections.Counter(); rows=[]
    for i,q in enumerate(qas):
        status=classify(q,sid,rounds);counts[status]+=1
        if status=='candidate':
            rows.append(dict(episode_alias=e['episode_alias'],episode_id=e['episode_id'],source_qa_index=i,query_id=f"{e['scenario']}::qa_{i:04d}",point=q['point'],clue_rounds=q['clue']))
    return rows,dict(episode_alias=e['episode_alias'],episode_id=e['episode_id'],scenario=e['scenario'],scenario_qa_count=len(qas),structural_candidates=len(rows),reason_counts=dict(counts),status='structural_candidates_pending_semantic_audit' if rows else 'no_structural_candidates')

def selftest():
    class NoText(dict):
        def __getitem__(self,k):
            require(k not in ('question','answer'),'QA text touched');return super().__getitem__(k)
        def get(self,k,*a):
            require(k not in ('question','answer'),'QA text touched');return super().get(k,*a)
    q=NoText(session_id=['D1'],clue=['D1:R1'],point='X',question='secret',answer='secret')
    assert classify(q,'D1',{'D1:R1'})=='candidate'
    for patch,expected in [({'session_id':['D1','D2']},'multi_session'),({'session_id':['D2']},'other_session'),({'clue':[]},'no_clue'),({'clue':['D2:R1']},'clue_outside_session'),({'point':'AR'},'excluded_point'),({'question_image':['img']},'query_image_required')]:
        assert classify(NoText(q,**patch),'D1',{'D1:R1'})==expected
    h=[dict(round='D1:R1',user='u',assistant='a',image_ids=[])]
    doc={'multi_session_dialogues':[{'session_id':'D1','dialogues':[dict(round='D1:R1',user='u',assistant='a')]}],'human-annotated QAs':[q,NoText(q,point='KR')]}
    e=dict(session_id='D1',rounds=1,episode_alias='ep01',episode_id='S::D1',scenario='S')
    rows,s=inventory(doc,e,dict(history=h));assert len(rows)==1 and rows[0]['source_qa_index']==0 and 'question' not in rows[0] and s['reason_counts']=={'candidate':1,'excluded_point':1}
    compare({'v':1.+1e-15,'planning_seconds_mean':1.},{'v':1.,'planning_seconds_mean':2.})
    print('Self-test passed: structural filters, protected QA text, stable indices, numeric parity. No model calls.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--cohort',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2'))
    ap.add_argument('--local-summary',type=Path,default=Path('results/memgallery/h7d_cross_episode_v1/summary.json'))
    ap.add_argument('--split-lock',type=Path,default=Path('results/memgallery/structural_audit/scenario_split.json'))
    ap.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h7_final_oracle_audit_v1.zip')
    ap.add_argument('--output',type=Path,default=Path('results/memgallery/h7e_target_inventory_v1'))
    ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: selftest();return
    root=a.root.resolve();out=root/a.output
    require(not out.exists(),'Inventory already exists; preserve the lock')
    p,cohort,obs=inputs(root/a.cohort,root/a.local_summary,a.archive)
    lock=load(root/a.split_lock,p['split_sha256']); docs={};source_hashes={}
    # Pre-target decision/protocol checks must precede raw QA-containing file access.
    for scenario in sorted({e['scenario'] for e in p['selected_episodes']}):
        require(lock['membership'][scenario]=='train' and Path(scenario).name==scenario,'Non-train/unsafe scenario')
        name=scenario+'.json';h=p['source_hashes'][name];require(lock['hashes'][name]==h,'Source lock mismatch')
        docs[scenario]=load(root/'data/memgallery/data/dialog'/name,h);source_hashes[name]=h
    rows=[];by_episode=[]
    for e in p['selected_episodes']:
        rr,ss=inventory(docs[e['scenario']],e,obs[e['episode_id']]);rows.extend(rr);by_episode.append(ss)
    require(len({r['query_id'] for r in rows})==len(rows),'Duplicate candidate QA ID')
    summary=dict(protocol=p['protocol'],stage='metadata_inventory_only',status='structural_inventory_locked',protocol_sha256=PROTOCOL_SHA,decision_lock_sha256=p['decision_lock_sha256'],cohort_sha256=p['cohort_sha256'],matrix_sha256=p['matrix_sha256'],split_sha256=p['split_sha256'],source_hashes=source_hashes,script_sha256=sha(Path(__file__).read_bytes()),local_h7d_summary_sha256=sha((root/a.local_summary).read_bytes()),original_episodes=6,original_scenarios=5,structural_candidates=len(rows),episodes_with_candidates=sum(x['structural_candidates']>0 for x in by_episode),scenarios_with_candidates=len({x['scenario'] for x in by_episode if x['structural_candidates']>0}),by_episode=by_episode,model_calls=0,target_question_answer_values_accessed=False,scope='selected train raw JSON parsed; only structural QA metadata used; no validation/test files; no semantic approval')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'inventory';stage.mkdir();dump(stage/'candidates.json',rows);summary['candidates_sha256']=sha((stage/'candidates.json').read_bytes());dump(stage/'summary.json',summary);stage.rename(out)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
