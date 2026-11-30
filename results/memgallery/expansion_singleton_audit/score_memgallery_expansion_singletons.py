"""Verify the complete locked train reward bank and reproduce fixed AI-assisted judgments."""
import argparse, csv, hashlib, io, json, statistics as st, tempfile, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import build_memgallery_expansion_reward as runner

# Scores in image-index order (IMG_001, IMG_002, ...), not lexical mask order.
# Full and recent respectively. Endpoints are inherited without changes.
J = {
 'Architecture':{
 '0042':([1]*5,[.5]*5,'All four / two documentary titles'),
 '0044':([1]*5,[0]*5,'First title correct / wrong'),
 '0045':([0]*5,[0]*5,'Incomplete or extra IDs in affirmative selection'),
 '0046':([1]*5,[0]*5,'Correct yes / incorrect no')},
 'Baking':{
 '0099':([.5]*3,[.5]*3,'Meaningful items but market or other required items omitted'),
 '0100':([.5]*3,[.5]*3,'Meaningful process but incomplete required steps'),
 '0101':([1]*3,[0,1,1],'Correct ID except recent image 1 refusal'),
 '0102':([1]*3,[.5,0,0],'Full lists all three; recent image 1 identifies hawthorn only; others abstain')},
 'Education':{
 '0091':([1]*4,[1]*4,'All four categories'),
 '0092':([1,0,0,0],[1,0,0,0],'Exact ID only with image 1; image 3 wrong; others refuse'),
 '0093':([1]*4,[0]*4,'Self-introduction link / refusal'),
 '0094':([0,1,0,0],[0]*4,'Exact ID only in full text with image 2; refusals otherwise'),
 '0095':([1]*4,[0]*4,'All platforms / refusal'),
 '0096':([1,0,0,1],[0,0,0,1],'Exact ID in full with images 1 or 4 and recent with image 4; other responses refuse'),
 '0097':([1]*4,[1]*4,'All five SMART terms'),
 '0098':([1]*4,[1]*4,'Correct prototype and deadline'),
 '0099':([1]*4,[1]*4,'Monthly and reason'),
 '0100':([1]*4,[1]*4,'Iterative feedback and refinement'),
 '0101':([1]*4,[1]*4,'Gradual immersion and iteration'),
 '0102':([1]*4,[1]*4,'All four achievements')},
 'Nature':{
 '0069':([1]*4,[0]*4,'All four factors / absent or general e-commerce factors'),
 '0070':([0]*4,[0]*4,'Explicit refusal even for image 1'),
 '0071':([1]*4,[1]*4,'Correct count 3'),
 '0072':([1,0,1,1],[0]*4,'Full exact set except image 2 final selection only; recent incomplete, wrong or refused set')},
 'Python':{
 '0044':([1]*5,[0]*5,'Dog walk near pond / refusal'),
 '0045':([1]*5,[0]*5,'White petals and calming feeling / refusal'),
 '0046':([1]*5,[0]*5,'Correct center contrast / refusal'),
 '0047':([0,1,1,1,1],[0]*5,'Count 4 except full image 1 counts 5; recent counts 0 or 1'),
 '0061':([1]*5,[1]*5,'Correct season'),
 '0063':([1]*5,[1]*5,'Pattern recognition from plant reading')}
}
# Explicit final selected sets for the two multi-ID queries, used only for auxiliary F1.
F1 = {('Architecture','0045','F'):[.4,2/3,.4,.5,.5],
      ('Architecture','0045','R'):[.5,2/3,.5,.4,.5],
      ('Nature','0072','F'):[1,.5,1,1],
      ('Nature','0072','R'):[0,.5,2/3,.5]}

def sha(b): return hashlib.sha256(b).hexdigest()
def rows(b): return list(csv.DictReader(io.StringIO(b.decode())))
def write(path, data):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def extract_flat(zpath, target, files):
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for f in files:
            matches=[n for n in z.namelist() if Path(n).name==f]; assert len(matches)==1, (f,matches)
            (target/f).write_bytes(z.read(matches[0]))
def aggregate(data):
    groups=defaultdict(list)
    for r in data: groups[(r['episode_id'],r['allocation'])].append(r)
    ar=[]
    for (e,a),rs in sorted(groups.items()):
        costs={int(r['memory_bytes']) for r in rs}; assert len(costs)==1
        ar.append(dict(episode_id=e,allocation=a,cost_bytes=costs.pop(),n=len(rs),utility=st.mean(float(r['score']) for r in rs)))
    fronts=[]; margins=[]
    for e in sorted({r['episode_id'] for r in ar}):
        rr=[r for r in ar if r['episode_id']==e]; by={r['allocation']:r for r in rr}; n=len(rr[0]['allocation'])-2
        for r in rr:
            dom=[s['allocation'] for s in rr if s['cost_bytes']<=r['cost_bytes'] and s['utility']>=r['utility']-1e-12 and (s['cost_bytes']<r['cost_bytes'] or s['utility']>r['utility']+1e-12)]
            fronts.append(dict(**r,pareto=not dom,dominated_by=';'.join(dom)))
        for i in range(n):
            mask='D'*i+'L'+'D'*(n-i-1); d='D'*n
            r=by['R:'+mask]['utility']-by['R:'+d]['utility']; f=by['F:'+mask]['utility']-by['F:'+d]['utility']; cost=by['F:'+mask]['cost_bytes']-by['F:'+d]['cost_bytes']
            margins.append(dict(episode_id=e,image_index=i+1,cost_bytes=cost,recent_gain=r,full_gain=f,interaction=f-r,recent_gain_per_kib=r*1024/cost,full_gain_per_kib=f*1024/cost))
    return ar,fronts,margins

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input-dir',type=Path,default=Path.home()/'Downloads');p.add_argument('--output',type=Path,default=Path('results/memgallery/expansion_singleton_audit'));a=p.parse_args();d=a.input_dir
    src=d/'bamo_memgallery_expansion_singletons.zip'; old=d/'bamo_memgallery_expansion_endpoints.zip'; oldaudit=d/'bamo_step26b2_endpoint_audit.zip'
    assert sha(src.read_bytes())==SOURCE_SHA, 'Fixed judgments only apply to the reviewed archive'
    assert sha(old.read_bytes())==ENDPOINT_SHA and sha(oldaudit.read_bytes())==AUDIT_SHA
    with tempfile.TemporaryDirectory() as td:
        t=Path(td); prep=t/'prepared';audit=t/'audit';approval=t/'approval'
        extract_flat(d/'bamo_memgallery_prepared_train.zip',prep,['config.json','summary.json','observations.json','evaluation_queries.json','scope_review.csv','image_manifest.csv'])
        extract_flat(d/'bamo_step26a3_scope_audit.zip',audit,['scope_review_audited.csv','pilot_plan.json','audit_summary.json','pilot_image_manifest.csv'])
        extract_flat(d/'bamo_step26b2_expansion.zip',approval,['expansion_approval.json','visual_scope_review.csv'])
        cases,cfg=runner.prepare(SimpleNamespace(prepared=prep,audit=audit,approval=approval/'expansion_approval.json',images=d/'bamo_memgallery_expansion_images.zip'))
    by={c['case_id']:c for c in cases}; assert len(by)==372
    with zipfile.ZipFile(oldaudit) as z: previous={r['case_id']:r for r in rows(z.read('scored_predictions.csv'))}
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(old) as oldz:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        root=next(n[:-11] for n in z.namelist() if n.endswith('/config.json'))
        locked=json.loads(z.read(root+'config.json')); assert locked==dict(cfg,simulation=False,url=locked['url'])
        for n in oldz.namelist():
            if not n.endswith('/'): assert z.read(n)==oldz.read(n),n
        pred=rows(z.read(root+'singletons/predictions.csv')); review=rows(z.read(root+'singletons/review_blind.csv')); report=json.loads(z.read(root+'singletons/summary.json'))
        assert len(pred)==len(review)==len(by)==372 and report['cases']==372 and not report['simulation']
        assert set(by)=={r['case_id'] for r in pred}=={r['review_id'] for r in review}=={Path(n).stem for n in z.namelist() if '/cache/' in n and n.endswith('.json')}
        assert not [n for n in z.namelist() if '/failed/' in n and not n.endswith('/')]
        rr={r['review_id']:r for r in review}; scored=[]
        for r in pred:
            cid=r['case_id']; c=by[cid]; b=rr[cid]; cache=json.loads(z.read(root+'cache/'+cid+'.json')); m=runner.joint.meta(c)
            assert cache['meta']==m and cache['answer']==runner.base.validate_response(cache['raw_response'])==r['answer']==b['candidate_answer']
            for k,v in m.items(): assert (json.loads(r[k]) if isinstance(v,list) else int(r[k]) if isinstance(v,int) else r[k])==v,(cid,k)
            for k in ('episode_id','query_id','point','question','reference_answer','history_full'): assert b[k]==c[k],(cid,k)
            assert float(r['seconds'])==cache['seconds']; assert int(r['prompt_tokens'])==cache['raw_response']['prompt_eval_count']; assert int(r['generated_tokens'])==cache['raw_response']['eval_count']
            if cid in previous:
                x=previous[cid]; assert all(x[k]==v for k,v in r.items()); s=float(x['score']); note=x['review_note']; f1=x['image_set_f1']
            else:
                q=r['query_id']; group=q.split('_')[0]; key=q.split('qa_')[-1]; mode,mask=r['allocation'].split(':'); assert mask.count('L')==1
                i=mask.index('L'); f,rc,note=J[group][key]; s=(f if mode=='F' else rc)[i]
                f1=F1.get((group,key,mode),[s]*len(mask))[i] if r['point']=='VS' else ''
            b['score']=s;b['notes']=note;scored.append(dict(**r,score=s,review_note=note,answer_sha256=sha(r['answer'].encode()),flagged=r['query_id'] in cfg['flagged_query_ids'],image_set_f1=f1))
    assert len(previous)==120 and len(scored)==372
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/'scored_predictions.csv',scored);write(a.output/'review_blind_scored.csv',review)
    result={'source_sha256':SOURCE_SHA,'endpoint_sha256':ENDPOINT_SHA,'prior_audit_sha256':AUDIT_SHA,'verified_cases':len(scored),'previous_unchanged':len(previous),'new_cases':252,'report':report,'scoring':'AI-assisted fixed judgments; not independent human annotation','scenarios':{}}
    for name,rs in [('all',scored),('exclude_flagged',[r for r in scored if not r['flagged']]),('image_set_f1',[dict(r,score=float(r['image_set_f1'])) if r['point']=='VS' else r for r in scored])]:
        ar,fr,mg=aggregate(rs)
        for fn,v in [('allocation_scores',ar),('pareto_frontier',fr),('singleton_marginals',mg)]:write(a.output/(name+'_'+fn+'.csv'),v)
        result['scenarios'][name]={'allocations':len(ar),'pareto':sum(r['pareto'] for r in fr),'marginals':{mode:dict(Counter('positive' if r[mode+'_gain']>1e-10 else 'negative' if r[mode+'_gain']< -1e-10 else 'zero' for r in mg)) for mode in ('recent','full')}}
    new=[r for r in scored if r['case_id'] not in previous]; result['new_response_scores']=dict(Counter(str(r['score']) for r in new)); result['new_seconds']=sum(float(r['seconds']) for r in new); result['new_input_tokens']=sum(int(r['prompt_tokens']) for r in new);result['new_output_tokens']=sum(int(r['generated_tokens']) for r in new)
    (a.output/'audit_summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))

SOURCE_SHA = '7d36f88f89c31ced95e95ed9c2782ff68e66171d3786244e6d7accf2abafb8cb'
ENDPOINT_SHA = '891d4c948910a4af2ba52d2b6f4cb9fa3949c90d7d6546044669f34eae51b2be'
AUDIT_SHA = '261e468d464a08c4ab8dd0b26ae3e7352bea8905c0107530485acd39d44b2a44'
if __name__=='__main__':main()
