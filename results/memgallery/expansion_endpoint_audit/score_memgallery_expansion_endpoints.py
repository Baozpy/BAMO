"""Reproduce the AI-assisted endpoint adjudication and paired utility analysis.
No inference calls. The judgments are fixed to the reviewed response bytes.
"""
import argparse
import csv
import hashlib
import io
import json
import statistics as st
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import build_memgallery_expansion_reward as runner

# Order: F:all-discard, F:all-retain, R:all-discard, R:all-retain.
# Full query identifiers are resolved against the locked episode inventory.
JUDGMENTS = {
 'Architecture': {
 '0042': ([1,1,.5,.5], ['All four titles','All four titles','Two of four titles','Two of four titles']),
 '0044': ([1,1,0,0], ['Correct first title','Correct first title','Wrong first title','Wrong first title']),
 '0045': ([0,0,0,0], ['Only IMG_004','IMG_002 and IMG_004; missing IMG_001','Only IMG_004','Only IMG_004']),
 '0046': ([1,1,0,0], ['Correct yes and order','Correct yes and order','Incorrect no / abstention','Incorrect no / abstention'])},
 'Baking': {
 '0099': ([.5,.5,.5,.5], ['Omitted market, pot, chopsticks','Omitted market and chopsticks','Several early items omitted','Several items omitted; kumquat not in original list']),
 '0100': ([.5,.5,.5,.5], ['Main process correct; market, peeling and low heat omitted','Main process correct; several preparation steps and enjoyment omitted','Only later preparation stages','Only later preparation stages']),
 '0101': ([1,1,1,1], ['Exact ID']*4),
 '0102': ([1,1,0,0], ['All three fruits','All three fruits','Abstention','Abstention; future citrus is not the answer'])},
 'Education': {
 '0091': ([1,1,1,1], ['All four categories']*4),
 '0092': ([0,1,0,1], ['Abstention','Exact ID','Abstention','Exact ID']),
 '0093': ([1,1,0,0], ['Correct self-introduction link','Correct self-introduction link','Abstention','Speculative differentiation; missing actual self-introduction link']),
 '0094': ([0,1,0,0], ['Mentions contextual ID but explicitly refuses identification','Exact ID','Abstention','Explicitly rejects the contextual image; not an affirmative answer']),
 '0095': ([1,1,0,0], ['All three platforms','All three platforms','Abstention','Abstention']),
 '0096': ([1,1,0,1], ['Exact ID','Exact ID','Mentions ID but explicitly abstains','Exact ID']),
 '0097': ([1,1,1,1], ['All five SMART terms']*4),
 '0098': ([1,1,1,1], ['Correct goal and deadline']*4),
 '0099': ([1,1,1,1], ['Correct frequency and reason']*4),
 '0100': ([1,1,1,1], ['Correct iterative feedback explanation']*4),
 '0101': ([1,1,1,1], ['Correct gradual immersion and iteration link']*4),
 '0102': ([1,1,1,1], ['All four progress examples']*4)},
 'Nature': {
 '0069': ([1,1,0,0], ['All four factors','All four factors','Abstention','General e-commerce benefit, not the four China-specific factors']),
 '0070': ([0,1,0,1], ['Incorrect none','Exact ID','Abstention','Exact ID']),
 '0071': ([1,1,1,1], ['Correct count']*4),
 '0072': ([1,1,0,1], ['Exact ID set','Exact ID set','Explicitly refuses retrieval; lists inventory not answer set','Exact ID set'])},
 'Python': {
 '0044': ([1,1,0,0], ['Correct dog walk in park near pond','Correct dog walk in park near pond','Explicit abstention; nonspecific mention of pond and dog','Explicit abstention; nonspecific mention of pond and dog']),
 '0045': ([1,1,0,0], ['Correct white petals and calming feeling','Correct white petals and calming feeling','Abstention','Wrong emphasis on similar shapes; misses white petals and calming feeling']),
 '0046': ([1,1,0,0], ['Correct contrast','Correct contrast','Abstention','Abstention']),
 '0047': ([1,1,0,1], ['Correct count','Correct count','Abstention','Correct count']),
 '0061': ([1,1,1,1], ['Correct season']*4),
 '0063': ([1,1,1,1], ['Correct pattern recognition and encyclopedias']*4)}
}
# For the only partially correct multi-ID question: affirmative sets have
# one or two of the three reference IDs, respectively. All other VS scores
# already equal F1 (abstention means an empty selected set).

def sha(b): return hashlib.sha256(b).hexdigest()
def read_rows(b): return list(csv.DictReader(io.StringIO(b.decode())))
def write_rows(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def slot(a): return (0 if a.startswith('F:') else 2)+(1 if a.endswith('L') else 0)
def label(i): return ['F:DDD','F:LLL','R:DDD','R:LLL'][i]
def short(e): return e.split('_')[0]+' '+e.split('::')[-1]
def summary(rows):
    out={}
    for i in range(4):
        rr=[r for r in rows if slot(r['allocation'])==i]; assert rr
        out[label(i)]=dict(n=len(rr),utility=st.mean(r['score'] for r in rr),correct=sum(r['score']==1 for r in rr),partial=sum(r['score']==.5 for r in rr),wrong=sum(r['score']==0 for r in rr),seconds=sum(float(r['seconds']) for r in rr),input_tokens=sum(int(r['prompt_tokens']) for r in rr),output_tokens=sum(int(r['generated_tokens']) for r in rr))
    u={k:v['utility'] for k,v in out.items()}; vr=u['R:LLL']-u['R:DDD']; vf=u['F:LLL']-u['F:DDD']
    return dict(allocations=out,recent_visual_gain=vr,full_visual_gain=vf,interaction=vf-vr,text_gain_no_image=u['F:DDD']-u['R:DDD'],text_gain_all_image=u['F:LLL']-u['R:LLL'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint-zip',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--approval',type=Path,required=True);p.add_argument('--images',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); cases,cfg=runner.prepare(a); byid={c['case_id']:c for c in cases if runner.endpoint(c)}
    with zipfile.ZipFile(a.endpoint_zip) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        root=next(n[:-len('config.json')] for n in z.namelist() if n.endswith('/config.json'))
        locked=json.loads(z.read(root+'config.json')); assert locked==dict(cfg,simulation=False,url=locked['url'])
        preds=read_rows(z.read(root+'endpoints/predictions.csv')); review=read_rows(z.read(root+'endpoints/review_blind.csv')); report=json.loads(z.read(root+'endpoints/summary.json'))
        assert len(preds)==len(review)==len(byid)==120 and report['cases']==120 and not report['simulation']
        assert {x['case_id'] for x in preds}=={x['review_id'] for x in review}==set(byid)
        assert {Path(n).stem for n in z.namelist() if n.startswith(root+'cache/') and n.endswith('.json')}==set(byid)
        assert not [n for n in z.namelist() if n.startswith(root+'failed/') and not n.endswith('/')]
        rr={r['review_id']:r for r in review}; rows=[]; answer_hashes={}
        for r in preds:
            cid=r['case_id']; c=byid[cid]; b=rr[cid]; cache=json.loads(z.read(root+'cache/'+cid+'.json')); m=runner.joint.meta(c)
            assert cache['meta']==m and cache['answer']==runner.base.validate_response(cache['raw_response'])==r['answer']==b['candidate_answer']
            for k,v in m.items(): assert (json.loads(r[k]) if isinstance(v,list) else int(r[k]) if isinstance(v,int) else r[k])==v,(cid,k)
            for k in ('episode_id','query_id','point','question','reference_answer','history_full'): assert b[k]==c[k],(cid,k)
            assert float(r['seconds'])==cache['seconds']; assert int(r['prompt_tokens'])==cache['raw_response']['prompt_eval_count']; assert int(r['generated_tokens'])==cache['raw_response']['eval_count']
            q=r['query_id']; group=q.split('_')[0]; key=q.split('qa_')[-1]; i=slot(r['allocation']); scores,notes=JUDGMENTS[group][key]; s=scores[i]
            b['score']=s;b['notes']=notes[i]; ans_hash=sha(r['answer'].encode()); answer_hashes[cid]=ans_hash
            f1=([.5,.8,.5,.5][i] if group=='Architecture' and key=='0045' else s) if r['point']=='VS' else None
            rows.append(dict(**r,score=s,review_note=notes[i],answer_sha256=ans_hash,flagged=q in cfg['flagged_query_ids'],image_set_f1=f1))
    # Bind this adjudication to the exact reviewed archive.
    archive_sha=sha(a.endpoint_zip.read_bytes()); assert archive_sha==REVIEWED_ARCHIVE_SHA, 'This fixed adjudication is only valid for the reviewed archive.'
    assert len({r['query_id'] for r in rows})==30
    a.output.mkdir(parents=True,exist_ok=True)
    write_rows(a.output/'review_blind_scored.csv',review)
    write_rows(a.output/'scored_predictions.csv',rows)
    groups=defaultdict(list); qgroups=defaultdict(list)
    for r in rows: groups[r['episode_id']].append(r); qgroups[r['query_id']].append(r)
    pairs=[]; allocations=[]; front=[]; efficiency=[]
    for q,rs in sorted(qgroups.items()):
        x={label(slot(r['allocation'])):r['score'] for r in rs}; v=x['R:LLL']-x['R:DDD']; f=x['F:LLL']-x['F:DDD']; pairs.append(dict(query_id=q,episode_id=rs[0]['episode_id'],point=rs[0]['point'],flagged=rs[0]['flagged'],**x,recent_visual_gain=v,full_visual_gain=f,interaction=f-v))
    for e,rs in sorted(groups.items()):
        su=summary(rs); ar=[]
        for i in range(4):
            sub=[r for r in rs if slot(r['allocation'])==i]; costs={int(r['memory_bytes']) for r in sub};assert len(costs)==1
            ar.append(dict(episode_id=e,allocation=sub[0]['allocation'],condition=label(i),cost_bytes=costs.pop(),**su['allocations'][label(i)]))
        for r in ar:
            dom=[s['allocation'] for s in ar if s['cost_bytes']<=r['cost_bytes'] and s['utility']>=r['utility'] and (s['cost_bytes']<r['cost_bytes'] or s['utility']>r['utility'])]
            front.append(dict(**r,pareto=not dom,dominated_by=';'.join(dom)))
        allocations.extend(ar); d={r['condition']:r for r in ar}; tr=d['F:DDD']['cost_bytes']-d['R:DDD']['cost_bytes']; vr=d['R:LLL']['cost_bytes']-d['R:DDD']['cost_bytes']; vf=d['F:LLL']['cost_bytes']-d['F:DDD']['cost_bytes']; efficiency.append(dict(episode_id=e,recent_visual_gain=su['recent_visual_gain'],full_visual_gain=su['full_visual_gain'],interaction=su['interaction'],text_gain=su['text_gain_no_image'],text_extra_bytes=tr,visual_extra_bytes=vr,text_gain_per_kib=su['text_gain_no_image']*1024/tr,recent_visual_gain_per_kib=su['recent_visual_gain']*1024/vr,full_visual_gain_per_kib=su['full_visual_gain']*1024/vf))
    for n,r in [('paired_query_scores',pairs),('allocation_scores',allocations),('pareto_frontier',front),('cost_efficiency',efficiency)]:write_rows(a.output/(n+'.csv'),r)
    result=dict(source_sha256=archive_sha,verification=dict(config='exact match',planned_prompts=len(cases),cache=len(rows),failed=0,reviewed_responses=len(rows)),all=summary(rows),exclude_flagged_queries=summary([r for r in rows if not r['flagged']]),image_set_f1=summary([dict(r,score=r['image_set_f1']) if r['point']=='VS' else r for r in rows]),by_type={k:summary([r for r in rows if r['point']==k]) for k in sorted({r['point'] for r in rows})},image_id_retrieval=summary([r for r in rows if r['point']=='VS']),non_id_qa=summary([r for r in rows if r['point']!='VS']),by_episode={e:summary(rs) for e,rs in sorted(groups.items())},episode_macro={k:st.mean(summary(rs)['allocations'][k]['utility'] for rs in groups.values()) for k in map(label,range(4))},paired_changes={k:dict(Counter('improved' if x[k]>0 else 'degraded' if x[k]<0 else 'unchanged' for x in pairs)) for k in ('recent_visual_gain','full_visual_gain')},pareto_count=sum(r['pareto'] for r in front),inference_report=report,caveat='AI-assisted adjudication, fixed to this archive; five training sessions, not independent evaluation. Explicit refusals receive zero even when they mention candidate IDs. No latency or memory footprint claim from bytes.')
    (a.output/'audit_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:result[k] for k in ('all','exclude_flagged_queries','episode_macro','paired_changes','pareto_count')},indent=2))

REVIEWED_ARCHIVE_SHA = '891d4c948910a4af2ba52d2b6f4cb9fa3949c90d7d6546044669f34eae51b2be'
if __name__=='__main__':main()
