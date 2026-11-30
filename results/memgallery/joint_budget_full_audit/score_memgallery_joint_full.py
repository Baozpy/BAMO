"""Audit the locked joint-budget development endpoints without inference."""
import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path
from collections import defaultdict
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint
import score_memgallery_joint_screen as screen

MODES = joint.ALLOCATIONS
ROOT = screen.ROOT
# Auxiliary review of the new full-text answers; preserve prior screen judgments.
FULL = {q: ((1, 'Correct core answer; agrees with reference and history.'),)*2 for q in screen.LABELS}
FULL['qa_0032'] = ((0, 'Abstains; no image ID.'), (1, 'Exact reference image ID.'))
FULL['qa_0025'] = ((.5, 'Six core items; omits latte coffee.'), (.5, 'Six core items; latte mentioned only as explanation for cups, not explicitly included as an item.'))

def describe(rows):
    result = {}
    for mode in MODES:
        rr = [r for r in rows if r['allocation'] == mode]
        v = [r['score'] for r in rr]
        result[mode] = dict(n=len(v), correct=v.count(1), partial=v.count(.5), wrong=v.count(0), utility=sum(v)/len(v), seconds=sum(r['seconds'] for r in rr), prompt_tokens=sum(r['prompt_tokens'] for r in rr), generated_tokens=sum(r['generated_tokens'] for r in rr))
    u = {m: result[m]['utility'] for m in MODES}
    result['visual_recent'] = u['R:LLL']-u['R:DDD']
    result['visual_full'] = u['F:LLL']-u['F:DDD']
    result['text_no_image'] = u['F:DDD']-u['R:DDD']
    result['text_all_images'] = u['F:LLL']-u['R:LLL']
    result['interaction'] = result['visual_full']-result['visual_recent']
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-zip',type=Path,required=True)
    p.add_argument('--screen-zip',type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/visual_scope_audit/train/endpoint_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); cases,config=joint.prepare(a); expected={c['case_id']:c for c in cases}; assert len(expected)==72
    rows=[]
    with zipfile.ZipFile(a.full_zip) as z, zipfile.ZipFile(a.screen_zip) as old:
        assert z.testzip() is None and old.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        get=lambda n:z.read(ROOT+n)
        cfg=json.loads(get('config.json')); assert cfg==dict(config,simulation=False,url=cfg['url'])
        assert get('config.json')==old.read(ROOT+'config.json')
        for n in old.namelist():
            if n.endswith('.json') or n.endswith('.csv'):
                assert z.read(n)==old.read(n),n
        summary=json.loads(get('full/summary.json')); assert summary['stage']=='full' and summary['simulation'] is False and summary['cases']==72
        pred=list(csv.DictReader(io.StringIO(get('full/predictions.csv').decode())))
        review=list(csv.DictReader(io.StringIO(get('full/review_blind.csv').decode())))
        byid={r['case_id']:r for r in pred}; assert len(pred)==len(review)==len(byid)==72
        assert set(byid)==set(expected)=={r['review_id'] for r in review}
        assert {Path(n).stem for n in z.namelist() if n.startswith(ROOT+'cache/') and n.endswith('.json')}==set(expected)
        assert not any(n.startswith(ROOT+'failed/') and n.endswith('.json') for n in z.namelist())
        for r in review:
            c=expected[r['review_id']]; pp=byid[r['review_id']]; cache=json.loads(get('cache/'+r['review_id']+'.json')); raw=cache['raw_response']
            assert cache['meta']==joint.meta(c)
            for k,v in cache['meta'].items():
                assert (json.loads(pp[k])==v if k=='image_hashes' else pp[k]==str(v)),k
            assert cache['answer']==base.validate_response(raw)==pp['answer']==r['candidate_answer'] and raw['done'] is True
            for k in ('episode_id','query_id','point','question','reference_answer','history_full'): assert r[k]==c[k],k
            assert math.isclose(float(pp['seconds']),cache['seconds'])
            assert int(pp['prompt_tokens'])==raw['prompt_eval_count'] and int(pp['generated_tokens'])==raw['eval_count']
            mode=c['allocation']; q=r['query_id'].split('::')[-1]; idx=MODES.index(mode)
            s,n=(screen.LABELS[q][idx] if idx<2 else FULL[q][idx-2])
            if r['point']=='VS': assert s==int(r['candidate_answer'].strip()==r['reference_answer'].strip())
            r['score']=s;r['notes']=n
            rows.append(dict(episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],allocation=mode,score=s,case_id=c['case_id'],memory_bytes=c['memory_bytes'],seconds=float(pp['seconds']),prompt_tokens=int(pp['prompt_tokens']),generated_tokens=int(pp['generated_tokens'])))
        assert math.isclose(sum(r['seconds'] for r in rows),summary['seconds'])
    groups={'all':rows,'text':[r for r in rows if r['point']!='VS'],'visual_id':[r for r in rows if r['point']=='VS']}
    groups.update({e:[r for r in rows if r['episode_id']==e] for e in sorted({r['episode_id'] for r in rows})})
    gs={k:describe(v) for k,v in groups.items()}
    ep=[k for k in gs if '::' in k]; pairs=[]; frontier=[]; efficiency=[]
    for q in sorted({r['query_id'] for r in rows}):
        rr=[next(r for r in rows if r['query_id']==q and r['allocation']==m) for m in MODES]; v=[r['score'] for r in rr]
        pairs.append(dict(episode_id=rr[0]['episode_id'],query_id=q,point=rr[0]['point'],recent_no_image=v[0],recent_all_images=v[1],full_no_image=v[2],full_all_images=v[3],visual_recent=v[1]-v[0],visual_full=v[3]-v[2],interaction=v[3]-v[2]-v[1]+v[0]))
    for e in ep:
        g=gs[e]; costs={m:{r['memory_bytes'] for r in groups[e] if r['allocation']==m} for m in MODES}; assert all(len(v)==1 for v in costs.values()); c={m:next(iter(v)) for m,v in costs.items()}; u={m:g[m]['utility'] for m in MODES}
        for m in MODES:
            dom=[n for n in MODES if c[n]<=c[m] and u[n]>=u[m] and (c[n]<c[m] or u[n]>u[m])]
            frontier.append(dict(episode_id=e,allocation=m,memory_bytes=c[m],utility=u[m],pareto=int(not dom),dominated_by=';'.join(dom)))
        efficiency.append(dict(episode_id=e,text_gain=g['text_no_image'],text_added_bytes=c['F:DDD']-c['R:DDD'],text_gain_per_KiB=g['text_no_image']*1024/(c['F:DDD']-c['R:DDD']),visual_recent_gain_per_KiB=g['visual_recent']*1024/(c['R:LLL']-c['R:DDD']),visual_full_gain_per_KiB=g['visual_full']*1024/(c['F:LLL']-c['F:DDD'])))
    # Sensitivity preserves all labels except explicitly identified boundaries.
    variants={ 'strict_hobby':lambda r:0 if r['query_id'].endswith('qa_0008') and r['allocation']=='R:LLL' else r['score'], 'strict_attribution':lambda r:0 if r['query_id'].endswith('qa_0025') and r['allocation']=='R:DDD' else r['score'], 'lenient_full_cafe':lambda r:1 if r['query_id'].endswith('qa_0025') and r['allocation']=='F:LLL' else r['score'] }
    sensitivity={k:describe([dict(r,score=f(r)) for r in rows]) for k,f in variants.items()}
    out=dict(source_sha256=base.sha(a.full_zip.read_bytes()),screen_sha256=base.sha(a.screen_zip.read_bytes()),model_digest=cfg['model_digest'],groups=gs,episode_macro={k:sum(gs[e][k] for e in ep)/len(ep) for k in ('visual_recent','visual_full','text_no_image','text_all_images','interaction')},episode_macro_utility={m:sum(gs[e][m]['utility'] for e in ep)/len(ep) for m in MODES},sensitivity=sensitivity,recorded_seconds=summary['seconds'],new_calls=summary['new_calls'],cached_calls=summary['cached_calls'],score_method='AI-assisted review; prior screen scores preserved; exact ID comparison for VS',limitations='Three development sessions, four endpoint allocations only; no independent human review; byte costs exclude fixed metadata and inference overhead.')
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('review_blind_scored',review),('allocation_scores',rows),('paired_query_scores',pairs),('pareto_frontier',frontier),('cost_efficiency',efficiency)]: screen.write_csv(a.output/(name+'.csv'),data)
    base.save(a.output/'audit_summary.json',out)
    for k,g in gs.items(): print(k, ' '.join(f'{m}={g[m]["utility"]:.6f}' for m in MODES),f'interaction={g["interaction"]:.6f}')
    print('Verified 72 cache records; unchanged original screen artifacts; wrote audit outputs.')

if __name__=='__main__':main()
