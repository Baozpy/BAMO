"""Reproduce the auxiliary paired screen audit; no model calls."""
import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import build_memgallery_joint_budget_pilot as joint
import build_memgallery_endpoint_pilot as base

# Scores assigned from the actual submitted answers, before aggregation.
# Order: R:DDD, R:LLL. These are auxiliary judgments, not human labels.
LABELS = {
 'qa_0007': ((0, 'Abstains; requested quotation absent.'),(0, 'Abstains; requested quotation absent.')),
 'qa_0008': ((0, 'Does not identify the three requested hobbies.'),(.5, 'Baking is correct; reading and hosting events are not the requested hobbies. Partial credit is debatable; strict sensitivity assigns zero.')),
 'qa_0009': ((1, 'Correct comparison of aligned books and evenly risen cake.'),(1, 'Correct comparison; additional image ID not required.')),
 'qa_0010': ((1, 'Correct lemon cookies.'),(1, 'Correct lemon cookies.')),
 'qa_0011': ((1, 'Correct reading and baking event.'),(1, 'Correct reading and baking event.')),
 'qa_0031': ((1, 'Correct Milan.'),(1, 'Correct Milan.')),
 'qa_0032': ((0, 'Abstains; no image ID.'),(1, 'Exact reference image ID.')),
 'qa_0033': ((0, 'Abstains; no street-fashion description.'),(0, 'Abstains; no street-fashion description.')),
 'qa_0034': ((0, 'Abstains; no fabric shop description.'),(0, 'Abstains; no fabric shop description.')),
 'qa_0035': ((1, 'Correct university.'),(1, 'Correct university.')),
 'qa_0036': ((0, 'Abstains; no image ID.'),(1, 'Exact reference image ID.')),
 'qa_0037': ((1, 'Exact reference image ID.'),(1, 'Exact reference image ID.')),
 'qa_0038': ((0, 'Abstains; missing metaphor.'),(0, 'Abstains; missing metaphor.')),
 'qa_0039': ((1, 'Correct Rome.'),(1, 'Correct Rome.')),
 'qa_0025': ((.5, 'Lists several correct item categories despite abstaining on attribution; misses latte and shelf and lacks specificity.'),(.5, 'Correct latte and several item categories; missing oak-colored floating shelf, other details incomplete.')),
 'qa_0026': ((0, 'Abstains; no image ID.'),(1, 'Exact reference image ID.')),
 'qa_0027': ((0, 'Abstains; no image ID.'),(1, 'Exact reference image ID.')),
 'qa_0028': ((1, 'Exact reference image ID.'),(1, 'Exact reference image ID.')),
}
MODES=('R:DDD','R:LLL')
ROOT='results/memgallery/joint_budget_pilot/'

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def stats(rows):
    out={}
    for mode in MODES:
        rs=[r for r in rows if r['allocation']==mode]; v=[r['score'] for r in rs]
        out[mode]=dict(n=len(v),full=v.count(1),partial=v.count(.5),wrong=v.count(0),utility=sum(v)/len(v),seconds=sum(r['seconds'] for r in rs),prompt_tokens=sum(r['prompt_tokens'] for r in rs),generated_tokens=sum(r['generated_tokens'] for r in rs))
    out['delta']=out[MODES[1]]['utility']-out[MODES[0]]['utility']
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screen-zip',type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/visual_scope_audit/train/endpoint_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); cases, config=joint.prepare(a)
    expected={c['case_id']:c for c in cases if c['allocation'] in MODES}; assert len(expected)==36
    with zipfile.ZipFile(a.screen_zip) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        get=lambda n:z.read(ROOT+n)
        cfg=json.loads(get('config.json')); assert cfg==dict(config,simulation=False,url=cfg['url'])
        summary=json.loads(get('screen/summary.json')); assert summary['stage']=='screen' and summary['simulation'] is False and summary['cases']==36
        pred=list(csv.DictReader(io.StringIO(get('screen/predictions.csv').decode())))
        review=list(csv.DictReader(io.StringIO(get('screen/review_blind.csv').decode())))
        byid={r['case_id']:r for r in pred}; assert len(pred)==len(review)==len(byid)==36
        assert set(byid)==set(expected)=={r['review_id'] for r in review}
        assert {Path(n).stem for n in z.namelist() if n.startswith(ROOT+'cache/') and n.endswith('.json')}==set(expected)
        assert not any(n.startswith(ROOT+'failed/') and n.endswith('.json') for n in z.namelist())
        rows=[]
        for r in review:
            c=expected[r['review_id']]; pp=byid[r['review_id']]; cache=json.loads(get('cache/'+r['review_id']+'.json')); raw=cache['raw_response']
            assert cache['meta']==joint.meta(c)
            for k,v in cache['meta'].items():
                assert (json.loads(pp[k])==v if k=='image_hashes' else pp[k]==str(v)),k
            assert cache['answer']==base.validate_response(raw)==pp['answer']==r['candidate_answer'] and raw['done'] is True
            for k in ('episode_id','query_id','point','question','reference_answer','history_full'): assert r[k]==c[k],k
            assert math.isclose(float(pp['seconds']),cache['seconds'])
            assert int(pp['prompt_tokens'])==raw['prompt_eval_count'] and int(pp['generated_tokens'])==raw['eval_count']
            mode=c['allocation']; s,n=LABELS[r['query_id'].split('::')[-1]][MODES.index(mode)]
            if r['point']=='VS': assert s==int(r['candidate_answer'].strip()==r['reference_answer'].strip())
            r['score']=s;r['notes']=n
            rows.append(dict(episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],allocation=mode,score=s,case_id=c['case_id'],memory_bytes=c['memory_bytes'],seconds=float(pp['seconds']),prompt_tokens=int(pp['prompt_tokens']),generated_tokens=int(pp['generated_tokens'])))
        assert math.isclose(sum(r['seconds'] for r in rows),summary['seconds'])
    groups={'all':rows,'text':[r for r in rows if r['point']!='VS'],'visual_id':[r for r in rows if r['point']=='VS']}
    groups.update({e:[r for r in rows if r['episode_id']==e] for e in sorted({r['episode_id'] for r in rows})})
    gs={k:stats(v) for k,v in groups.items()}; ep=[gs[k] for k in gs if '::' in k]
    pairs=[]
    for q in sorted({r['query_id'] for r in rows}):
        d,l=[next(r for r in rows if r['query_id']==q and r['allocation']==m) for m in MODES]
        pairs.append(dict(episode_id=d['episode_id'],query_id=q,point=d['point'],score_no_image=d['score'],score_all_images=l['score'],delta=l['score']-d['score'],bytes_no_image=d['memory_bytes'],bytes_all_images=l['memory_bytes'],added_bytes=l['memory_bytes']-d['memory_bytes']))
    strict=[dict(r,score=0) if r['query_id'].endswith('qa_0008') else r.copy() for r in rows]
    # Alternative conservative reading of explicit attribution abstention in qa_0025.
    abstain=[dict(r,score=0) if r['query_id'].endswith('qa_0025') and r['allocation']==MODES[0] else r.copy() for r in rows]
    out=dict(source_sha256=base.sha(a.screen_zip.read_bytes()),model_digest=cfg['model_digest'],protocol=cfg['protocol'],groups=gs,episode_macro={m:sum(e[m]['utility'] for e in ep)/len(ep) for m in MODES},paired_changes=dict(improved=sum(r['delta']>0 for r in pairs),tie=sum(r['delta']==0 for r in pairs),worse=sum(r['delta']<0 for r in pairs)),sensitivity=dict(strict_hobby=stats(strict),strict_attribution=stats(abstain)),recorded_seconds=summary['seconds'],score_method='AI-assisted paired review, not independent human scoring; exact ID comparison for VS',limitations='Three development sessions; fixed recent-half text; no full-text endpoint observations; image ID retrieval does not establish general multimodal reasoning or cost-optimal allocation.')
    a.output.mkdir(parents=True,exist_ok=True)
    write_csv(a.output/'review_blind_scored.csv',review);write_csv(a.output/'paired_query_scores.csv',pairs);write_csv(a.output/'allocation_scores.csv',rows)
    base.save(a.output/'audit_summary.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__': main()
