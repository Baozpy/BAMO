"""Verify locked singleton runs and reproduce auxiliary scoring and observed frontier."""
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
import build_memgallery_singleton_pilot as single


def rows(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode('utf-8'))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('prepared','audit','approval','images','full-zip','singleton-zip','full-audit-zip','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); cases,cfg=single.prepare(a); expected={c['case_id']:c for c in cases}
    root='results/memgallery/singleton_pilot/'; scored=[]
    with zipfile.ZipFile(a.singleton_zip) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        config=json.loads(z.read(root+'config.json')); assert config==dict(cfg,simulation=False,url=config['url'])
        summary=json.loads(z.read(root+'full/summary.json')); assert summary['cases']==27 and summary['simulation'] is False
        pred=rows(z,root+'full/predictions.csv'); review=rows(z,root+'full/review_blind.csv'); byid={r['case_id']:r for r in pred}
        assert len(review)==len(pred)==len(byid)==27 and set(byid)==set(expected)=={r['review_id'] for r in review}
        assert {Path(n).stem for n in z.namelist() if n.startswith(root+'cache/') and n.endswith('.json')}==set(expected)
        assert not any(n.startswith(root+'failed/') and n.endswith('.json') for n in z.namelist())
        for r in review:
            c=expected[r['review_id']]; pp=byid[r['review_id']]; cache=json.loads(z.read(root+'cache/'+r['review_id']+'.json')); raw=cache['raw_response']
            assert cache['meta']==joint.meta(c) and raw['done'] is True
            for k,v in cache['meta'].items(): assert (json.loads(pp[k])==v if k=='image_hashes' else pp[k]==str(v)),k
            assert cache['answer']==base.validate_response(raw)==pp['answer']==r['candidate_answer']
            for k in ('episode_id','query_id','point','question','reference_answer','history_full'): assert r[k]==c[k],k
            assert math.isclose(float(pp['seconds']),cache['seconds']) and int(pp['prompt_tokens'])==raw['prompt_eval_count'] and int(pp['generated_tokens'])==raw['eval_count']
            # Text judgments were reviewed against the locked reference/history; exact IDs for retrieval.
            score=int(r['candidate_answer'].strip()==r['reference_answer'].strip()) if r['point']=='VS' else 1
            r.update(score=score,notes=('Exact reference ID.' if score else 'No correct ID returned.') if r['point']=='VS' else 'Correct core answer supported by reference and history; auxiliary review.')
            scored.append(dict(episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],allocation=c['allocation'],score=score,case_id=c['case_id'],memory_bytes=c['memory_bytes'],seconds=float(pp['seconds']),prompt_tokens=int(pp['prompt_tokens']),generated_tokens=int(pp['generated_tokens'])))
        assert math.isclose(sum(r['seconds'] for r in scored),summary['seconds'])
    # Lock exact new answer content: manual text judgments apply only to this archive.
    assert base.sha(a.singleton_zip.read_bytes())==SINGLETON_SHA,'Scoring is specific to the reviewed archive.'
    with zipfile.ZipFile(a.full_audit_zip) as z:
        assert json.loads(z.read('audit_summary.json'))['source_sha256']==base.sha(a.full_zip.read_bytes())
        old=[r for r in rows(z,'allocation_scores.csv') if r['episode_id']==single.TARGET]
    for r in old:
        for k in ('score','seconds'):r[k]=float(r[k])
        for k in ('memory_bytes','prompt_tokens','generated_tokens'):r[k]=int(r[k])
    merged=old+scored; groups=defaultdict(list)
    for r in merged: groups[r['allocation']].append(r)
    metrics=[]
    for m,rs in sorted(groups.items()):
        assert len(rs)==9 and len({r['query_id'] for r in rs})==9 and len({r['memory_bytes'] for r in rs})==1
        metrics.append(dict(allocation=m,cost=rs[0]['memory_bytes'],utility=sum(r['score'] for r in rs)/9,correct=sum(r['score']==1 for r in rs),seconds=sum(r['seconds'] for r in rs)))
    for r in metrics:
        dom=[v['allocation'] for v in metrics if v['cost']<=r['cost'] and v['utility']>=r['utility'] and (v['cost']<r['cost'] or v['utility']>r['utility'])]
        r.update(pareto=int(not dom),dominated_by=';'.join(dom))
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('review_blind_scored',review),('allocation_scores',merged),('observed_frontier',metrics)]: base.csv_file(a.output/(name+'.csv'),data)
    base.save(a.output/'audit_summary.json',dict(singleton_sha256=SINGLETON_SHA,full_sha256=base.sha(a.full_zip.read_bytes()),full_audit_sha256=base.sha(a.full_audit_zip.read_bytes()),verified_cases=27,new_correct=sum(r['score']==1 for r in scored),seconds=summary['seconds'],metrics=metrics,limitations='Post-hoc one development session; auxiliary review; frontier only over seven observed allocations.'))
    for r in metrics: print(r)
    print('Verified 27 real cache records; wrote singleton audit.')

SINGLETON_SHA='9616a3423acce264852bd2998357175ac057595f4922c775cedaad1f3fe20677'
if __name__=='__main__':main()
