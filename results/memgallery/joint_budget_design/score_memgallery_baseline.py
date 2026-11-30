"""Reproduce the auxiliary baseline audit from the locked archive."""
import csv, io, json, hashlib, math, zipfile, sys
from pathlib import Path
from collections import defaultdict, Counter

ROOT='results/memgallery/endpoint_pilot/'
# A task-level score, not an independent human label.
NOTES={
'qa_0007':(1,'Correct quotation.'),
'qa_0008':(1,'All three requested hobbies are present.'),
'qa_0009':(1,'Correct comparison and supporting historical context.'),
'qa_0010':(1,'Correct snack.'),
'qa_0011':(1,'Correct reading and baking event.'),
'qa_0031':(1,'Correct city.'),
'qa_0032':(0,'Abstains instead of returning the correct image ID. Reasonable under missing pixel evidence, but task score is zero.'),
'qa_0033':(1,'Both intention rather than extravagance and neutral tones with sharp silhouettes are present.'),
'qa_0034':(1,'Correct shop and fabric type.'),
'qa_0035':(1,'Correct university.'),
'qa_0036':(1,'Exact correct image ID.'),
'qa_0037':(1,'Exact correct image ID.'),
'qa_0038':(1,'Correct metaphor; additional context is consistent with the history.'),
'qa_0039':(1,'Correct destination.'),
'qa_0025':(.5,'Six of seven listed items are present, but latte coffee is omitted. Partial under the complete-list rubric.'),
'qa_0026':(1,'Exact correct image ID.'),
'qa_0027':(1,'Exact correct image ID.'),
'qa_0028':(1,'Exact correct image ID.'),
}

def main(src,out):
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(src) as z:
        assert z.testzip() is None
        get=lambda n:z.read(ROOT+n)
        cfg=json.loads(get('config.json')); summ=json.loads(get('baseline/summary.json'))
        pred=list(csv.DictReader(io.StringIO(get('baseline/predictions.csv').decode())))
        review=list(csv.DictReader(io.StringIO(get('baseline/review_blind.csv').decode())))
        assert cfg['simulation'] is False and summ['stage']=='baseline' and len(pred)==len(review)==18
        byid={r['case_id']:r for r in pred}; assert len(byid)==18
        assert {r['review_id'] for r in review}==set(byid)
        assert len([n for n in z.namelist() if n.startswith(ROOT+'cache/') and n.endswith('.json')])==18
        assert not any(n.startswith(ROOT+'failed/') and n.endswith('.json') for n in z.namelist())
        groups=defaultdict(list)
        for r in review:
            p=byid[r['review_id']]; c=json.loads(get('cache/'+r['review_id']+'.json')); raw=c['raw_response']
            assert p['allocation']=='0:DDD' and p['image_hashes']=='[]' and int(p['memory_bytes'])==0
            assert cfg['case_hashes'][p['case_id']]==p['prompt_sha256']==c['meta']['prompt_sha256']
            assert c['answer']==p['answer']==r['candidate_answer']==raw['message']['content'].strip()
            assert c['meta']['query_id']==r['query_id']==p['query_id'] and raw['done_reason']=='stop' and raw['done'] is True
            assert int(p['prompt_tokens'])==raw['prompt_eval_count'] and int(p['generated_tokens'])==raw['eval_count']
            assert int(p['prompt_tokens'])+int(p['generated_tokens'])<cfg['context']
            assert math.isclose(float(p['seconds']),c['seconds'])
            key=r['query_id'].split('::')[-1]; s,n=NOTES[key]; r['score']=s; r['notes']=n
            if r['point']=='VS': assert s==int(r['candidate_answer'].strip()==r['reference_answer'].strip())
            groups[r['episode_id']].append(s); groups['all'].append(s); groups['visual_id' if r['point']=='VS' else 'text'].append(s)
        assert math.isclose(sum(float(p['seconds']) for p in pred),summ['seconds'])
    with (out/'review_blind_scored.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    stats={k:dict(n=len(v),full=v.count(1),partial=v.count(.5),wrong=v.count(0),utility=sum(v)/len(v),headroom=1-sum(v)/len(v)) for k,v in groups.items()}
    ep=[v['utility'] for k,v in stats.items() if '::' in k]
    s=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),config=cfg['protocol'],model_digest=cfg['model_digest'],groups=stats,episode_macro_utility=sum(ep)/len(ep),recorded_seconds=summ['seconds'],prompt_tokens=sum(int(p['prompt_tokens']) for p in pred),generated_tokens=sum(int(p['generated_tokens']) for p in pred),score_method='AI-assisted review, single condition, not independent human annotation',decision='Stop expansion of fixed-user-history protocol for utility-learning pilot; preserve all cases and evaluate a separate joint text/visual budget protocol.')
    (out/'audit_summary.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
