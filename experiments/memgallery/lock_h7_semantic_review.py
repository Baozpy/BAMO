#!/usr/bin/env python3
"""Verify H7 raw generation and lock a completed, method-label-blinded semantic review.
No network, inference, target QA, or reward access. The external model-assisted judgments are not re-generated.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
from PIL import Image
import generate_history_probes_v2 as v2
import generate_history_probes_v3 as v3
import audit_history_probes as audit

PROTOCOL='bamo-h7-semantic-review-v1'
PREFIX='results/memgallery/history_evaluation_probes_v1'
REVIEW_SHA='4bb42f2dfee61305a6488bcdd9e6c44d55d865165478cb662a5586ffe63851d9'


def require(ok,msg):
    if not ok: raise ValueError(msg)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_bytes())
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def inventory(p): return {f.relative_to(p).as_posix():sha(f) for f in p.rglob('*') if f.is_file()}


def reconstruct(root,cohort_path,spec):
    s=load(root/'summary.json'); lock=load(root/'input_lock.json'); cohort=load(cohort_path)
    src=spec['sources']
    require(sha(cohort_path)==src['cohort_sha256']==s['cohort_sha256']==lock['cohort_sha256'],'Cohort mismatch')
    require(cohort['status']=='locked' and s['status']=='generation_finished_semantic_audit_pending' and s['reward_calls']==0,'Unexpected stage')
    require(sha(root/'summary.json')==src['generation_summary_sha256'] and sha(root/'input_lock.json')==src['input_lock_sha256'],'Generation lock mismatch')
    require(sha(Path(audit.__file__))==cohort['frozen_script_hashes']['audit_history_probes.py'],'Audit code mismatch')
    for base,files in [('input',lock['files']),*s['files'].items()]:
        require(inventory(root/base)==files,f'{base}: file inventory/hash mismatch')
    hist,cfg=v2.load_bundle(root/'input'); eps={e['episode_alias']:e for e in hist}
    require(cfg['observations_sha256']==cohort['output_hashes']['observations.json'] and len(eps)==6 and len(cohort['selected_episodes'])==6,'History lock mismatch')
    require(not load(root/'input'/'missing_images.json'),'Missing images')
    for ep,c in zip(hist,cohort['selected_episodes']):
        require(ep['episode_alias']==c['episode_alias'] and len(ep['rounds'])==c['rounds'] and len(ep['images'])==c['images'],'Episode inventory mismatch')
        v2.images_for(root/'input',ep)
        for im in ep['images']:
            with Image.open(root/'input'/im['asset']) as x: x.verify()
    allp=[]; allrows=[]
    for name,mod in [('v2',v2),('v3',v3)]:
        r=root/name; c=load(r/'config.json')
        require(c['script_sha256']==sha(Path(mod.__file__))==cohort['frozen_script_hashes'][f'generate_history_probes_{name}.py'],'Generator code mismatch')
        require(c['input_histories_sha256']==cfg['histories_sha256'] and c['episode_aliases']==list(eps),'Generator inputs mismatch')
        for k in ('model','model_digest','context','max_tokens','seed','temperature','think'):
            require(c[k]==cohort['policy']['probe_generation'][k],f'{name}: config {k}')
        rows=load(r/'call_ledger.json'); rebuilt=[]; errors=[]
        methods=v2.METHODS if name=='v2' else (v3.METHOD,)
        expected={(e,m) for e in eps for m in methods}
        require(len(rows)==len(expected) and {(x['episode_alias'],x['method']) for x in rows}==expected,'Ledger inventory mismatch')
        for row in rows:
            a=row['episode_alias']; m=row['method']; e=eps[a]; u,h=v2.catalog(e)
            require(load(r/'catalogs'/f'{a}.json')==u,'Catalog mismatch')
            key=f'{a}_{m}' if name=='v2' else a
            if name=='v2':
                prompt=v2.make_prompt(e,u,h,m,6); schema=v2.schema_for(e,u,m,6)
            else:
                plan=v3.candidates(e,u); p=r/'candidates'/f'{a}.json'
                require(load(p)==plan and sha(p)==row['candidate_sha256'],'Candidate mismatch')
                prompt=v3.prompt_for(h,plan); schema=v3.schema_for(plan)
            p=r/'prompts'/f'{key}.txt'; q=r/'schemas'/f'{key}.json'
            require(p.read_text()==prompt and load(q)==schema and sha(p)==row['prompt_sha256'] and sha(q)==row['schema_sha256'],'Prompt/schema mismatch')
            raw=load(r/'raw'/f'{key}.json')
            require(raw['done'] and raw['done_reason']!='length','Incomplete generation')
            require(row['prompt_tokens']==raw['prompt_eval_count'] and row['generated_tokens']==raw['eval_count'] and row['done_reason']==raw['done_reason'],'Token/stop mismatch')
            require(row['image_bytes']==sum(x['bytes'] for x in e['images']) and row['requested']==6,'Call manifest mismatch')
            obj=json.loads(raw['message']['content'])
            if name=='v2':
                ps,err=v2.validate_batch(obj,e,u,m,6)
                errors.extend(dict(episode_alias=a,method=m,**x) for x in err)
                require(row['status']==('structural_pass' if not err else 'partial' if ps else 'failed'),'V2 status mismatch')
            else:
                ps,err=v3.validate(obj,e,u,plan)
                errors.extend(dict(episode_alias=a,**x) for x in err)
                require(row['status']=='completed','V3 status mismatch')
            require(len(ps)==row['accepted'],'Accepted count mismatch'); rebuilt+=ps
        require(rebuilt==load(r/'probes.json'),'Raw reconstruction differs from accepted probes')
        require(errors==load(r/('validation_errors.json' if name=='v2' else 'slot_attempts.json')),'Error/attempt reconstruction mismatch')
        allp+=rebuilt; allrows+=rows
    require(len(allp)==s['structurally_accepted']==139 and len({p['probe_id'] for p in allp})==139,'Unexpected accepted inventory')
    require(len(allrows)==s['generator_calls']==24 and sum(x['requested'] for x in allrows)==s['requested_slots']==144,'Unexpected calls')
    records,mapping=audit.blind(allp)
    pid=audit.sha(audit.canonical(dict(records=records,mapping=mapping,criteria=audit.CRITERIA,sources=src)))
    require(pid==spec['packet_id'],'Review packet mismatch')
    return records,mapping,cohort,allrows


def status(j):
    return 'fail' if 'no' in j.values() else 'uncertain' if 'uncertain' in j.values() else 'pass'


def lock_review(records,mapping,cohort,ledger,spec,review_path,out):
    require(spec['protocol']==PROTOCOL and spec['completed'] is True and spec['criteria']==audit.CRITERIA,'Review contract mismatch')
    rec={p['review_id']:p for p in records}; mp={p['review_id']:p for p in mapping}; dec={p['review_id']:p for p in spec['rows']}
    require(len(rec)==len(mp)==len(dec)==len(spec['rows'])==139 and set(rec)==set(mp)==set(dec),'Review inventory mismatch')
    for x in dec.values():
        require(set(x['judgments'])==set(audit.CRITERIA) and all(j in audit.CHOICES for j in x['judgments'].values()) and x['notes'].strip(),'Invalid judgment')
    passed={k for k,x in dec.items() if status(x['judgments'])=='pass'}; dup=spec['duplicates']; rub=spec['rubrics']; kept=passed-set(dup)
    require(set(dup)|set(dup.values())<=passed and not set(dup)&set(dup.values()) and set(rub)==kept,'Dedup/rubric inventory mismatch')
    require(all(rec[k]['episode_alias']==rec[v]['episode_alias'] and v<k for k,v in dup.items()),'Dedup tie or episode mismatch')
    require(all(r['type'] in ('atomic','content') and set(r['rubric'])=={'criterion_1','criterion_2'} and all(isinstance(v,str) and v.strip() for v in r['rubric'].values()) for r in rub.values()),'Invalid two-criterion rubric')
    rows=[]; pools={}
    for p in records:
        k=p['review_id']; d=dec[k]; m=mp[k]; st=status(d['judgments'])
        rows.append(dict(review_id=k,episode_alias=p['episode_alias'],source_probe_id=m['probe_id'],method=m['method'],dependency=p['dependency'],question=p['question'],reference_answer=p['reference_answer'],semantic_status=st,duplicate_of=dup.get(k,''),retained=k in kept,**d['judgments'],notes=d['notes']))
    for e in cohort['selected_episodes']:
        a=e['episode_alias']; ids=sorted(k for k in kept if rec[k]['episode_alias']==a)
        pools[a]=dict(episode_id=e['episode_id'],scenario=e['scenario'],usable=len(ids)>=cohort['policy']['probe_generation']['min_unique_audited_probes'],probes=[dict(probe_id=f'Q{i:02d}',source_review_id=k,source_probe_id=mp[k]['probe_id'],method=mp[k]['method'],**{x:rec[k][x] for x in ('question','reference_answer','scoring_key','evidence','evidence_groups','dependency')},rubric_type=rub[k]['type'],rubric=rub[k]['rubric']) for i,k in enumerate(ids,1)])
    def counts(rs,requested=None):
        z=collections.Counter(r['semantic_status'] for r in rs); n=len(rs)
        return dict(requested=requested,accepted=n,passed=z['pass'],failed=z['fail'],uncertain=z['uncertain'],duplicate=sum(bool(r['duplicate_of']) for r in rs),retained=sum(r['retained'] for r in rs),accepted_pass_fraction=z['pass']/n if n else None,effective_yield=z['pass']/requested if requested else None)
    by_ep={a:dict(**counts([r for r in rows if r['episode_alias']==a],24),usable=p['usable']) for a,p in pools.items()}
    by_method={m:counts([r for r in rows if r['method']==m],36) for m in (*v2.METHODS,v3.METHOD)}
    by_dep={d:counts([r for r in rows if r['dependency']==d]) for d in ('SINGLETON','AND','OR')}
    require(not out.exists(),'Refusing to overwrite review output')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/'stage';p.mkdir()
        for name,obj in [('blinded_probes.json',records),('private_mapping.json',mapping),('locked_probes.json',pools)]:dump(p/name,obj)
        (p/'review_spec.json').write_bytes(review_path.read_bytes())
        with (p/'semantic_audit.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summary=dict(protocol=PROTOCOL,status='semantic_review_and_rubrics_locked',packet_id=spec['packet_id'],reviewer=spec['reviewer'],sources=spec['sources'],review_sha256=sha(review_path),script_sha256=sha(Path(__file__)),scope='single model-assisted reviewer, exploratory train cohort; no independent human adjudication; no rewards or target QA used',review_rule=spec['review_rule'],dedup_rule=spec['dedup_rule'],rubric_rule=spec['rubric_rule'],**counts(rows,144),structural_rejected=5,usable_episodes=sum(p['usable'] for p in pools.values()),episodes=by_ep,methods=by_method,dependencies=by_dep,criterion_no={k:sum(r[k]=='no' for r in rows) for k in audit.CRITERIA},criterion_uncertain={k:sum(r[k]=='uncertain' for r in rows) for k in audit.CRITERIA},rubric_types=dict(collections.Counter(r['type'] for r in rub.values())),generator_cost=dict(prompt_tokens=sum(r['prompt_tokens'] for r in ledger),generated_tokens=sum(r['generated_tokens'] for r in ledger),seconds=sum(r['seconds'] for r in ledger)),model_calls_this_stage=0,files=inventory(p))
        dump(p/'summary.json',summary);p.rename(out)
    print(json.dumps({k:summary[k] for k in ('status','requested','accepted','passed','failed','uncertain','duplicate','retained','usable_episodes','episodes','methods','dependencies','criterion_no','criterion_uncertain','rubric_types')},indent=2));print('Saved:',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--cohort',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2/summary.json'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/history_semantic_review_v1'))
    a=p.parse_args(); spec=load(a.review)
    require(sha(a.review)==REVIEW_SHA,'Review decisions differ from reviewed artifact')
    require(sha(a.archive)==spec['sources']['archive_sha256'],'Generation archive differs from reviewed source')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:
            names=[x.filename for x in z.infolist() if not x.is_dir()]
            require(len(names)==len(set(names)),'Duplicate ZIP members')
            for n in names:
                pp=PurePosixPath(n)
                require(not pp.is_absolute() and '..' not in pp.parts and n.startswith(PREFIX+'/'),'Unexpected ZIP member')
                dst=root/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(z.read(n))
        records,mapping,cohort,ledger=reconstruct(root/PREFIX,a.cohort,spec)
        lock_review(records,mapping,cohort,ledger,spec,a.review,a.output)


if __name__=='__main__':main()
