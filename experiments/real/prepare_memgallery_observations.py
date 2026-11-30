#!/usr/bin/env python3
"""Prepare session-scoped Mem-Gallery development data without model calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
from collections import Counter
import audit_memgallery_eligibility as audit


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+'\n', encoding='utf-8')


def write_csv(p, rows):
    check(bool(rows), f'Empty output: {p.name}')
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def load_lock(root):
    lock = json.loads((root/'scenario_split.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    check(lock['hashes']==summary['input_hashes'] and lock['revision']==summary['revision'], 'Split and summary differ')
    with (root/'session_inventory.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    keys = [(r['scenario'], r['session_id']) for r in rows]
    check(len(keys)==len(set(keys)), 'Duplicate sessions in inventory')
    check(all(lock['membership'].get(r['scenario'])==r['split'] for r in rows), 'Split membership mismatch')
    check(len(rows)==summary['counts']['sessions'], 'Session inventory count mismatch')
    for split in ('train','validation','test'):
        c = [r for r in rows if r['split']==split and r['candidate']=='1']
        check(len(c)==summary['by_split'][split]['candidate_sessions'], 'Candidate count mismatch')
        check(sum(int(r['scoped_qa']) for r in c)==summary['by_split'][split]['candidate_queries'], 'Candidate query count mismatch')
    return lock, rows


def eligible(rows, split):
    selected = []
    for r in rows:
        valid = 3<=int(r['images'])<=5 and int(r['scoped_no_query_image'])>=4
        check(valid==(r['candidate_text_query_only']=='1'), 'Candidate flag mismatch')
        if valid and r['split']==split:
            selected.append(r)
    return selected


def plan(rows):
    result={}
    for split in ('train','validation','test'):
        c=eligible(rows,split)
        result[split]=dict(sessions=len(c), scenarios=len({r['scenario'] for r in c}), queries=sum(int(r['scoped_no_query_image']) for r in c),
                           image_histogram=dict(Counter(r['images'] for r in c)), exhaustive_calls=sum(2**(int(r['images'])+1)*int(r['scoped_no_query_image']) for r in c))
    # Small, distinct-scenario pilot based only on history size and image count.
    pilot=[]; seen=set()
    for r in sorted(eligible(rows,'train'), key=lambda r:(int(r['text_bytes']),r['scenario'],r['session_id'])):
        if r['images']=='3' and r['scenario'] not in seen:
            pilot.append(dict(scenario=r['scenario'],session_id=r['session_id'],images=3,queries=int(r['scoped_no_query_image']),text_bytes=int(r['text_bytes'])))
            seen.add(r['scenario'])
            if len(pilot)==3: break
    return result,pilot


def image_path(p):
    """Normalize dataset-relative image paths without allowing traversal."""
    check(isinstance(p, str) and p and p == p.strip(), 'Invalid image path')
    check(not any(c in p for c in ('\\', ':', '%', '?', '#')) and
          not any(ord(c) < 32 or ord(c) == 127 for c in p),
          f'Unsafe image path: {p!r}')
    # Dialogue files live in data/dialog; ../image is the documented sibling.
    if p.startswith('../image/'):
        suffix = p[len('../image/'):]
    elif p.startswith('data/image/'):
        suffix = p[len('data/image/'):]
    else:
        raise ValueError(f'Unsupported image path prefix: {p}')
    parts = suffix.split('/')
    check(len(parts) >= 2 and all(part and part not in ('.', '..') for part in parts),
          f'Unsafe image path: {p}')
    x = PurePosixPath('data', 'image', *parts)
    return x.as_posix()


def get_text(q, key, name):
    v=q.get(key)
    check(isinstance(v,str) and v.strip(), f'Missing/non-text {name} field {key!r}; available keys: {sorted(q)}. Set --{name}-key explicitly after inspecting schema.')
    return v


def build(root, audit_dir, out, split, qkey='question', akey='answer'):
    lock, rows=load_lock(audit_dir)
    files=sorted(root.glob('*.json'))
    check({p.name for p in files}==set(lock['hashes']), 'Source file set changed')
    for p in files: check(sha(p)==lock['hashes'][p.name], f'Source hash mismatch: {p.name}')
    chosen=eligible(rows,split)
    check(bool(chosen),'No eligible sessions')
    targets={(r['scenario'],r['session_id']):r for r in chosen}
    observations=[]; queries=[]; review=[]; images=[]
    for p in files:
        if lock['membership'][p.stem]!=split: continue
        # Reproduce structural inventory against source before opening QA text.
        actual, _, _=audit.audit_file(p)
        actual={r['session_id']:r for r in actual}
        doc=json.loads(p.read_text(encoding='utf-8'))
        for s in doc['multi_session_dialogues']:
            sid=s['session_id']; key=(p.stem,sid)
            if key not in targets: continue
            inv=targets[key]
            for f in ('images','rounds','text_bytes','answer_bytes','scoped_no_query_image','candidate_text_query_only'):
                check(str(actual[sid][f])==inv[f],f'Inventory mismatch {key} {f}')
            eid=f'{p.stem}::{sid}'
            hist=[]; mem={}; local_rounds=set()
            for r in s['dialogues']:
                rid=r['round']; local_rounds.add(rid)
                ids=r.get('image_id',[]); paths=r.get('input_image',[])
                check(len(ids)==len(paths),f'Image mapping mismatch {eid} {rid}')
                for iid, path in zip(ids,paths):
                    path=image_path(path)
                    if iid not in mem:
                        mem[iid]=dict(image_id=iid,path=path,first_round=rid,rounds=[])
                    check(mem[iid]['path']==path,'Inconsistent image path')
                    mem[iid]['rounds'].append(rid)
                hist.append(dict(round=rid,user=r['user'],assistant=r['assistant'],image_ids=ids))
            observations.append(dict(episode_id=eid,scenario=p.stem,session_id=sid,history=hist,memories=list(mem.values())))
            for v in mem.values(): images.append(dict(episode_id=eid,image_id=v['image_id'],source_path=v['path']))
            n=0
            for i,q in enumerate(doc['human-annotated QAs']):
                if q['session_id']!=[sid] or not q['clue'] or not set(q['clue']).issubset(local_rounds) or q['point'] in {'AR','KR','CD'} or q.get('question_image'):
                    continue
                question=get_text(q,qkey,'question'); answer=get_text(q,akey,'answer')
                qid=f'{p.stem}::qa_{i:04d}'
                queries.append(dict(episode_id=eid,query_id=qid,question=question,reference_answer=answer,point=q['point'],clue_rounds=q['clue']))
                evidence=[r for r in hist if r['round'] in q['clue']]
                review.append(dict(episode_id=eid,query_id=qid,point=q['point'],question=question,reference_answer=answer,
                                   clue_rounds=json.dumps(q['clue']),evidence_history=json.dumps(evidence,ensure_ascii=False),
                                   session_history=json.dumps(hist,ensure_ascii=False),scope_status='',review_notes=''))
                n+=1
            check(n==int(inv['scoped_no_query_image']),f'Query count mismatch {eid}')
    check(len(observations)==len(chosen),'Observation count mismatch')
    check(len(queries)==len({q['query_id'] for q in queries}),'Duplicate query IDs')
    # Split-specific immutable output. Do not silently overwrite reviews or results.
    out=out/split
    config=dict(revision=lock['revision'],split=split,split_sha256=sha(audit_dir/'scenario_split.json'),inventory_sha256=sha(audit_dir/'session_inventory.csv'),source_hashes=lock['hashes'],question_key=qkey,answer_key=akey,image_path_convention='repository-relative data/image/...; exact ../image/ prefix normalized',script_sha256=sha(Path(__file__)),audit_script_sha256=sha(Path(audit.__file__)),scope='structural candidates only; no query images; no inference; no semantic scope approval')
    check(not out.exists() or not any(out.iterdir()),f'Output already exists: {out}; preserve existing review or use a new --output')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'observations.json',observations)
    write_json(out/'evaluation_queries.json',queries)
    write_csv(out/'scope_review.csv',review)
    write_csv(out/'image_manifest.csv',images)
    stats,pilot=plan(rows)
    write_json(out/'config.json',config)
    write_json(out/'summary.json',dict(split=split,observations=len(observations),queries=len(queries),image_references=len(images),unique_image_paths=len({v['source_path'] for v in images}),structural_plan=stats[split],pilot_candidates=pilot if split=='train' else [],output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    print(f'PREPARED | {split} | observations={len(observations)} queries={len(queries)} image_references={len(images)}')
    print(f'Saved: {out}; scope review pending; no image download or model calls')


def self_test():
    source = '../image/Architecture_Art_Culture_Exhibition_Technology/D2_IMG_001.jpg'
    expected = 'data/image/Architecture_Art_Culture_Exhibition_Technology/D2_IMG_001.jpg'
    assert image_path(source) == expected
    assert image_path(expected) == expected
    for invalid in ('../../image/s/x.jpg', '../image/../secret.jpg',
                    '../image/s/../../secret.jpg', '../image//x.jpg',
                    '../image/s/./x.jpg', '/data/image/s/x.jpg',
                    'https://example.com/x.jpg', '../image/s/%2e%2e/x.jpg',
                    '../image/s/\\x.jpg', '../image/s/x.jpg\n', 'a.jpg',
                    '../image/s/', '../image/s/x.jpg?download=1'):
        try:
            image_path(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Unsafe path accepted: {invalid!r}')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'dialog'; root.mkdir(); ad=Path(tmp)/'audit'; out=Path(tmp)/'prepared'
        for i in range(4):
            doc={'multi_session_dialogues':[{'session_id':'D1','dialogues':[{'round':'D1:1','user':'history','assistant':'reply','image_id':['a','b','c'],'input_image':[f'../image/s{i}/a.jpg',f'../image/s{i}/b.jpg',f'../image/s{i}/c.jpg']}]}], 'human-annotated QAs':[{'point':'VS','session_id':['D1'],'clue':['D1:1'],'question':f'query {j}','answer':'SECRET'} for j in range(4)]+[{'point':'VS','session_id':['D1'],'clue':['D1:1'],'question':'image query','answer':'SECRET','question_image':['x.jpg']}]}
            write_json(root/f's{i}.json',doc)
        audit.run(root,ad,revision='fixture',expected=4)
        build(root,ad,out,'train')
        obs=(out/'train'/'observations.json').read_text(); q=json.loads((out/'train'/'evaluation_queries.json').read_text())
        assert 'SECRET' not in obs and 'query 0' not in obs and len(q)==8 and not (out/'test').exists()
        assert all(m['path'].startswith('data/image/') for o in json.loads(obs) for m in o['memories'])
        with (out/'train'/'image_manifest.csv').open() as f:
            assert all(r['source_path'].startswith('data/image/') for r in csv.DictReader(f))
        try: build(root,ad,out,'train')
        except ValueError as e: assert 'Output already exists' in str(e)
        else: raise AssertionError('Overwrite allowed')
        (root/'s0.json').write_text('{}')
        try: build(root,ad,Path(tmp)/'bad','train')
        except ValueError as e: assert 'hash mismatch' in str(e)
        else: raise AssertionError('Hash mismatch accepted')
    print('Self-test passed: image path normalization, traversal rejection, source lock, inventory, split isolation, query isolation, no overwrite.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/memgallery'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/structural_audit'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/prepared'))
    p.add_argument('--split',choices=['train','validation','test'],default='train')
    p.add_argument('--question-key',default='question'); p.add_argument('--answer-key',default='answer')
    p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if a.plan:
        _, rows=load_lock(a.audit); stats,pilot=plan(rows)
        print(json.dumps(dict(by_split=stats,train_pilot=pilot),indent=2)); return
    build(a.data/'data'/'dialog',a.audit,a.output,a.split,a.question_key,a.answer_key)


if __name__=='__main__': main()
