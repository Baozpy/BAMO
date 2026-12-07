#!/usr/bin/env python3
"""Freeze Step27 implementation and inventory a new public history source.
No inference, no image download, no gold question/answer extraction or display.
The JSON adapter necessarily parses records containing QA; only QA structural
metadata is used to exclude timestamped or media-bearing questions. No cohort
selection or reward authorization occurs here.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, re, tempfile
from pathlib import Path, PurePosixPath

REPO='Moritze-Chenyu/BeyondRecall'
PROTOCOL='bamo-step28-source-inventory-v1'
PINS={
'bamo/policies/budget_allocator.py':'82d0f4d93163f1ac3955d5a8ca20159bb4697ea6fd9c1b5eaea35585f165d39d',
'bamo/policies/utility_proposal.py':'c3a3ed6a63cfcff9242468778cf3481ff36ae4cce3130de86acb2bc2f0166871',
'bamo/policies/counterfactual_acquisition.py':'252e19b3faf7ed21af354e14aff8ce35ab3e201ff6f15f6a7619786ca30b99bb',
'bamo/policies/reference_certificate.py':'f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4',
'experiments/memgallery/h11/replay_h11_certificate_acquisition.py':'49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27',
'experiments/memgallery/h11/replay_h11c_coupled_acquisition.py':'33308b94408e5318d4e23749ad7f9a8cc09353227b27c4663086546b2ef2d203',
'experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py':'881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31',
'experiments/memgallery/step27/replay_step27b_allocator.py':'3807851df2bd58ce88387e6f1b02ddb4c6c83ddf7811bff08298225a9fb4cd25',
'experiments/memgallery/step27/replay_step27b_ablation.py':'4b95b56cb8a349ddac4cceca68bd6102c2bd4de625e61d85871d7b1cfeb336d3'}
MAN='4a1361b8a08f135a4e1f774f284d65ff00db00baca6ec5af5ff4b510bd57800b'
SUM='c0abddcc14586499c6f99121aa192660d9be390a35f769407677a91a6038a43f'
EXT={'.jpg','.jpeg','.png','.webp'}

def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_bytes())
def freeze(root):
    for path,h in PINS.items():check(digest(root/path)==h,'Pinned implementation mismatch: '+path)
    d=root/'results/memgallery/step27b_followup_v1/combined'
    check(digest(d/'manifest.json')==MAN and digest(d/'summary.json')==SUM,'Follow-up archive mismatch')
    man=read(d/'manifest.json');check(set(man)=={'acquisition_trace.csv','budget_decisions.csv','episode_auc.csv','macro_auc.csv','macro_checkpoints.csv','run_auc.csv','summary.json','trajectories.csv'},'Unexpected manifest')
    for f,h in man.items():check(digest(d/f)==h,'Archive hash mismatch: '+f)
    s=read(d/'summary.json');check(s['status']=='step27b_ablation_sensitivity_complete' and s['acquisition_runs']==480 and s['model_calls']==0,'Incomplete Step27')
    return dict(protocol=PROTOCOL,implementation_pins=PINS,step27b_manifest_sha256=MAN,step27b_summary_sha256=SUM,primary_rho=.5,model_calls_authorized=0,reward_calls_authorized=0,scope='Algorithm freeze only; no independent cohort locked.')

def media_paths(x):
    if x is None:return []
    check(isinstance(x,list) and all(isinstance(p,str) and p for p in x),'Invalid media metadata')
    for p in x:
        q=PurePosixPath(p);check(not q.is_absolute() and '..' not in q.parts and '\\' not in p,'Invalid media path')
    return x

def inspect(task,r):
    check(isinstance(r,dict) and type(r.get('id')) in (int,str),'Invalid trajectory ID')
    sessions=r.get('conversation');questions=r.get('questions')
    check(isinstance(sessions,list) and isinstance(questions,list) and len(questions)>0,'Invalid trajectory structure')
    hist=[];paths=[];turns=0;text_bytes=0
    for s in sessions:
        check(isinstance(s,dict) and isinstance(s.get('date'),str) and isinstance(s.get('turns'),list),'Invalid session')
        st=[]
        for t in s['turns']:
            check(isinstance(t,dict) and isinstance(t.get('person'),str) and isinstance(t.get('content'),str),'Invalid turn')
            media=media_paths(t.get('media')); paths.extend(media); turns+=1
            text_bytes+=len(t['content'].encode('utf-8'))
            st.append([t['person'],t['content'],media,t.get('timestamp')])
        hist.append([s['date'],st])
    # Do NOT access question/answer strings. Only evaluator structural eligibility.
    plain=0
    for q in questions:
        check(isinstance(q,dict),'Invalid question record')
        if q.get('timestamp') is None and not media_paths(q.get('media')):plain+=1
    images=[p for p in paths if PurePosixPath(p).suffix.lower() in EXT]
    other=len(paths)-len(images);n=len(set(images))
    reasons=[]
    if not 2<=n<=8:reasons.append('unique_image_count_outside_2_8')
    if other:reasons.append('non_image_media')
    if turns<12:reasons.append('fewer_than_12_turns')
    if len(images)>8:reasons.append('more_than_8_image_occurrences')
    if not plain:reasons.append('no_untimestamped_text_query')
    # These are screening bands, NOT token counts or a final context gate.
    return dict(task=task,trajectory_id=str(r['id']),history_sha256=sha(canonical(hist)),sessions=len(sessions),turns=turns,text_bytes=text_bytes,unique_images=n,image_occurrences=len(images),nonimage_occurrences=other,questions_count=len(questions),eligible_question_metadata_count=plain,structural_eligible=not reasons,reasons=reasons)

def aggregate(rows):
    check(len({(r['task'],r['trajectory_id']) for r in rows})==len(rows),'Duplicate trajectory key')
    counts=collections.Counter(r['history_sha256'] for r in rows)
    good=[r for r in rows if r['structural_eligible']]
    def band(cap):
        g=[r for r in good if r['text_bytes']<=cap]
        return dict(rows=len(g),distinct_history_hashes=len({r['history_sha256'] for r in g}),by_image_count=dict(sorted(collections.Counter(r['unique_images'] for r in g).items())))
    return dict(trajectories=len(rows),tasks=dict(collections.Counter(r['task'] for r in rows)),structural_eligible=len(good),distinct_eligible_histories=len({r['history_sha256'] for r in good}),duplicate_history_groups=sum(v>1 for v in counts.values()),exclusion_reasons=dict(collections.Counter(x for r in rows for x in r['reasons'])),text_byte_screening={str(b):band(b) for b in (8000,16000,24000,32000,64000)},eligible_by_image_count=dict(sorted(collections.Counter(r['unique_images'] for r in good).items())))

def selftest():
    class NoGold(dict):
        def __getitem__(self,k):
            check(k not in ('question','answer'),'Gold access');return super().__getitem__(k)
        def get(self,k,*args):
            check(k not in ('question','answer'),'Gold access');return super().get(k,*args)
    q=NoGold(question='PRIVATE_Q',answer='PRIVATE_A')
    r=dict(id=1,conversation=[dict(date='1',turns=[dict(person='A',content='text',media=['images/a.jpg','images/b.png'])]+[dict(person='B',content='text') for _ in range(11)])],questions=[q])
    a=inspect('test',r);check(a['structural_eligible'] and a['unique_images']==2 and a['text_bytes']==48,'Eligible record')
    check(b'PRIVATE_' not in canonical(a),'QA leaked')
    b=inspect('test',{**r,'id':2,'questions':[NoGold(timestamp='1')]});check(not b['structural_eligible'],'Timestamp gate')
    c=inspect('test',{**r,'id':3});d=aggregate([a,b,c]);check(d['structural_eligible']==2 and d['distinct_eligible_histories']==1,'Duplicate accounting')
    try:media_paths(['../bad.jpg']);raise AssertionError('Path escape accepted')
    except ValueError:pass
    print(json.dumps(dict(status='self_test_passed',synthetic_records=3,gold_field_access_guard=True,timestamp_gate=True,duplicate_accounting=True,path_validation=True,model_calls=0)))

def run(root,output,revision):
    lock=freeze(root);check(not output.exists(),'Output exists; preserve inventory')
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi();rev=api.dataset_info(REPO,revision=revision or 'main').sha
    check(isinstance(rev,str) and re.fullmatch('[0-9a-f]{40}',rev) is not None,'No immutable Hub revision')
    files=sorted(p for p in api.list_repo_files(REPO,repo_type='dataset',revision=rev) if re.fullmatch(r'benchmark/retrieval/[^/]+\.json',p))
    check(len(files)==4,'Unexpected retrieval task inventory; halt instead of broadening source')
    rows=[];pins={}
    for f in files:
        p=Path(hf_hub_download(REPO,f,repo_type='dataset',revision=rev));pins[f]=digest(p);data=read(p);check(isinstance(data,list),'Task must be an array')
        for r in data:rows.append(inspect(f,r))
        del data
        print(f, 'metadata extracted',flush=True)
    summary=dict(protocol=PROTOCOL,status='source_inventory_complete',repo=REPO,revision=rev,source_file_sha256=pins,**aggregate(rows),selection_locked=False,cohort_selected=0,model_calls=0,reward_calls_authorized=0,qa_text_fields_used=0,qa_structural_metadata_used=True,scope='History inventory only, not a context fit test. No native images downloaded; no content hash overlap audit or independent cohort claim. Source JSON contains QA but question and answer strings not extracted. No Mem-Gallery, H12 or Step26D data accessed.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        d=Path(tmp)/'inventory';d.mkdir();dump(d/'algorithm_lock.json',lock);dump(d/'source_inventory.json',rows);dump(d/'summary.json',summary);dump(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir())});d.rename(output)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','freeze-check','inventory']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--revision');a=ap.parse_args();root=a.root.resolve()
    if a.action=='self-test':selftest()
    elif a.action=='freeze-check':print(json.dumps(freeze(root),indent=2))
    else:run(root,root/'results/step28/source_inventory_v1',a.revision)
if __name__=='__main__':main()
