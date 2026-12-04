#!/usr/bin/env python3
"""H11d.3b: verify evidence-only annotations and lock the first reviewed slot.
No inference or reward authorization. Single-model self-review is exploratory.
"""
from __future__ import annotations
import argparse, collections, hashlib, io, json, re, tempfile, zipfile
from pathlib import Path, PurePosixPath
from PIL import Image

BASE=Path('results/memgallery')
POOL=BASE/'h11d_real_scale_pilot_v1'
OUT=BASE/'h11d_real_scale_evidence_lock_v1'
PACKET_SHA='a85d47c7ef840ab64978959e68350eb20195b781074db7fcea3b045e43de77c5'
SUMMARY_SHA='7e0f299e24c83f3d54e30d6eeba977aaed60547331e86db11093d89405c7bb36'
ANNOTATION_PROTOCOL='bamo-h11d-evidence-annotation-v1'
PROTOCOL='bamo-h11d-real-scale-evidence-lock-v1'
EPISODES={'h11dep03':3,'h11dep05':5,'h11dep07':7}
FIELDS={'annotation_id','slot','status','visible_fact','evidence_location','question','reference_answer','scoring_key'}
CHECKS={'visible_grounding','reference_correct','standalone','unambiguous','scoring_complete','no_answer_leakage','distinct_within_image'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def load(p,expected=None):
    raw=Path(p).read_bytes();require(expected is None or sha(raw)==expected,f'Hash mismatch: {p}');return json.loads(raw)
def save(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def path_in(root,rel):
    pp=PurePosixPath(rel);require(not pp.is_absolute() and '..' not in pp.parts and '\\' not in rel,'Invalid relative path')
    p=(root/rel).resolve();require(p.is_relative_to(root.resolve()),'Path escape');return p

def inspect_packet(packet,summary):
    s=load(summary,SUMMARY_SHA)
    require(s['protocol']=='bamo-h11d-real-scale-pilot-v1' and s['status']=='evidence_packet_ready','Unexpected pool summary')
    require(s['packet_sha256']==PACKET_SHA==digest(packet),'Packet hash mismatch')
    require(s['model_calls']==s['reward_calls_authorized']==s['target_qa_fields_used']==s['validation_test_dialogue_files_opened']==0,'Unexpected source calls or QA access')
    require(s['duplicate_original_hashes_within_pilot']==[] and {e['episode_alias']:e['images'] for e in s['episodes']}==EPISODES,'Source cohort mismatch')
    with zipfile.ZipFile(packet) as z:
        names=z.namelist();require(len(names)==len(set(names))==18,'Unexpected ZIP entries')
        idx=json.loads(z.read('image_index.json'));template=json.loads(z.read('annotation_template.json'))
        expected_ids=[f'{a}__i{i:03d}' for a,m in EPISODES.items() for i in range(1,m+1)]
        require([r['annotation_id'] for r in idx]==expected_ids,'Image order mismatch')
        require([r['sha256'] for r in idx]==[h for e in s['episodes'] for h in e['original_hashes']],'Original hash linkage mismatch')
        require(set(names)=={'image_index.json','annotation_template.json','instructions.txt'}|{r['asset'] for r in idx},'Unexpected packet contents')
        for r in idx:
            raw=z.read(r['asset']);require(sha(raw)==r['sha256'],'Image hash mismatch')
            with Image.open(io.BytesIO(raw)) as im:
                require(list(im.size)==r['dimensions'],'Image size mismatch');im.verify()
        require([(r['annotation_id'],r['slot']) for r in template]==[(a,i) for a in expected_ids for i in (1,2)],'Template mismatch')
        require(all(set(r)==FIELDS and r['status']=='' and r['question']=='' and r['scoring_key']==[] for r in template),'Unexpected template')
    return s,idx,template

def select(ann,idx,template):
    require(ann['protocol']==ANNOTATION_PROTOCOL and ann['packet_sha256']==PACKET_SHA and ann['pilot_summary_sha256']==SUMMARY_SHA,'Annotation provenance mismatch')
    require(type(ann['independent_review']) is bool and isinstance(ann['annotator'],str) and ann['annotator'].strip() and isinstance(ann['reviewer'],str) and ann['reviewer'].strip(),'Missing provenance')
    if ann['independent_review']:
        require(ann['annotator']!=ann['reviewer'],'Independent reviewer cannot be same annotator')
    expected=[(r['annotation_id'],r['slot']) for r in template]
    rows=ann['annotations'];reviews=ann['reviews'];require([(r['annotation_id'],r['slot']) for r in rows]==expected,'Annotation slots missing, duplicated or reordered')
    require([(r['annotation_id'],r['slot']) for r in reviews]==expected,'Review slots missing, duplicated or reordered')
    eligible=collections.defaultdict(list);counts=collections.Counter();verdicts=collections.Counter()
    for r,v in zip(rows,reviews):
        require(set(r)==FIELDS and type(r['slot']) is int,'Annotation schema mismatch')
        require(r['status'] in ('OK','ABSTAIN'),'Bad status')
        require(v['verdict'] in ('pass','reject','uncertain') and set(v['checks'])==CHECKS and all(type(x) is bool for x in v['checks'].values()) and isinstance(v['reason'],str) and v['reason'].strip(),'Review schema mismatch')
        verdicts[v['verdict']]+=1;counts[r['status']]+=1
        if r['status']=='ABSTAIN':
            require(v['verdict']!='pass' and all(r[k]=='' for k in ('visible_fact','evidence_location','question','reference_answer')) and r['scoring_key']==[],'Invalid abstention');continue
        require(all(isinstance(r[k],str) and r[k].strip() for k in ('visible_fact','evidence_location','question','reference_answer')),'Empty annotation')
        keys=r['scoring_key'];require(isinstance(keys,list) and 1<=len(keys)<=4 and all(isinstance(k,str) and k.strip() and k in r['reference_answer'] for k in keys) and len(set(k.casefold() for k in keys))==len(keys),'Scoring key not verbatim or duplicate')
        if v['verdict']=='pass':
            require(all(v['checks'].values()),'Pass with failed review check')
            for k in keys:
                require(not re.search(r'(?<!\w)'+re.escape(k.casefold())+r'(?!\w)',r['question'].casefold()),'Literal scoring-key clue in question')
            eligible[r['annotation_id']].append(r)
    out=[];coverage={a:0 for a in EPISODES};missing=[]
    for im in idx:
        aid=im['annotation_id'];a,iid=aid.split('__');candidates=eligible[aid]
        if len(candidates)>1:
            require(len({r['visible_fact'].casefold().strip() for r in candidates})==len(candidates) and len({r['question'].casefold().strip() for r in candidates})==len(candidates),'Exact duplicate within image')
        if not candidates: missing.append(aid);continue
        chosen=min(candidates,key=lambda r:r['slot']);coverage[a]+=1
        out.append(dict(probe_id=f'{aid}__p{chosen["slot"]:02d}',episode_alias=a,image_id=iid,role='support',annotation_id=aid,slot=chosen['slot'],original_sha256=im['sha256'],visible_fact=chosen['visible_fact'],evidence_location=chosen['evidence_location'],standalone_question=chosen['question'],question=f'For historical image {iid}, {chosen["question"][:1].lower()+chosen["question"][1:]}',reference_answer=chosen['reference_answer'],scoring_key=chosen['scoring_key']))
    complete=[a for a,m in EPISODES.items() if coverage[a]==m]
    allowed=[r for r in out if r['episode_alias'] in complete]
    stats=dict(annotation_slots=len(rows),annotation_statuses=dict(counts),review_verdicts=dict(verdicts),covered_images=len(out),missing_images=missing,coverage_by_episode=coverage,complete_episodes=complete,eligible_support_probes=len(allowed),selected_slots=dict(collections.Counter(str(r['slot']) for r in out)),future_max_common_calibration_cells=3*len(allowed),future_max_additional_method_calls=32*len(complete),future_max_unique_reward_calls=3*len(allowed)+32*len(complete),model_calls=0,reward_calls_authorized=0,context_certified=False,independent_review=ann['independent_review'])
    return out,allowed,stats

def verify_local_pool(pool,summary,idx):
    man=load(pool/'manifest.json')
    actual={p.relative_to(pool).as_posix():digest(p) for p in pool.rglob('*') if p.is_file() and p.relative_to(pool).as_posix()!='manifest.json'}
    require(man==actual,'Pool manifest mismatch')
    require(man['summary.json']==SUMMARY_SHA and man['evidence_annotation_packet.zip']==PACKET_SHA,'Pool summary or packet linkage mismatch')
    design=load(pool/'design_protocol.json');require(design['protocol']==summary['protocol'] and design['limits']==summary['limits'],'Design linkage mismatch')
    seen={}
    for a,m in EPISODES.items():
        hist=load(pool/a/'history.json');arms=load(pool/a/'allocations.json');bud=load(pool/a/'budgets.json');cal=load(pool/a/'calibration_states.json')
        require(hist['episode_alias']==a and len(hist['images'])==m and len(arms)==3**m,'Local pool dimensions mismatch')
        ids=[f'i{i:03d}' for i in range(1,m+1)];require([r['image_id'] for r in hist['images']]==ids,'Local image order mismatch')
        require(bud['nodes'][-1]['end']==len(arms) and sum(x['width'] for x in bud['nodes'])==bud['span'],'Local budget prefix mismatch')
        for j,r in enumerate(hist['images']):
            i=r['image_id'];require(cal[i]==['D'*m,'D'*j+'L'+'D'*(m-j-1),'D'*j+'M'+'D'*(m-j-1)],'Calibration states mismatch')
            require(digest(path_in(pool/a,r['asset']))==r['sha256'],'Local original mismatch');seen[a+'__'+i]=r['sha256']
    require(seen=={r['annotation_id']:r['sha256'] for r in idx},'Local originals do not match review packet')
    return digest(pool/'manifest.json')

def self_test(packet,summary,annotations):
    s,idx,t=inspect_packet(packet,summary);ann=load(annotations);_,allowed,st=select(ann,idx,t)
    require(len(allowed)==15 and st['future_max_unique_reward_calls']==141,'Actual evidence packet did not produce expected 15 support candidates')
    import copy
    bad=copy.deepcopy(ann);bad['reviews'][0]['verdict']='uncertain';_,a,_=select(bad,idx,t);require(a[0]['slot']==2,'Fixed-order fallback failure')
    bad['reviews'][1]['verdict']='reject';_,a,st=select(bad,idx,t);require(len(a)==12 and 'h11dep03' not in st['complete_episodes'] and st['future_max_unique_reward_calls']==100,'Episode gate failure')
    for change in (lambda x:x['annotations'].pop(),lambda x:x['annotations'][0].update(scoring_key=['NONVERBATIM']),lambda x:x['reviews'][0]['checks'].update(reference_correct=False)):
        bad=copy.deepcopy(ann);change(bad)
        try:select(bad,idx,t)
        except ValueError:pass
        else:raise AssertionError('Invalid data accepted')
    print('H11d.3b self-test passed: actual packet hashes, fixed slots, review checks, verbatim scoring keys, first-valid selection, missing-target episode exclusion, call accounting. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','audit','lock']);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--annotations',type=Path,default=Path.home()/'Downloads/h11d_evidence_annotations_v1.json');p.add_argument('--packet',type=Path);p.add_argument('--summary',type=Path);args=p.parse_args()
    root=args.root.resolve();pool=root/POOL;packet=args.packet or pool/'evidence_annotation_packet.zip';summary=args.summary or pool/'summary.json'
    if args.command=='self-test':self_test(packet,summary,args.annotations);return
    s,idx,t=inspect_packet(packet,summary);ann=load(args.annotations);selected,eligible,stats=select(ann,idx,t)
    result=dict(protocol=PROTOCOL,status='evidence_audit_complete' if args.command=='audit' else ('support_probes_locked' if len(stats['complete_episodes'])==len(EPISODES) else 'partial_coverage_locked'),packet_sha256=PACKET_SHA,pilot_summary_sha256=SUMMARY_SHA,annotation_sha256=digest(args.annotations),script_sha256=digest(Path(__file__)),annotator=ann['annotator'],reviewer=ann['reviewer'],labor_note=ann['labor_note'],annotation_review_labor_seconds=ann['annotation_review_labor_seconds'],scope='Evidence-first, original-train support-only pilot. Single-model self-review is exploratory, not independent human validation. No reward authorization, future-task or context certification.',target_qa_fields_used=0,validation_test_dialogue_files_opened=0,**stats)
    if args.command=='lock':
        require(packet.resolve()==(pool/'evidence_annotation_packet.zip').resolve() and summary.resolve()==(pool/'summary.json').resolve(),'Lock requires actual local pool paths')
        result['pool_manifest_sha256']=verify_local_pool(pool,s,idx)
        out=root/OUT;require(not out.exists(),'Output exists; preserve lock')
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/'lock';stage.mkdir();save(stage/'annotations_and_review.json',ann);save(stage/'all_selected_probes.json',selected);save(stage/'locked_support_probes.json',eligible);save(stage/'summary.json',result)
            save(stage/'manifest.json',{f.name:digest(f) for f in sorted(stage.iterdir())});stage.rename(out)
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
