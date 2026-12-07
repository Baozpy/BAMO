#!/usr/bin/env python3
"""H12b.2b: role-free evidence review, then one randomized finite-cohort split.
No inference. No access to evaluation QA. The stored split is not a model input.
"""
from __future__ import annotations
import argparse, collections, copy, hashlib, io, json, re, secrets, tempfile, zipfile
from pathlib import Path, PurePosixPath
from PIL import Image

P='bamo-h12-decision-calibration-v1'
BASE=Path('results/memgallery'); POOL=BASE/'h12_decision_calibration_pool_v1'; OUT=BASE/'h12_decision_calibration_lock_v1'
PACKET='f4396d97dcf20454e61750dad486753448a8ea83d84a3dd2aae968a878f1ff91'
SUMMARY='e2452ff295df38d291e4a2bbfe60ba7c416fe8b98f003644df485e37bceacae5'
PREP='651f919f20a9dc7e41ef7c0df53e84288284868baa76cc8c9de25aaabdae5352'
ANNOTATION='a1ae72e1e4f95af7844aa989ad20055e3eccd791403122d0a55c877d48ffacd9'
FIELDS={'annotation_id','slot','status','visible_fact','evidence_location','question','reference_answer','scoring_key'}
CHECKS={'directly_visible','atomic','answer_supported','location_supported','nonoverlapping_pair'}

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def load(p,h=None):
    b=Path(p).read_bytes();req(h is None or sha(b)==h,f'Hash mismatch: {p}');return json.loads(b)
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def path_in(root,rel):
    pp=PurePosixPath(rel);req(not pp.is_absolute() and '..' not in pp.parts and '\\' not in rel,'Invalid relative path');p=(root/rel).resolve();req(p.is_relative_to(root.resolve()),'Path escape');return p

def inspect(packet,summary):
    s=load(summary,SUMMARY);req(s['protocol']==P and s['status']=='evidence_packet_ready' and s['script_sha256']==PREP,'Pool summary mismatch')
    req(s['packet_sha256']==PACKET==digest(packet),'Packet mismatch')
    req(all(s[k]==0 for k in ('model_calls','reward_calls_authorized','target_qa_fields_used','validation_test_dialogue_files_opened')),'Unexpected prior access')
    req(not s['duplicate_original_hashes_within_cohort'] and not s['original_hash_overlap_h9_b2_h11'],'Content gate failed')
    ep={e['episode_alias']:e for e in s['episodes']};req(len(ep)==12 and sum(e['images'] for e in ep.values())==67,'Cohort mismatch')
    with zipfile.ZipFile(packet) as z:
        names=z.namelist();req(len(names)==len(set(names))==27 and z.testzip() is None,'Packet inventory')
        idx=json.loads(z.read('image_index.json'));t=json.loads(z.read('annotation_template.json'));ids=[r['annotation_id'] for r in idx]
        req(len(ids)==len(set(ids))==24 and collections.Counter(a.split('__')[0] for a in ids)=={a:2 for a in ep},'Target panel mismatch')
        req(set(names)=={'image_index.json','annotation_template.json','instructions.txt'}|{r['asset'] for r in idx},'Unexpected packet entries')
        for r in idx:
            a,i=r['annotation_id'].split('__');j=int(i[1:])-1;req(i==f'i{j+1:03d}' and 0<=j<ep[a]['images'],'Invalid image ID')
            b=z.read(r['asset']);req(sha(b)==r['sha256']==ep[a]['original_hashes'][j],'Original hash mismatch')
            with Image.open(io.BytesIO(b)) as im:req(list(im.size)==r['dimensions'],'Dimension mismatch');im.verify()
        req([(r['annotation_id'],r['slot']) for r in t]==[(a,j) for a in ids for j in (1,2)] and all(set(r)==FIELDS and r['status']=='' and r['question']=='' and r['scoring_key']==[] for r in t),'Slot template mismatch')
    return s,idx,t

def gate(ann,idx,t):
    req(ann['protocol']==P and ann['packet_sha256']==PACKET and ann['pool_summary_sha256']==SUMMARY,'Annotation linkage mismatch')
    req(type(ann['independent_review']) is bool and all(isinstance(ann[k],str) and ann[k].strip() for k in ('annotator','reviewer','labor_note')),'Review provenance missing')
    req(not ann['independent_review'] or ann['annotator']!=ann['reviewer'],'Independent review inconsistent')
    rows=ann['rows'];req([(r['annotation_id'],r['slot']) for r in rows]==[(r['annotation_id'],r['slot']) for r in t],'Slot inventory mismatch')
    valid=collections.defaultdict(list);counts=collections.Counter();verdicts=collections.Counter()
    for r in rows:
        req(set(r)==FIELDS|{'review'} and type(r['slot']) is int,'Row schema mismatch');v=r['review'];req(set(v)==CHECKS|{'verdict','notes'} and all(type(v[k]) is bool for k in CHECKS) and isinstance(v['notes'],str) and v['notes'].strip(),'Review schema')
        req(r['status'] in ('OK','ABSTAIN') and v['verdict'] in ('pass','reject','uncertain'),'Invalid review status');counts[r['status']]+=1;verdicts[v['verdict']]+=1
        if r['status']=='ABSTAIN':
            req(v['verdict']!='pass' and all(r[k]=='' for k in ('visible_fact','evidence_location','question','reference_answer')) and r['scoring_key']==[],'Invalid abstain');continue
        req(all(isinstance(r[k],str) and r[k].strip() for k in ('visible_fact','evidence_location','question','reference_answer')),'Empty annotation')
        keys=r['scoring_key'];req(isinstance(keys,list) and 1<=len(keys)<=4 and all(isinstance(k,str) and k.strip() and k in r['reference_answer'] for k in keys),'Nonverbatim scoring key')
        if v['verdict']=='pass':
            req(all(v[k] for k in CHECKS),'Pass with failed review check')
            req(not any(re.search(r'(?<!\w)'+re.escape(k.casefold())+r'(?!\w)',r['question'].casefold()) for k in keys),'Literal answer clue: '+r['annotation_id'])
            valid[r['annotation_id']].append(r)
    complete_pairs={};coverage=collections.Counter({r['annotation_id'].split('__')[0]:0 for r in idx});missing=[]
    for im in idx:
        aid=im['annotation_id'];r=valid[aid]
        if len(r)!=2:missing.append(aid);continue
        req(all(len({x[k].casefold().strip() for x in r})==2 for k in ('visible_fact','question','reference_answer','evidence_location')),'Duplicate pair: '+aid)
        complete_pairs[aid]=r;coverage[aid.split('__')[0]]+=1
    eps=sorted(a for a,n in coverage.items() if n==2);allowed={aid:r for aid,r in complete_pairs.items() if aid.split('__')[0] in eps}
    passed=len(eps)>=10
    stats=dict(annotation_slots=len(rows),annotation_statuses=dict(counts),review_verdicts=dict(verdicts),complete_target_pairs=len(complete_pairs),missing_target_pairs=missing,coverage_by_episode=dict(coverage),eligible_episodes=eps,eligible_episode_count=len(eps),semantic_gate_passed=passed,eligible_support_probes=len(allowed),eligible_heldout_probes=len(allowed),future_max_anchor_calls=6*len(eps) if passed else 0,future_max_extra_support_calls=6*len(eps) if passed else 0,future_max_heldout_calls=8*len(eps) if passed else 0,future_max_physical_calls=20*len(eps) if passed else 0)
    return allowed,stats

def assign(allowed,eps,idx,rng):
    # Separate uniform pair assignments and a uniform permutation of episodes.
    # Sort inputs and output execution order independently of split membership.
    req(len(eps)>=10 and len(allowed)==2*len(eps),'Gate not met')
    byid={r['annotation_id']:r for r in idx};support=[];heldout=[];roles=[]
    for aid,rows in sorted(allowed.items()):
        a,i=aid.split('__');j=rng.randrange(2);roles.append(dict(annotation_id=aid,support_slot=rows[j]['slot'],heldout_slot=rows[1-j]['slot']))
        for role,r,out in [('support',rows[j],support),('heldout',rows[1-j],heldout)]:
            out.append(dict(probe_id=f'{aid}__p{r["slot"]:02d}',episode_alias=a,image_id=i,role=role,annotation_id=aid,slot=r['slot'],original_sha256=byid[aid]['sha256'],visible_fact=r['visible_fact'],evidence_location=r['evidence_location'],standalone_question=r['question'],question=f'For historical image {i}, {r["question"][:1].lower()+r["question"][1:]}',reference_answer=r['reference_answer'],scoring_key=r['scoring_key']))
    order=sorted(eps);rng.shuffle(order)
    split=dict(protocol=P,randomization='OS-backed SystemRandom; uniform permutation, first 9 calibration; one draw, no outcome-based rerandomization',realized_order=order,calibration_episodes=order[:9],test_episodes=order[9:],execution_order=sorted(eps),alpha=.1,rank=9,scope='Finite-cohort marginal coverage, conditional on fixed split-independent potential scores; not population or simultaneous coverage.')
    return support,heldout,roles,split

def verify_pool(pool,s,idx):
    m=load(pool/'manifest.json');actual={p.relative_to(pool).as_posix():digest(p) for p in pool.rglob('*') if p.is_file() and p.relative_to(pool).as_posix()!='manifest.json'};req(m==actual,'Pool manifest mismatch')
    req(m['summary.json']==SUMMARY and m['evidence_annotation_packet.zip']==PACKET,'Pool linkage mismatch')
    design=load(pool/'design_protocol.json');req(design['protocol']==P and design['limits']==s['limits'],'Design mismatch')
    targets=load(pool/'target_panel_private.json');families=load(pool/'candidate_families.json');req(set(targets)==set(families)=={e['episode_alias'] for e in s['episodes']},'Family/panel inventory mismatch')
    req({a+'__'+i for a,ids in targets.items() for i in ids}=={r['annotation_id'] for r in idx},'Locked target panel mismatch')
    seen={}
    for e in s['episodes']:
        a=e['episode_alias'];hist=load(pool/a/'history.json');arms=load(pool/a/'allocations.json');f=families[a];cal=load(pool/a/'calibration_states.json');n=e['images'];cost={r['allocation']:r['memory_bytes'] for r in arms};imgs=hist['images']
        req(hist['episode_alias']==a and len(imgs)==n and len(cost)==3**n,'Local dimensions mismatch')
        req(f['budget_bytes']==(cost['L'*n]+cost['M'*n])//2 and len(f['candidates'])==4 and f['all_D']=='D'*n and f['all_L']=='L'*n,'Budget/family mismatch')
        aa=[r['allocation'] for r in f['candidates']];req(len(set(aa))==4 and {'D'*n,'L'*n}<=set(aa) and all(cost[r['allocation']]==r['memory_bytes']<=f['budget_bytes'] for r in f['candidates']),'Candidate cost mismatch')
        req(len({tuple(im['levels'][v]['sha256'] for im,v in zip(imgs,x)) for x in aa})==4,'Candidate payload duplication')
        for j,im in enumerate(imgs):
            i=im['image_id'];req(i==f'i{j+1:03d}' and cal[i]==['D'*n,'D'*j+'L'+'D'*(n-j-1),'D'*j+'M'+'D'*(n-j-1)],'Calibration state mismatch')
            req(digest(path_in(pool/a,im['asset']))==im['sha256']==e['original_hashes'][j],'Local original mismatch')
            if i in targets[a]:seen[a+'__'+i]=im['sha256']
    req(seen=={r['annotation_id']:r['sha256'] for r in idx},'Local originals do not match packet')
    return digest(pool/'manifest.json')

def self_test(packet,summary,annotations):
    import random
    s,idx,t=inspect(packet,summary);ann=load(annotations,ANNOTATION);pairs,st=gate(ann,idx,t);req(st['eligible_episode_count']==12 and st['future_max_physical_calls']==240,'Unexpected actual review coverage')
    for seed in range(40):
        a,b,r,split=assign(pairs,st['eligible_episodes'],idx,random.Random(seed));req(len(a)==len(b)==24 and not set(x['probe_id'] for x in a)&set(x['probe_id'] for x in b),'Role overlap');req(len(split['calibration_episodes'])==9 and len(split['test_episodes'])==3 and set(split['realized_order'])==set(st['eligible_episodes']),'Split inventory');req([x['annotation_id'] for x in a]==[x['annotation_id'] for x in b] and all(x['slot']!=y['slot'] for x,y in zip(a,b)),'Pair assignment')
    for n in (1,2,3):
        bad=copy.deepcopy(ann)
        for i in range(n):bad['rows'][4*i]['review']['verdict']='reject'
        _,x=gate(bad,idx,t);req(x['eligible_episode_count']==12-n and x['semantic_gate_passed']==(n<=2) and x['future_max_physical_calls']==(20*(12-n) if n<=2 else 0),'Coverage gate')
    for change in (lambda x:x['rows'].pop(),lambda x:x['rows'][0].update(scoring_key=['NONVERBATIM']),lambda x:x['rows'][0]['review'].update(atomic=False),lambda x:x['rows'][1].update(visible_fact=x['rows'][0]['visible_fact'])):
        bad=copy.deepcopy(ann);change(bad)
        try:gate(bad,idx,t)
        except ValueError:pass
        else:raise AssertionError('Invalid review accepted')
    print('H12b.2b self-test passed: actual packet hashes and 48 slots, distinct-pair checks, coverage gates, 40 simulated role/split assignments, no reward calls. No real split drawn.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','audit','lock','verify']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--annotations',type=Path,default=Path.home()/'Downloads/h12_evidence_annotations_v1.json');p.add_argument('--packet',type=Path);p.add_argument('--summary',type=Path);a=p.parse_args();root=a.root.resolve();pool=root/POOL;out=root/OUT
    if a.command=='verify':
        m=load(out/'manifest.json');req(m=={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},'Lock manifest mismatch');print(json.dumps(load(out/'summary.json'),indent=2));return
    packet=a.packet or pool/'evidence_annotation_packet.zip';summary=a.summary or pool/'summary.json'
    if a.command=='self-test':self_test(packet,summary,a.annotations);return
    s,idx,t=inspect(packet,summary);ann=load(a.annotations,ANNOTATION);pairs,st=gate(ann,idx,t)
    result=dict(protocol=P,status='evidence_audit_complete',packet_sha256=PACKET,pool_summary_sha256=SUMMARY,annotation_sha256=ANNOTATION,script_sha256=digest(Path(__file__)),annotator=ann['annotator'],reviewer=ann['reviewer'],independent_review=ann['independent_review'],annotation_review_labor_seconds=ann['annotation_review_labor_seconds'],labor_note=ann['labor_note'],split_drawn=False,model_calls=0,reward_calls_authorized=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,scope='Same-model evidence review, four fixed candidate arms and two target tasks per role; no population, simultaneous, or full-lattice guarantee.',**st)
    if a.command=='lock':
        req(not out.exists(),'Lock already exists; use verify, never rerandomize');req(packet.resolve()==(pool/'evidence_annotation_packet.zip').resolve() and summary.resolve()==(pool/'summary.json').resolve(),'Actual local pool required')
        result['pool_manifest_sha256']=verify_pool(pool,s,idx);out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/'lock';stage.mkdir();dump(stage/'annotations_and_review.json',ann)
            if st['semantic_gate_passed']:
                support,heldout,roles,split=assign(pairs,st['eligible_episodes'],idx,secrets.SystemRandom())
                for name,data in [('locked_support_probes.json',support),('locked_heldout_probes_private.json',heldout),('role_assignment_private.json',roles),('episode_split_private.json',split)]:dump(stage/name,data)
                result.update(status='decision_calibration_split_locked',split_drawn=True,calibration_episode_count=9,test_episode_count=len(split['test_episodes']),rank=9,alpha=.1,role_assignment_sha256=digest(stage/'role_assignment_private.json'),split_sha256=digest(stage/'episode_split_private.json'))
            else:result.update(status='semantic_coverage_gate_failed',calibration_episode_count=0,test_episode_count=0)
            dump(stage/'summary.json',result);dump(stage/'manifest.json',{p.name:digest(p) for p in stage.iterdir() if p.is_file()});stage.rename(out)
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
