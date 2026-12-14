#!/usr/bin/env python3
"""WorldMemArena metadata-only feasibility audit; no QA strings or media read.
Official covered-session prefixes only, no arbitrary history trimming.
Writes separate source amendment; keeps Step30B.2 and MemLens receipts untouched.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, re, tempfile
from pathlib import Path, PurePosixPath

REPO='LCZZZZ/WorldMemArena'
LOCK=Path('results/step30/prospective_protocol_v1')
OLD=Path('results/step31/memlens_inventory_v2')
AMEND=Path('results/step31/worldmemarena_source_amendment_v1')
OUT=Path('results/step31/worldmemarena_inventory_v1')
DESIGN='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
DESIGN_MANIFEST='1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'
OLD_MANIFEST='1dce982a46e23f5b2d17419958e6a9a9e18d17673bfe83681b44d4dd7ccf7fb0'
VISUAL={'VFR','VS','VU','CMR'}

def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p): return json.loads(Path(p).read_bytes())
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def emit(x): print(json.dumps(x,indent=2,ensure_ascii=False))
def write_dir(out, contents):
    check(not out.exists(),f'Preserve existing directory: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir()
        for k,v in contents.items(): dump(d/k,v)
        dump(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir())})
        d.rename(out)
    return digest(out/'manifest.json')
def verify_dir(d,h=None):
    mh=digest(d/'manifest.json');check(h is None or h==mh,f'Manifest pin mismatch: {d}')
    m=read(d/'manifest.json');check(set(m)=={p.name for p in d.iterdir() if p.name!='manifest.json'},'Unexpected members')
    for k,v in m.items(): check(digest(d/k)==v,'Member mismatch: '+k)
    return mh

def verify_previous(root):
    verify_dir(root/LOCK,DESIGN_MANIFEST);check(digest(root/LOCK/'protocol.json')==DESIGN,'Protocol pin mismatch')
    p=read(root/LOCK/'protocol.json')
    for f,h in p['algorithms']['implementation_pins'].items(): check(digest(root/f)==h,'Pinned implementation changed: '+f)
    verify_dir(root/OLD,OLD_MANIFEST);s=read(root/OLD/'summary.json')
    check(s['status']=='insufficient_metadata_components' and s['structural_eligible']==0 and s['cohort_selected']==0 and s['model_calls']==0,'MemLens stop receipt mismatch')
    return p

def amendment():
    return dict(status='source_amendment_locked_inventory_pending',parent_protocol_sha256=DESIGN,parent_manifest_sha256=DESIGN_MANIFEST,memlens_stop_manifest_sha256=OLD_MANIFEST,
        source=REPO,revision='resolve once at inventory and pin',script_sha256=digest(__file__),
        evaluation_unit='Official QA checkpoint with covered_sessions exactly equal to a chronological prefix of source sessions; every session/turn through endpoint retained. No sliding windows or arbitrary truncation. Full-history structural counts reported separately. This changes domain/evaluation unit from full conversation to official checkpoint-visible history.',
        task_rule='Only documented visual task abbreviations VFR, VS, VU, CMR; questions without these tags not eligible. No question/answer/evidence inspection. Report counts for all exact-prefix checkpoints as separate diagnostic.',
        structural_rule='Same 2-5 unique image paths, <=8 image occurrences, >=2 sessions, >=12 turns; raw/RGB duplicates and previous exposure checked in separate later gate.',
        grouping='All source samples including ineligible parents participate; one component across checkpoints of same sample, shared canonical repo image paths, exact session text-role-timestamp hashes and full history hashes. Local session IDs scoped to parent, not treated as global. Raw/RGB hashes later merge components, including possible bridge parents. Never count checkpoints as independent samples.',
        selection='No selection in this phase; later use existing seed and one representative per component; stable source sample/checkpoint/question-index ID. Minimum 30, target 48, cross-model subset 24 unchanged.',
        models='Micius excluded per user; primary Qwen3.5 unchanged; different-family secondary pending; Qwen3.8 same-family sensitivity only.',
        unchanged='All algorithms, budget rules, scoring, primary endpoint, sample targets, resource ceilings and prior restrictions from parent protocol unchanged. No Step26D access; no H9 tuning.',
        model_calls=0,reward_calls_authorized=0)

def lock(root):
    verify_previous(root); h=write_dir(root/AMEND,{'amendment.json':amendment()});return dict(status='worldmemarena_source_amendment_locked',manifest_sha256=h,model_calls=0,reward_calls_authorized=0)

def safe_path(base, value):
    check(isinstance(value,str) and value and '\\' not in value and '\x00' not in value,'Invalid image path')
    p=PurePosixPath(value);check(not p.is_absolute() and '..' not in p.parts,'Unsafe image path')
    check(p.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp','.gif'},'Unsupported attachment suffix')
    return str(PurePosixPath(base).parent/p)

def reasons(ns,turns,paths):
    r=[]
    if ns<2:r.append('fewer_than_2_sessions')
    if turns<12:r.append('fewer_than_12_turns')
    if not 2<=len(set(paths))<=5:r.append('unique_images_outside_2_5')
    if len(paths)>8:r.append('more_than_8_image_occurrences')
    return r

def inspect(path,r):
    sid=r['sample_id'];sessions=r['sessions'];check(isinstance(sid,str) and sid and isinstance(sessions,list) and sessions,'Invalid sample metadata: '+path)
    ids=[];paths=[];hashes=[];hist=[];turns=0;prefix=[]
    for s in sessions:
        i=s['_v2_session_id'];ts=s['dialogue'];check(isinstance(i,str) and i and i not in ids and isinstance(ts,list),'Invalid session: '+path)
        ids.append(i); hh=[]; text=[]
        for t in ts:
            role=t['role'];content=t['content'];stamp=t.get('timestamp','');atts=t.get('attachments',[])
            check(role in {'user','assistant'} and isinstance(content,str) and isinstance(stamp,str) and isinstance(atts,list),'Unexpected turn schema: '+path)
            refs=[]
            for a in atts:
                check(isinstance(a,dict) and 'file_path' in a,'Unknown/non-image attachment: '+path)
                refs.append(safe_path(path,a['file_path']))
            paths.extend(refs);turns+=1;hh.append([role,stamp,content,refs]);text.append([role,stamp,content])
        if text:hashes.append(sha(canon(text)))
        hist.append(hh);prefix.append(dict(sessions=len(ids),turns=turns,unique_images=len(set(paths)),image_occurrences=len(paths),image_paths=sorted(set(paths)),history_sha256=sha(canon(hist)),reasons=reasons(len(ids),turns,paths)))
    cps=r['qa_checkpoints'];check(isinstance(cps,list),'Invalid checkpoints: '+path);cids=set();rows=[]
    for c in cps:
        cid=c['checkpoint_id'];covered=c['covered_sessions'];qs=c['questions'];check(isinstance(cid,str) and cid and cid not in cids and isinstance(covered,list) and all(isinstance(z,str) for z in covered) and isinstance(qs,list),'Invalid checkpoint: '+path);cids.add(cid)
        exact=bool(covered) and len(covered)<=len(ids) and covered==ids[:len(covered)]
        counts=collections.Counter();visual=[]
        for j,q in enumerate(qs):
            tag=q.get('question_type_abbrev');check(tag is None or isinstance(tag,str),'Unexpected question type tag: '+path)
            counts[tag or 'UNSET']+=1
            if tag in VISUAL:visual.append({'question_index':j,'task':tag})
        row=dict(sample_id=sid,source_path=path,checkpoint_id=cid,exact_prefix=exact,covered_session_count=len(covered),qa_count=len(qs),task_counts=dict(counts),visual_question_indices=visual)
        if exact:row.update(prefix[len(covered)-1]);row['structural_eligible']=not row['reasons'];row['eligible']=row['structural_eligible'] and bool(visual)
        else:row.update(structural_eligible=False,eligible=False,reasons=['not_exact_chronological_prefix'])
        rows.append(row)
    parent=dict(sample_id=sid,source_path=path,session_text_hashes=sorted(set(hashes)),history_sha256=sha(canon(hist)),image_paths=sorted(set(paths)),full_history=prefix[-1],eligible_checkpoint_ids=[x['checkpoint_id'] for x in rows if x['eligible']])
    return parent,rows

def analyze(records):
    parents=[];rows=[]
    for path,r in records:
        p,c=inspect(path,r);parents.append(p);rows.extend(c)
    check(len({p['sample_id'] for p in parents})==len(parents),'Duplicate source sample IDs')
    par=list(range(len(parents)));seen={}
    def find(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    for i,p in enumerate(parents):
        keys=[('history',p['history_sha256'])]+[('session_text',v) for v in p['session_text_hashes']]+[('image_path',v) for v in p['image_paths']]
        for k in keys:
            if k in seen:par[find(i)]=find(seen[k])
            else:seen[k]=i
    groups=collections.defaultdict(list)
    for i,p in enumerate(parents):groups[find(i)].append(p)
    comps=[]
    for ps in groups.values():
        members=sorted(p['sample_id'] for p in ps);good=sorted(p['sample_id'] for p in ps if p['eligible_checkpoint_ids'])
        comps.append(dict(component_id=sha(canon(members)),member_ids=members,eligible_parent_ids=good))
    comps.sort(key=lambda c:c['component_id']);n=sum(bool(c['eligible_parent_ids']) for c in comps);good=[r for r in rows if r['eligible']]
    s=dict(status='worldmemarena_metadata_ready_for_media_audit' if n>=30 else 'insufficient_metadata_components',source_samples=len(parents),checkpoints=len(rows),full_history_structural_eligible=sum(not p['full_history']['reasons'] for p in parents),exact_prefix_checkpoints=sum(r['exact_prefix'] for r in rows),structural_eligible_checkpoints=sum(r['structural_eligible'] for r in rows),visual_eligible_checkpoints=len(good),visual_eligible_parents=sum(bool(p['eligible_checkpoint_ids']) for p in parents),visual_eligible_question_indices=sum(len(r['visual_question_indices']) for r in good),eligible_by_image_count=dict(collections.Counter(str(r['unique_images']) for r in good)),eligible_by_task=dict(collections.Counter(q['task'] for r in good for q in r['visual_question_indices'])),exclusion_reasons=dict(collections.Counter(x for r in rows for x in r['reasons'])),metadata_components=len(comps),metadata_components_with_eligible_records=n,largest_component=max((len(c['member_ids']) for c in comps),default=0),model_calls=0,reward_calls_authorized=0,cohort_selected=0,qa_text_fields_accessed=0,history_text_exported=False,scope='Metadata feasibility only. JSON parser loads full records but no official question/answer/evidence strings or annotations accessed. No image download. Not independence or context fit proof.')
    return parents,rows,comps,s

def inventory(root):
    verify_previous(root);mh=verify_dir(root/AMEND);check(read(root/AMEND/'amendment.json')==amendment(),'Amendment/script mismatch');check(not (root/OUT).exists(),'Preserve existing inventory')
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi();rev=api.dataset_info(REPO).sha;check(isinstance(rev,str) and re.fullmatch('[0-9a-f]{40}',rev),'No immutable source revision')
    files=api.list_repo_files(REPO,repo_type='dataset',revision=rev)
    # Only documented sample JSON files directly in category directories, not media or auxiliary annotations.
    candidates=sorted(f for f in files if f.endswith('.json') and ((f.startswith('agent/') and len(PurePosixPath(f).parts)==4) or (f.startswith('lifelong/') and len(PurePosixPath(f).parts) in {3,4})) and 'images' not in PurePosixPath(f).parts)
    check(candidates,'No documented sample JSON paths found')
    # Refuse silently omitted JSON in the documented sample trees.
    others=sorted(f for f in files if f.endswith('.json') and f.startswith(('agent/','lifelong/')) and f not in candidates and 'images' not in PurePosixPath(f).parts)
    check(not others,'Unrecognized JSON layout under source trees; inspect file list: '+str(others[:10]))
    source=[];records=[]
    for j,f in enumerate(candidates):
        p=Path(hf_hub_download(REPO,f,repo_type='dataset',revision=rev));source.append(dict(path=f,sha256=digest(p),bytes=p.stat().st_size));records.append((f,read(p)))
        if (j+1)%50==0:print(f'{{"sample_metadata_downloaded":{j+1},"total":{len(candidates)}}}',flush=True)
    parents,rows,comps,s=analyze(records);s.update(repo=REPO,revision=rev,source_json_files=len(source),source_json_bytes=sum(x['bytes'] for x in source),design_manifest_sha256=DESIGN_MANIFEST,source_amendment_manifest_sha256=mh,script_sha256=digest(__file__))
    h=write_dir(root/OUT,{'summary.json':s,'source_files.json':source,'parents_private.json':parents,'checkpoints_private.json':rows,'components_private.json':comps});s['inventory_manifest_sha256']=h;return s

def selftest():
    class Guard(dict):
        def __getitem__(self,k):
            check(k not in {'question','answer','evidence','memory_points','caption'},'Forbidden field accessed');return super().__getitem__(k)
        def get(self,k,*args):
            check(k not in {'question','answer','evidence','memory_points','caption'},'Forbidden field accessed');return super().get(k,*args)
    def make(name,images,tag='VFR',bad=False):
        ss=[]
        for i in range(3):
            ts=[Guard(role='user',content=f'{name}-{i}-{j}',timestamp='time',attachments=[Guard(file_path=im,caption='PRIVATE') for im in images] if i==0 and j==0 else []) for j in range(6)]
            ss.append(Guard(_v2_session_id=f'S{i}',dialogue=ts))
        return Guard(sample_id=name,sessions=ss,memory_points='PRIVATE',qa_checkpoints=[Guard(checkpoint_id='Q0',covered_sessions=['S1','S2'] if bad else ['S0','S1'],questions=[Guard(question='PRIVATE',answer='PRIVATE',evidence='PRIVATE',question_type_abbrev=tag)])])
    a=make('a',['images/a.png','images/b.png']);b=make('b',['images/b.png','images/c.png'],'FR');c=make('c',['images/c.png','images/d.png']);d=make('d',['images/e.png','images/f.png']);e=make('e',['images/g.png','images/h.png'],bad=True)
    pp,rr,cc,s=analyze([(f'agent/gui/excel/{x["sample_id"]}.json',x) for x in [a,b,c,d,e]])
    check(s['visual_eligible_checkpoints']==3 and s['metadata_components_with_eligible_records']==2 and s['largest_component']==3 and s['exact_prefix_checkpoints']==4,'Grouping/prefix test failed');check(b'PRIVATE' not in canon([pp,rr,cc]),'Private data leak');check(rr[0]['turns']==12,'Prefix must retain every turn')
    try:safe_path('agent/gui/a.json','../bad.png')
    except ValueError:pass
    else:raise AssertionError('Traversal accepted')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test';h=write_dir(p,{'amendment.json':amendment()});check(h==verify_dir(p),'Manifest failed')
    return dict(status='worldmemarena_inventory_self_test_passed',synthetic_parents=5,exact_prefix_guard=True,local_session_ids_scoped=True,ineligible_bridge_verified=True,qa_guard=True,path_guard=True,manifest_verified=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','lock','inventory']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();emit(selftest() if a.action=='self-test' else lock(a.root.resolve()) if a.action=='lock' else inventory(a.root.resolve()))
if __name__=='__main__':main()
