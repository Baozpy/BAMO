#!/usr/bin/env python3
"""H9b: lock full-text D/L/M pools and original-image-only generation requests. No inference."""
import argparse, base64, hashlib, importlib.util, io, itertools, json, tempfile
from fractions import Fraction
from pathlib import Path
from PIL import Image, ImageOps, __version__ as PIL_VERSION, features

PROTOCOL='bamo-h9-quality-pool-v1'
COHORT_SHA='c12d1ba5be3f397d5a61c005e5b89cf3c98811cdf37743fef21c6eb68ad22ef4'
H8_HELPER_SHA='2f7b5e2a47d84ff5c25bc5213e908d737511cf8d855d5f9e6a68e8231a8b3f24'
H7_HELPER_SHA='202771d5ad6abd43eaaf72c1e61d64418ae42ed0e686f3cb34484f3fbe21c56b'
H7_SHA='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
SPLIT_SHA='f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d'
REPO='Ethan-Bei/Mem-Gallery'; REVISION='af912daba984e896e253016b7c7e334ef92c2a6f'
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
GEN_OPTIONS=dict(temperature=0,seed=2026,num_ctx=16384,num_predict=4096)
EXPECTED=[(17,2),(11,3),(13,2),(13,2),(10,2)]
PROMPT='''You are creating two evaluation questions about the single attached original image. Use only visible image content. Each question must identify a different factual proposition that a careful viewer can answer from this image alone, without external knowledge, dialogue text, or another image. Do not ask for the same fact using different wording. Prefer precise but unambiguous visible attributes or spatial relations; specify the referent clearly. Do not mention the answer or its synonyms in the question. Return a short reference_answer, a list of one to four essential scoring_key phrases appearing verbatim in the reference_answer, and a short visual_detail describing where the evidence is visible. Do not use a named person, location, or brand unless the answer is readable directly in the image. If a slot cannot meet these conditions, set status to ABSTAIN and leave all other fields empty (scoring_key is []). Do not substitute a different image. Return exactly p01 and p02 in the required JSON object.'''

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(p.read_bytes())
def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
def read(p,expected=None):
    raw=p.read_bytes(); actual=sha(raw)
    require(expected is None or actual==expected,f'Hash mismatch: {p}\nExpected: {expected}\nActual: {actual}')
    return json.loads(raw)
def frac(n,d):
    f=Fraction(n,d); return dict(numerator=f.numerator,denominator=f.denominator)

def helpers(directory):
    import sys
    paths={k:directory/(k+'.py') for k in ('prepare_h7_allocation_pools','prepare_h8_allocation_evidence')}
    for k,h in zip(paths,(H7_HELPER_SHA,H8_HELPER_SHA)):
        require(digest(paths[k])==h,'Helper SHA mismatch: '+str(paths[k]))
    mods=[]
    for k,p in paths.items():
        spec=importlib.util.spec_from_file_location(k,p); mod=importlib.util.module_from_spec(spec); sys.modules[k]=mod; spec.loader.exec_module(mod); mods.append(mod)
    require(mods[0].MODEL==MODEL and mods[0].DIGEST==DIGEST,'Model contract changed')
    return mods

def validate(root):
    base=root/'results/memgallery'; cohort=base/'h9_development_cohort_v1'
    s=read(cohort/'summary.json',COHORT_SHA)
    require(s['status']=='h9_development_sessions_locked' and s['model_calls']==s['raw_dialogue_files_opened']==s['target_qa_files_opened']==s['validation_test_dialogue_files_opened']==0,'Invalid cohort state')
    require(set(s['output_hashes'])=={'inventory.json','selected_episodes.json','design_protocol.json'},'Cohort manifest mismatch')
    for name,h in s['output_hashes'].items(): read(cohort/name,h)
    selected=read(cohort/'selected_episodes.json'); require(selected==s['selected_episodes'],'Selection mismatch')
    require([(x['rounds'],x['images']) for x in selected]==EXPECTED and [x['episode_alias'] for x in selected]==[f'h9ep{i:02d}' for i in range(1,6)],'Selected dimensions mismatch')
    require(len({x['scenario'] for x in selected})==5 and all(x['eligible'] for x in selected),'Scenario or eligibility mismatch')
    require(not {x['episode_id'] for x in selected}&set(s['excluded_h7_episodes']+s['excluded_h8_episodes']),'Prior session overlap')
    old=read(base/'history_evaluation_cohort_v2/summary.json',H7_SHA); split=read(base/'structural_audit/scenario_split.json',SPLIT_SHA)
    require(split['revision']==REVISION,'Dataset revision mismatch')
    require(all(split['membership'][x['scenario']]=='train' and x['scenario'] not in s['excluded_earlier_scenarios'] for x in selected),'Noneligible train scenario')
    hashes={x['scenario']+'.json':split['hashes'][x['scenario']+'.json'] for x in selected}
    require(all(old['source_hashes'][k]==v for k,v in hashes.items()),'Raw source lock mismatch')
    return selected,hashes,read(cohort/'design_protocol.json')

def encode(raw,size):
    with Image.open(io.BytesIO(raw)) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB'); original=list(rgb.size); rgb.thumbnail((size,size),Image.Resampling.LANCZOS); f=io.BytesIO(); rgb.save(f,format='JPEG',quality=90)
        return f.getvalue(),original,list(rgb.size)

def schema():
    prop=dict(status={'type':'string','enum':['OK','ABSTAIN']},question={'type':'string'},reference_answer={'type':'string'},scoring_key={'type':'array','items':{'type':'string'},'maxItems':4},visual_detail={'type':'string'})
    slot=dict(type='object',properties=prop,required=list(prop),additionalProperties=False)
    return dict(type='object',properties={k:slot for k in ('p01','p02')},required=['p01','p02'],additionalProperties=False)

def generation_body(raw):
    return dict(model=MODEL,messages=[dict(role='user',content=PROMPT,images=[base64.b64encode(raw).decode('ascii')])],format=schema(),stream=False,think=False,options=GEN_OPTIONS)

def build(ep,aliases,payloads,out,h7):
    out.mkdir(); (out/'original_images').mkdir(); (out/'images').mkdir(); (out/'prefixes').mkdir()
    rounds=ep['rounds']; images=[]; requests=[]; meta={}
    for im in ep['images']:
        iid=im['image_id']; raw=payloads[iid]
        with Image.open(io.BytesIO(raw)) as z: fmt=z.format; z.verify()
        require(fmt in ('JPEG','PNG','WEBP'),'Unsupported original image')
        asset=f'original_images/{iid}.'+{'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt]; (out/asset).write_bytes(raw)
        levels={'D':dict(bytes=0,dimensions=None,sha256=None,asset=None)}
        for state,size in [('L',128),('M',512)]:
            b,original,dim=encode(raw,size); h=sha(b); rel=f'images/{h}.jpg'; (out/rel).write_bytes(b)
            if state=='L': require((b,original,dim)==h7.encode(raw),'H7 low encoding parity failed')
            levels[state]=dict(bytes=len(b),dimensions=dim,sha256=h,asset=rel)
        row=dict(image_id=iid,round_ids=im['round_ids'],asset=asset,sha256=sha(raw),bytes=len(raw),original_dimensions=original,levels=levels)
        images.append(row); meta[iid]=levels
        requests.append(dict(request_id=ep['episode_alias']+'__'+iid,episode_alias=ep['episode_alias'],image_id=iid,asset=ep['episode_alias']+'/'+asset,original_sha256=sha(raw),request_body_sha256=sha(canonical(generation_body(raw))),slots=['p01','p02']))
    ids=[im['image_id'] for im in images]; m=len(ids); require(m in (2,3),'Invalid image count')
    require(ids==[f'i{i:03d}' for i in range(1,m+1)],'Image order mismatch')
    u=sum(len(r['user'].encode()) for r in rounds); a=sum(len(r['assistant'].encode()) for r in rounds); text=u+a; arms=[]
    for tup in itertools.product('DLM',repeat=m):
        state=''.join(tup); avail=[i for i,s in zip(ids,tup) if s!='D']; kept=[dict(image_id=i,state=s,**meta[i][s]) for i,s in zip(ids,tup) if s!='D']; image_bytes=sum(x['bytes'] for x in kept)
        prefix=h7.render(rounds,rounds,avail,'__H9_QUESTION__'); require(prefix.endswith('__H9_QUESTION__\nAnswer:'),'Renderer changed'); rel=f'prefixes/{state}.txt'; (out/rel).write_bytes(prefix.removesuffix('__H9_QUESTION__\nAnswer:').encode())
        arms.append(dict(allocation=state,memory_bytes=text+image_bytes,user_bytes=u,answer_bytes=a,image_bytes=image_bytes,image_ids=avail,images=kept,prefix=rel,prefix_sha256=digest(out/rel)))
    costs={x['allocation']:x['memory_bytes'] for x in arms}; B=sorted(set(costs.values())); bmax=costs['M'*m]; require(B[0]==text and B[-1]==bmax and bmax>text,'Budget endpoints invalid')
    budgets=[]
    for j,b in enumerate(B):
        width=B[j+1]-b if j+1<len(B) else 0
        budgets.append(dict(budget=b,width=width,weight=frac(width,bmax-text),feasible=[x['allocation'] for x in arms if x['memory_bytes']<=b],binary_feasible=[x['allocation'] for x in arms if x['memory_bytes']<=b and 'M' not in x['allocation']]))
    require(sum(Fraction(**x['weight']) for x in budgets)==1,'Budget weight mismatch')
    calibration={i:[('D'*m),('D'*j+'L'+'D'*(m-j-1)),('D'*j+'M'+'D'*(m-j-1))] for j,i in enumerate(ids)}
    for name,obj in [('history.json',dict(episode_alias=ep['episode_alias'],rounds=rounds,images=images)),('image_manifest.json',images),('allocations.json',arms),('budgets.json',budgets),('calibration_states.json',calibration),('source_map.json',dict(**aliases,images=ep['images']))]: dump(out/name,obj)
    return dict(episode_alias=ep['episode_alias'],rounds=len(rounds),images=m,allocations=len(arms),requested_probes=2*m,max_reward_cells=2*m*len(arms),max_common_calibration_cells=6*m,text_bytes=text,binary_budget_max=costs['L'*m],quality_budget_max=bmax,unique_budgets=len(B),image_levels=[dict(image_id=x['image_id'],levels=x['levels']) for x in images],equal_payload_quality_pairs=sum(meta[i]['L']['sha256']==meta[i]['M']['sha256'] for i in ids)),requests

def verify(out):
    s=read(out/'summary.json'); require(s['protocol']==PROTOCOL and s['cohort_sha256']==COHORT_SHA,'Wrong pool lock')
    manifest=read(out/'manifest.json',s['manifest_sha256']); actual={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file() and p.name not in ('summary.json','manifest.json')}
    require(manifest==actual and len(manifest)==s['manifest_files'],'Pool file manifest mismatch')
    requests=read(out/'generation_requests.json'); require(len(requests)==11,'Request count mismatch')
    for r in requests:
        raw=(out/r['asset']).read_bytes(); require(sha(raw)==r['original_sha256'] and sha(canonical(generation_body(raw)))==r['request_body_sha256'],'Request reconstruction failed')
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--helper-dir',type=Path);p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--verify',action='store_true'); args=p.parse_args()
    root=args.root.resolve(); out=root/'results/memgallery/h9_quality_pool_v1'; h7,h8=helpers(args.helper_dir or root/'experiments/memgallery/h8')
    if args.self_test: self_test(h7,h8); return
    if args.verify: print(json.dumps(verify(out),indent=2));return
    selected,hashes,design=validate(root); require(not out.exists(),'Output exists; use --verify, no overwrite'); eps=[]; paths=[]
    for r in selected:
        name=r['scenario']+'.json'; ep,aliases=h8.extract(read(root/'data/memgallery/data/dialog'/name,hashes[name]),r); eps.append((ep,aliases));paths.extend(x['source_path'] for x in ep['images'])
    require(len(paths)==len(set(paths))==11,'Original image inventory mismatch')
    if args.plan: print(json.dumps(dict(episodes=selected,original_image_paths=paths,allocations=63,generation_calls_planned=11,requested_probes=22,max_reward_cells=306,model_calls=0),indent=2));return
    from huggingface_hub import hf_hub_download
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        stage=Path(d)/'pool';stage.mkdir(); rows=[]; requests=[]
        for ep,aliases in eps:
            payloads={}
            for im in ep['images']:
                path=im['source_path']; raw=Path(hf_hub_download(repo_id=REPO,repo_type='dataset',revision=REVISION,filename=path)).read_bytes(); local=root/'data/memgallery'/path
                if local.exists(): require(local.is_file() and local.read_bytes()==raw,'Local image differs from pinned source: '+str(local))
                payloads[im['image_id']]=raw
            row,req=build(ep,aliases,payloads,stage/ep['episode_alias'],h7); rows.append(row);requests.extend(req); print(ep['episode_alias'],row['allocations'],row['text_bytes'],row['binary_budget_max'],row['quality_budget_max'],flush=True)
        dump(stage/'episode_index.json',selected);dump(stage/'design_protocol.json',design);dump(stage/'generation_requests.json',requests)
        dump(stage/'generation_contract.json',dict(model=MODEL,model_digest=DIGEST,options=GEN_OPTIONS,prompt=PROMPT,schema=schema(),image_input='one original image only, no dialogue text',attempts_per_image=1,retries=0,replacement=0,semantic_review='blind review after structural screening; exact image grounding, standalone question, reference correctness, key validity, distinct proposition across episode; full history sufficiency/necessity diagnostic before reward lock',reward_options=h7.OPTIONS,reward_instruction=h7.INSTRUCTION,scope='generation plan only; no reward authorization'))
        totals={k:sum(x[k] for x in rows) for k in ('rounds','images','allocations','requested_probes','max_reward_cells','max_common_calibration_cells','equal_payload_quality_pairs')}; require(totals==dict(rounds=64,images=11,allocations=63,requested_probes=22,max_reward_cells=306,max_common_calibration_cells=66,equal_payload_quality_pairs=totals['equal_payload_quality_pairs']),'Total inventory mismatch')
        files={f.relative_to(stage).as_posix():digest(f) for f in sorted(stage.rglob('*')) if f.is_file()};dump(stage/'manifest.json',files)
        summary=dict(protocol=PROTOCOL,status='h9_quality_pool_and_generation_inputs_locked',cohort_sha256=COHORT_SHA,split_sha256=SPLIT_SHA,h7_cohort_sha256=H7_SHA,source_hashes=hashes,repo=REPO,revision=REVISION,script_sha256=digest(Path(__file__)),helpers={'h7':H7_HELPER_SHA,'h8':H8_HELPER_SHA},pillow=PIL_VERSION,jpeg_version=features.version_codec('jpg'),manifest_sha256=digest(stage/'manifest.json'),manifest_files=len(files),generation_contract_sha256=files['generation_contract.json'],generation_requests_sha256=files['generation_requests.json'],generation_calls_planned=11,episodes=rows,totals=totals,model_calls=0,raw_dialogue_files_opened=5,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,scope='whole selected train scenario JSON parsed, selected session dialogue fields only; full text fixed; expanded budgets; no reward acquisition or target transfer'); dump(stage/'summary.json',summary);verify(stage);require(not out.exists(),'Output exists');stage.rename(out)
    print(json.dumps(summary,indent=2))

def self_test(h7,h8):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for m in (2,3):
            doc={'human-annotated QAs':[{'answer':'QA_SENTINEL'}],'multi_session_dialogues':[dict(session_id='D1',dialogues=[dict(round=f'D1:{j}',user='user'+str(j),assistant='answer'+str(j),image_id=[f'IMG_{j}'] if j<=m else [],input_image=[f'../image/S/D1_IMG_{j}.png'] if j<=m else []) for j in range(1,7)])]}
            ep,aliases=h8.extract(doc,dict(scenario='S',session_id='D1',episode_alias='h9ep01',rounds=6,images=m)); require('QA_SENTINEL' not in json.dumps(ep),'QA leak')
            data={}
            for j,i in enumerate(ep['images']):
                b=io.BytesIO();Image.new('RGB',(800,400),(j*60,80,120)).save(b,format='PNG');data[i['image_id']]=b.getvalue()
            x=root/f'p{m}'; s,r=build(ep,aliases,data,x,h7); require(s['allocations']==3**m and len(r)==m,'Grid mismatch')
            for arm in read(x/'allocations.json'):
                require(arm['memory_bytes']==s['text_bytes']+sum(i['bytes'] for i in arm['images']),'Cost mismatch')
                prefix=(x/arm['prefix']).read_text(); require('user1' in prefix and 'answer6' in prefix and 'QA_SENTINEL' not in prefix,'Text or QA mismatch')
            y=root/f'q{m}';build(ep,aliases,data,y,h7);require({f.relative_to(x):digest(f) for f in x.rglob('*') if f.is_file()}=={f.relative_to(y):digest(f) for f in y.rglob('*') if f.is_file()},'Nondeterministic pool')
            require(all(len(generation_body(data[z['image_id']])['messages'][0]['images'])==1 and 'user1' not in PROMPT for z in r),'Generation isolation failed')
    print('H9b self-test passed: 9/27 states, full text, H7 low JPEG parity, exact costs, budget mass, original-image-only requests, deterministic files, QA isolation. No inference.')

if __name__=='__main__': main()
