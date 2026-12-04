#!/usr/bin/env python3
"""H10b-B2.2: construct a locked D/L/M pool and separate synthetic-task requests.

No inference; no probe answers; no reward acquisition. Reads only selected
original-train scenario files (whole JSON parsed; selected history fields
extracted by the previously locked H8 helper). Never opens Step26D or any
validation/test dialogue. Reuses H9's exact image encoding, prefix rendering,
byte accounting and budget intervals. Request bodies are reconstructible from
original image bytes, a frozen contract, and the locked role-specific seed.
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
from fractions import Fraction

PROTOCOL = 'bamo-h10b-quality-pool-v1'
COHORT = 'h10b_independent_cohort_v2'
COHORT_SCRIPT_SHA = '46d7fa6af60a506823763a1386ef12968054700e2ab21b9c870de72bdb452905'
H9_SCRIPT_SHA = 'fa0cd5323ea3c4d1ba8032dd709f1e9b3d23d820b4270dc25a468efdd5c445b4'
COHORT_FILES = {'inventory.json','selected_episodes.json','probe_request_plan.json','design_protocol.json','summary.json'}
OUTPUT = Path('results/memgallery/h10b_quality_pool_v1')
# Chosen prospectively, before any new probe generation. Both roles use
# the exact same prompt and sampling settings, differing only by seed.
SAMPLING = dict(temperature=0.6, top_p=0.9, top_k=40, num_ctx=16384, num_predict=4096)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or sha(raw) == expected, f'SHA256 mismatch: {path}\nExpected: {expected}\nActual: {sha(raw)}')
    return json.loads(raw)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_module(name, path, expected):
    require(digest(path) == expected, f'Helper hash mismatch: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f'Cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def local_file(root, rel):
    p = PurePosixPath(rel)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in rel, f'Invalid relative path: {rel}')
    x = (root / rel).resolve()
    require(x.is_relative_to(root.resolve()), f'Path escape: {rel}')
    return x


def hashes(root, exclude=()):
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p.relative_to(root).as_posix() not in exclude}


def validate_cohort(root, v2, h9):
    base = root/'results/memgallery'
    cohort = base/COHORT
    manifest = read(cohort/'manifest.json')
    require(set(manifest) == COHORT_FILES, 'Unexpected v2 manifest schema')
    locked = {name:read(cohort/name, expected) for name,expected in manifest.items()}
    s = locked['summary.json']
    require(s['protocol']==v2.PROTOCOL and s['status']=='exhaustive_eligible_cohort_locked', 'B2.1 lock incomplete')
    require(s['script_sha256']==COHORT_SCRIPT_SHA and s['source_locks']==v2.LOCKS, 'B2.1 provenance mismatch')
    require(s['model_calls']==s['raw_dialogue_files_opened']==s['target_qa_fields_used']==s['validation_test_dialogue_files_opened']==0 and s['context_certified'] is False, 'B2.1 guardrail mismatch')
    require(s['selected_episodes']==7 and s['eligible_per_scenario']==v2.OBSERVED_COUNTS, 'B2.1 counts mismatch')
    require(s['revision']['summary_sha256']=='0097aec73ce3c321ebb4412f6f51ed38cf36279ce736c9382df72c343fea36c0' and s['revision']['manifest_sha256']=='1aceee06658b42209c25fac8357812e29ce3e5c2fd384636aa22a8a69a980e22','Unexpected failed-v1 lineage')
    # Independently reproduce the previously locked selection from the exact
    # metadata sources rather than trusting a mutable selected-episodes list.
    data = {k:read(base/k,h) for k,h in v2.LOCKS.items()}
    h7 = data['history_evaluation_cohort_v2/summary.json']
    inv = data['history_evaluation_cohort_v2/inventory.json']
    h8 = data['h8_development_cohort_v1/summary.json']
    h9s = data['h9_development_cohort_v1/summary.json']
    split = data['structural_audit/scenario_split.json']
    h8sel = data['h8_development_cohort_v1/selected_episodes.json']
    h9sel = read(base/'h9_development_cohort_v1/selected_episodes.json',h9s['output_hashes']['selected_episodes.json'])
    require(h8sel==h8['selected_episodes'] and h9sel==h9s['selected_episodes'],'Prior selections mismatch')
    groups = [{r['episode_id'] for r in x} for x in (h7['selected_episodes'],h8sel,h9sel)]
    prior = set.union(*groups)
    require([len(x) for x in groups]==[6,5,5] and len(prior)==16 and sorted(prior)==s['excluded_prior_episodes'], 'Prior exclusion mismatch')
    scenarios=set(h7['new_train_scenarios'])
    require(split['revision']==h9.REVISION and all(split['membership'][x]=='train' for x in scenarios),'Original train split mismatch')
    require(scenarios.isdisjoint(h7['excluded_scenarios']), 'Earlier scenarios not excluded')
    rows,counts,selected = v2.select(inv,scenarios,prior)
    require(rows==locked['inventory.json'] and selected==locked['selected_episodes.json'] and counts==s['eligible_per_scenario'], 'B2.1 deterministic replay mismatch')
    revision=v2.verify_v1(base,rows,counts,prior)
    require(revision==s['revision'],'v1 revision mismatch')
    design,jobs=v2.protocol(selected)
    design['revision']=revision
    design['represented_scenarios']=sorted(k for k,n in counts.items() if n>0)
    design['missing_scenarios']=sorted(k for k,n in counts.items() if n==0)
    require(design==locked['design_protocol.json'] and jobs==locked['probe_request_plan.json'] and s['limits']==design['limits'],'B2.1 design/job replay mismatch')
    require(len(selected)==7 and len(jobs)==28 and all(x['images']==2 and x['rounds']>=6 and x['eligible'] for x in selected),'Invalid primary cohort')
    require(s['limits']['generation_calls_authorized']==s['limits']['reward_calls_authorized']==0,'Unexpected inference authorization')
    sources={x['scenario']+'.json':split['hashes'][x['scenario']+'.json'] for x in selected}
    require(len(sources)==4 and all(h7['source_hashes'][k]==v for k,v in sources.items()),'Source dialogue hash linkage mismatch')
    return selected,jobs,design,sources,dict(summary_sha256=manifest['summary.json'],manifest_sha256=digest(cohort/'manifest.json'))


def contract(h9,h7):
    return dict(
        protocol=PROTOCOL, model=h9.MODEL, model_digest=h9.DIGEST,
        prompt=h9.PROMPT, schema=h9.schema(), sampling=SAMPLING,
        per_request_seed='Use exactly the integer seed from B2.1 job_id; role not supplied to generator.',
        image_input='One original image only; no dialogue, reference QA, generated peer outputs, image quality allocations, or role labels.',
        attempts_per_job=1, semantic_retries=0, replacement=0,
        transport_failure_policy='Log transport failures; no retry authorization at B2.2.',
        roles=['support','heldout'], slots=['p01','p02'],
        review='Blind to role in individual review; separate custodian deduplicates within and across roles with support-first precedence, then locks coverage before any reward call.',
        heldout_isolation='Generator and custodian may see both roles; allocation policy may read only accepted support records and acquired support rewards. Heldout questions, references, scores and oracle cells remain in evaluator-only files until policy selections are locked.',
        reward_options=h7.OPTIONS,reward_instruction=h7.INSTRUCTION,
        model_calls_authorized=0,reward_calls_authorized=0,
        scope='Request preparation only. Model digest and runtime to be checked by the later inference runner; not a claim of independent future task draws.'
    )


def request_body(raw, job, c):
    require(job['role'] in ('support','heldout') and job['requested_slots']==2,'Invalid generation job')
    require(type(job['seed']) is int and 0<=job['seed']<=2147483647,'Invalid seed')
    return dict(model=c['model'],messages=[dict(role='user',content=c['prompt'],images=[base64.b64encode(raw).decode('ascii')])],format=c['schema'],stream=False,think=False,options=dict(c['sampling'],seed=job['seed']))


def build_request_rows(stage, jobs, c):
    reqs=[]
    for job in jobs:
        ep, iid=job['episode_alias'],job['image_id']
        images=read(stage/ep/'image_manifest.json')
        im=[x for x in images if x['image_id']==iid]
        require(len(im)==1,'Job image mapping mismatch')
        im=im[0]; rel=ep+'/'+im['asset']; raw=local_file(stage,rel).read_bytes()
        require(sha(raw)==im['sha256'],'Original image SHA mismatch')
        body=request_body(raw,job,c)
        reqs.append(dict(**job,asset=rel,original_sha256=sha(raw),original_bytes=len(raw),slots=['p01','p02'],request_body_sha256=sha(canonical(body))))
    require(len({x['job_id'] for x in reqs})==len(reqs),'Duplicate job ID')
    require(len({x['seed'] for x in reqs})==len(reqs),'Duplicate seed')
    require(len({x['request_body_sha256'] for x in reqs})==len(reqs),'Duplicate request body')
    return reqs


def audit_arms(stage, ep):
    d=stage/ep
    hist=read(d/'history.json'); arms=read(d/'allocations.json'); budgets=read(d/'budgets.json')
    images=hist['images']; rounds=hist['rounds']; ids=['i001','i002']
    require([x['image_id'] for x in images]==ids,'Image ordering mismatch')
    text=sum(len(r[k].encode('utf-8')) for r in rounds for k in ('user','assistant'))
    require(len(arms)==9 and {x['allocation'] for x in arms}=={a+b for a in 'DLM' for b in 'DLM'},'Allocation grid mismatch')
    costs={}
    for row in arms:
        states=row['allocation']; expected_ids=[i for i,s in zip(ids,states) if s!='D']
        require(row['image_ids']==expected_ids and [x['image_id'] for x in row['images']]==expected_ids,'Retained-image order mismatch')
        expected_bytes=0
        for i,s,im in zip(ids,states,images):
            if s!='D':
                level=im['levels'][s]; file=local_file(d,level['asset'])
                require(digest(file)==level['sha256'] and file.stat().st_size==level['bytes'],'Encoded image integrity mismatch')
                expected_bytes+=level['bytes']
        require(row['memory_bytes']==text+expected_bytes and row['image_bytes']==expected_bytes,'Actual byte accounting mismatch')
        require(digest(local_file(d,row['prefix']))==row['prefix_sha256'],'Prefix hash mismatch')
        costs[states]=row['memory_bytes']
    keys=sorted(set(costs.values())); span=costs['MM']-costs['DD']
    require(span>0 and [x['budget'] for x in budgets]==keys and keys[0]==costs['DD'] and keys[-1]==costs['MM'],'Budget endpoints mismatch')
    for j,b in enumerate(budgets):
        width=keys[j+1]-keys[j] if j+1<len(keys) else 0
        require(b['width']==width and Fraction(**b['weight'])==Fraction(width,span),'Budget width mismatch')
        require(set(b['feasible'])=={a for a,v in costs.items() if v<=b['budget']},'Feasible set mismatch')
    require(sum(Fraction(**b['weight']) for b in budgets)==1,'Budget weights not normalized')
    return dict(text_bytes=text,unique_budgets=len(keys),binary_budget_max=costs['LL'],quality_budget_max=costs['MM'])


def verify_pool(stage, selected, jobs, c, cohort_link):
    summary=read(stage/'summary.json')
    require(summary['protocol']==PROTOCOL and summary['status']=='quality_pool_and_generation_requests_locked','Wrong pool lock')
    require(summary['cohort_link']==cohort_link,'Cohort linkage changed')
    require(summary['script_sha256']==digest(Path(__file__)), 'Pool script provenance mismatch')
    manifest=read(stage/'manifest.json',summary['manifest_sha256'])
    require(manifest==hashes(stage,('manifest.json','summary.json')),'Pool file manifest mismatch')
    require(read(stage/'episode_index.json')==selected and read(stage/'generation_contract.json')==c,'Pool contract/index mismatch')
    requests=build_request_rows(stage,jobs,c)
    require(read(stage/'generation_requests.json')==requests,'Generation request reconstruction mismatch')
    require(read(stage/'support_generation_requests.json')==[x for x in requests if x['role']=='support'],'Support request mismatch')
    require(read(stage/'heldout_generation_requests.json')==[x for x in requests if x['role']=='heldout'],'Heldout request mismatch')
    for ep in selected:
        audit_arms(stage,ep['episode_alias'])
    require(summary['model_calls']==summary['generation_calls_authorized']==summary['reward_calls_authorized']==summary['target_qa_fields_used']==summary['validation_test_dialogue_files_opened']==0,'Pool guardrail mismatch')
    return summary


def extract_selected(root, selected, source_hashes, h8):
    # All four files are original-train files previously pinned by H7.
    # The entire JSON is parsed, but only selected history fields are passed on.
    docs={name:read(root/'data/memgallery/data/dialog'/name,h) for name,h in source_hashes.items()}
    eps=[]; paths=[]
    for r in selected:
        ep,aliases=h8.extract(docs[r['scenario']+'.json'],r)
        require(ep['episode_alias']==r['episode_alias'] and len(ep['rounds'])==r['rounds'] and len(ep['images'])==2,'Extracted session differs from locked metadata')
        for im in ep['images']:
            p=PurePosixPath(im['source_path']); require(not p.is_absolute() and '..' not in p.parts and len(p.parts)>=3 and p.parts[:2]==('data','image') and r['scenario'] in p.parts,'Image path outside selected original-train scenario')
            paths.append(im['source_path'])
        eps.append((ep,aliases))
    require(len(paths)==len(set(paths))==14,'Duplicate or missing original image paths')
    return eps,paths


def build_pool(root,out,selected,jobs,design,source_hashes,cohort_link,h9,h7,h8,plan=False):
    eps,paths=extract_selected(root,selected,source_hashes,h8)
    c=contract(h9,h7)
    if plan:
        print(json.dumps(dict(protocol=PROTOCOL,status='plan_only',episodes=len(eps),original_images=len(paths),allocations=63,generation_requests=len(jobs),model_calls=0,generation_calls_authorized=0,reward_calls_authorized=0),indent=2)); return
    require(not out.exists(),f'Output already exists: {out}; use --verify; no overwrite')
    from huggingface_hub import hf_hub_download
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'pool';stage.mkdir();rows=[]; original_hashes=collections.defaultdict(list)
        for ep,aliases in eps:
            payloads={}
            for im in ep['images']:
                path=im['source_path']; raw=Path(hf_hub_download(repo_id=h9.REPO,repo_type='dataset',revision=h9.REVISION,filename=path)).read_bytes()
                local=local_file(root/'data/memgallery',path)
                if local.exists():
                    require(local.is_file() and local.read_bytes()==raw,'Local image differs from pinned source: '+str(local))
                payloads[im['image_id']]=raw
                original_hashes[sha(raw)].append(ep['episode_alias']+'__'+im['image_id'])
            alias=ep['episode_alias']
            # Reuse EXACT H9 encoding, rendering, costs and budget weights.
            # The old one-role generation metadata returned by build() is discarded.
            row,_=h9.build(ep,aliases,payloads,stage/alias,h7)
            row['requested_probes']=8; row['requested_support_probes']=4; row['requested_heldout_probes']=4
            row['max_reward_cells']=72; row['max_support_reward_cells']=36; row['max_heldout_reward_cells']=36
            row['max_common_calibration_cells']=12
            row.update(audit_arms(stage,alias)); rows.append(row)
            print(f'{alias}: 9 allocations, text={row["text_bytes"]} bytes, MM={row["quality_budget_max"]} bytes',flush=True)
        duplicate_groups=[v for v in original_hashes.values() if len(v)>1]
        reqs=build_request_rows(stage,jobs,c)
        require(len(reqs)==28 and collections.Counter(x['role'] for x in reqs)=={'support':14,'heldout':14},'Role totals mismatch')
        for name,obj in [('episode_index.json',selected),('design_protocol.json',design),('generation_contract.json',c),('generation_requests.json',reqs),('support_generation_requests.json',[x for x in reqs if x['role']=='support']),('heldout_generation_requests.json',[x for x in reqs if x['role']=='heldout']),('original_content_hash_groups.json',dict(duplicate_groups=duplicate_groups,all_groups=dict(original_hashes)))]:dump(stage/name,obj)
        totals={k:sum(r[k] for r in rows) for k in ('rounds','images','allocations','requested_probes','requested_support_probes','requested_heldout_probes','max_reward_cells','max_support_reward_cells','max_heldout_reward_cells','max_common_calibration_cells','equal_payload_quality_pairs')}
        require(all(totals[k]==v for k,v in dict(images=14,allocations=63,requested_probes=56,requested_support_probes=28,requested_heldout_probes=28,max_reward_cells=504,max_support_reward_cells=252,max_heldout_reward_cells=252,max_common_calibration_cells=84).items()),'Pool totals mismatch')
        manifest=hashes(stage); dump(stage/'manifest.json',manifest)
        summary=dict(protocol=PROTOCOL,status='quality_pool_and_generation_requests_locked',cohort_link=cohort_link,script_sha256=digest(Path(__file__)),h9_pool_script_sha256=H9_SCRIPT_SHA,helpers=dict(h7=h9.H7_HELPER_SHA,h8=h9.H8_HELPER_SHA),source_hashes=source_hashes,repo=h9.REPO,revision=h9.REVISION,pillow=h9.PIL_VERSION,jpeg_version=h9.features.version_codec('jpg'),manifest_sha256=digest(stage/'manifest.json'),manifest_files=len(manifest),generation_contract_sha256=manifest['generation_contract.json'],generation_requests_sha256=manifest['generation_requests.json'],generation_requests_planned=len(reqs),sampling=SAMPLING,model=c['model'],model_digest=c['model_digest'],episodes=rows,totals=totals,exact_duplicate_original_content_groups=duplicate_groups,duplicate_content_policy='Flag for pre-inference review; do not silently delete or replace sessions. Session-disjoint does not establish semantic/content independence.',generation_calls_authorized=0,reward_calls_authorized=0,model_calls=0,raw_dialogue_files_opened=len(source_hashes),target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,scope='Four pinned original-train scenario JSONs parsed; only selected session history fields extracted. Full-text snapshot allocation; synthetic task request preparation only. No target-transfer or final generalization claim.')
        dump(stage/'summary.json',summary)
        verify_pool(stage,selected,jobs,c,cohort_link)
        require(not out.exists(),'Output already exists');stage.rename(out)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def test_roles(h9,h7,h8):
    """Use actual H8 extraction and H9 builder with synthetic original images."""
    from PIL import Image
    doc={'human-annotated QAs':[{'answer':'QA_SENTINEL'}],'multi_session_dialogues':[dict(session_id='D1',dialogues=[dict(round=f'D1:{j}',user='history_user'+str(j),assistant='history_answer'+str(j),image_id=[f'IMG_{j}'] if j<=2 else [],input_image=[f'../image/S/D1_IMG_{j}.png'] if j<=2 else []) for j in range(1,7)])]}
    ep,aliases=h8.extract(doc,dict(scenario='S',session_id='D1',episode_alias='h10bep01',rounds=6,images=2))
    require('QA_SENTINEL' not in json.dumps(ep),'QA sentinel leak')
    payloads={}
    for j,im in enumerate(ep['images']):
        b=io.BytesIO(); Image.new('RGB',(800,400),(j*60,80,120)).save(b,format='PNG');payloads[im['image_id']]=b.getvalue()
    jobs=[dict(job_id=f'h10bep01__{iid}__{role}',episode_alias='h10bep01',wave=1,image_id=iid,role=role,seed=10+2*i+j,requested_slots=2) for i,iid in enumerate(('i001','i002')) for j,role in enumerate(('support','heldout'))]
    c=contract(h9,h7)
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp);h9.build(ep,aliases,payloads,stage/'h10bep01',h7)
        audit_arms(stage,'h10bep01');reqs=build_request_rows(stage,jobs,c)
        require(len(reqs)==4 and len({x['request_body_sha256'] for x in reqs})==4,'Role request hash mismatch')
        for iid in ('i001','i002'):
            a,b=[request_body(payloads[iid],j,c) for j in jobs if j['image_id']==iid]
            require(a['options'].pop('seed')!=b['options'].pop('seed') and a==b,'Roles differ beyond seed')
            require('history_user' not in json.dumps(a) and 'QA_SENTINEL' not in json.dumps(a),'Generation input leak')
            require(len(a['messages'])==1 and len(a['messages'][0]['images'])==1,'Not single-original-image request')
        require(reqs==build_request_rows(stage,jobs,c),'Request reconstruction is not deterministic')
        try: build_request_rows(stage,[jobs[0],jobs[0]],c)
        except ValueError: pass
        else: raise AssertionError('Duplicate job accepted')
    print('H10b-B2.2 self-test passed: H8 extraction, H9 D/L/M grid and actual costs, QA sentinel isolation, separate seeds, role-neutral request body, hash reconstruction, duplicate-job rejection. No inference.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,default=OUTPUT)
    g=ap.add_mutually_exclusive_group();g.add_argument('--self-test',action='store_true');g.add_argument('--plan',action='store_true');g.add_argument('--verify',action='store_true')
    a=ap.parse_args();root=a.root.resolve();out=(root/a.output).resolve()
    v2=load_module('bamo_h10b_v2',root/'experiments/memgallery/h10/lock_h10b_independent_cohort_v2.py',COHORT_SCRIPT_SHA)
    h9=load_module('bamo_h9_pool',root/'experiments/memgallery/h9/prepare_h9_quality_pool.py',H9_SCRIPT_SHA)
    h7,h8=h9.helpers(root/'experiments/memgallery/h8')
    if a.self_test:
        test_roles(h9,h7,h8);return
    selected,jobs,design,sources,link=validate_cohort(root,v2,h9)
    if a.verify:
        print(json.dumps(verify_pool(out,selected,jobs,contract(h9,h7),link),ensure_ascii=False,indent=2));return
    build_pool(root,out,selected,jobs,design,sources,link,h9,h7,h8,a.plan)


if __name__=='__main__':main()
