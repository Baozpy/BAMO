#!/usr/bin/env python3
"""H11d.3a: prospectively lock real-history scale pilot and evidence packet.
No model calls, no QA use, no validation/test access. Uses existing H7/H8/H9
helpers with pinned hashes. Allocation prefixes are rendered lazily later.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, itertools, json, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath
from PIL import Image

PROTOCOL='bamo-h11d-real-scale-pilot-v1'
SEED='BAMO-H11D3-2026-12-04-v1'
SIZES=(3,5,7)
BASE=Path('results/memgallery')
OUT=BASE/'h11d_real_scale_pilot_v1'
B2=BASE/'h10b_independent_cohort_v2'
B2_SUM='6de6be48949a7f2025ddf8514d8982c9fbc2b7c9c42035fa8b860ba6fabedcd7'
B2_MAN='1d2891119eaa0b9e627460927a8381ae5ffa853163f4547ada577522149b57ce'
D2=BASE/'h11d_cross_budget_acquisition_v1'
D2_SUM='d276f172ebdc81b2f1247c80dcbb416b1cad78bf1f65fae197ababc5b61d402a'
D2_MAN='9280d942cb53de64352005238adc42cd25bc0922f07576da4f83abad9bac0cff'
H7_SUM='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
H7_INV='a6ab8f89181ea9e27bf9eae0ac1aec1f33446df1f4b9feffee47c743d21f6ff5'
SPLIT='f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d'
H9_SHA='fa0cd5323ea3c4d1ba8032dd709f1e9b3d23d820b4270dc25a468efdd5c445b4'
D2_SCRIPT='f69f4248bdd7a8e6ea283c9a9d8a54cd04e33b2013b23cef2b696915ac4fc1dc'
FIELDS={'episode_id','scenario','session_id','rounds','images','eligible','reasons','scenario_rank','episode_rank'}
METHODS=['random','singleton_priority','active_witness','coupled_expected_shared']

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def read(p,expected=None):
    raw=Path(p).read_bytes(); req(expected is None or sha(raw)==expected,f'Hash mismatch: {p}'); return json.loads(raw)
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def local(root,rel):
    p=PurePosixPath(rel);req(not p.is_absolute() and '..' not in p.parts and '\\' not in rel,'Invalid path');x=(root/rel).resolve();req(x.is_relative_to(root.resolve()),'Path escape');return x

def verify_manifest(directory,pin,summary_pin):
    man=read(directory/'manifest.json',pin);req(man.get('summary.json')==summary_pin,'Summary linkage mismatch')
    for rel,h in man.items():req(digest(local(directory,rel))==h,f'Manifest mismatch {rel}')
    return read(directory/'summary.json',summary_pin)

def select(inv,scenarios,prior):
    seen=set();rows=[]
    for r in inv:
        req(set(r)==FIELDS,'Unexpected metadata field')
        s,eid,sid=r['scenario'],r['episode_id'],r['session_id'];n,m=r['rounds'],r['images']
        req(s in scenarios and eid==f'{s}::{sid}' and eid not in seen,'Invalid episode ID');seen.add(eid)
        req(type(n) is int and type(m) is int and n>=0 and m>=0 and type(r['eligible']) is bool and r['eligible']==(n>=6 and 2<=m<=8),'Original eligibility mismatch')
        if r['eligible'] and 3<=m<=8 and eid not in prior:
            rows.append({**r,'selection_rank':sha(f'{SEED}|{eid}'.encode())})
    req(prior<=seen,'Prior episode missing from metadata')
    rows.sort(key=lambda r:(r['images'],r['selection_rank'],r['episode_id']))
    selected=[]
    for m in SIZES:
        candidates=[r for r in rows if r['images']==m];req(bool(candidates),f'No eligible {m}-image session; stop, no replacement')
        selected.append({**candidates[0],'episode_alias':f'h11dep{m:02d}'})
    return rows,selected

def protocol(selected):
    m=sum(r['images'] for r in selected);n=sum(3**r['images'] for r in selected)
    return dict(protocol=PROTOCOL,seed=SEED,scope='Original-train, session-disjoint, three prespecified image counts. Engineering and finite support-certificate pilot only; not heldout evaluation or population scaling inference.',
      selection='One SHA256-minimum eligible session per exact image count 3, 5, 7. Exclude all H7-H9 and all B2 sessions; no replacements or reward-based selection.',
      task_design=dict(source='Original images only, evidence-first manual or model-assisted annotation. Record visible fact, location/region, question, reference and one to four verbatim scoring keys. Two candidate slots per image, exactly one accepted probe per image chosen by fixed slot order before reward access. No revision or replacement after review lock.',roles=['support'],review='Separate reviewer checks original image, reference correctness, standalone and unambiguous answerability, scoring completeness and absence of answer leakage. Record reviewer type and uncertainty. If independent review unavailable, explicitly label single model-assisted review and exploratory scope. If any target has no accepted probe, do not acquire rewards for that episode; report all missing episodes and targets.',question='Identify historical image in evaluation query with its fixed image ID if needed; no future target/query supplied to allocation policy. Explicit image-ID query formulation may differ from H9. History text sufficiency measured, not filtered on observed reward.'),
      allocation=dict(states=['D','L','M'],encoding='H9 encode; max side 128/512, no upscale, JPEG quality 90. Full history text fixed; true retained UTF-8 plus JPEG bytes. Store all 3^m states sorted by (memory_bytes,allocation); budget nodes store prefix counts and integer widths, not expanded feasible lists. Render exact H7 prompt on demand.',weights='Left-constant normalized byte-width AUC, plus all-budget maximum (terminal included).'),
      acquisition=dict(rho=0.5,nominal='Uniform over one accepted probe per image',methods=METHODS,common_calibration='For each support probe observe all-D, target-only L and target-only M. Preserve score intervals; all other cells [0,1]. Each method charged common calibration; no reward access beyond selected cells.',prior='H11c fixed half uniform on {0,0.5,1}, half at target-singleton observed midpoint.',tie='Pinned H11a/c/d2 rules; costs then original allocation order; fixed random seed 0. No method tuning.',additional_steps=8,checkpoints=[0,1,2,4,8],selection_timeout_seconds=120,certificate_timeout_seconds=120,timeout='Wall-clock caps enforced in later runner, timeout counted and trajectory censored; no silent approximation or fallback. Freeze exact baseline definitions and executable runner before any reward call.',evaluation='Weighted and maximum coupled certificate at matched call counts; per-step selection/certificate/inference/annotation/scoring cost and peak memory if measured; unknown true excess regret without complete oracle. Report missing/censored methods; no inference of population advantage from three episodes. Do not select rho, caps or tasks using outcome.'),
      limits=dict(episodes=len(selected),images=m,allocations=n,annotation_slots=2*m,support_probes_max=m,full_matrix_cells_not_authorized=sum(r['images']*3**r['images'] for r in selected),common_calibration_max=3*m,additional_method_calls_max=len(selected)*len(METHODS)*8,max_unique_reward_calls=3*m+len(selected)*len(METHODS)*8,model_calls_authorized=0,reward_calls_authorized=0),
      isolation='No target QA, validation/test, Step26D, or B2 heldout records; preserve B2 negative result. No H12 transfer claim.')

def source_lock(root):
    b2=verify_manifest(root/B2,B2_MAN,B2_SUM);d2=verify_manifest(root/D2,D2_MAN,D2_SUM)
    req(b2['status']=='exhaustive_eligible_cohort_locked' and b2['selected_episodes']==7,'B2 cohort mismatch')
    req(d2['status']=='exact_acquisition_benchmark_complete' and d2['actual']['decision_mismatches']==0 and d2['actual']['acquisition_steps']==912 and d2['script_sha256']==D2_SCRIPT,'H11d.2 mismatch')
    h7=read(root/BASE/'history_evaluation_cohort_v2/summary.json',H7_SUM);inv=read(root/BASE/'history_evaluation_cohort_v2/inventory.json',H7_INV);split=read(root/BASE/'structural_audit/scenario_split.json',SPLIT)
    req(h7['output_hashes']['inventory.json']==H7_INV and h7['split_lock_sha256']==SPLIT,'H7 source linkage')
    req(len(inv)==h7['total_new_raw_episodes'] and sum(r['eligible'] for r in inv)==h7['eligible_episodes'],'Inventory counts')
    b2sel=read(root/B2/'selected_episodes.json');prior=set(b2['excluded_prior_episodes']);used={r['episode_id'] for r in b2sel};req(len(prior)==16 and len(used)==7 and not prior&used,'Prior-session accounting')
    prior|=used;scenarios=set(h7['new_train_scenarios']);req(all(split['membership'][s]=='train' for s in scenarios),'Nontrain source')
    rows,selected=select(inv,scenarios,prior);req(len(rows)==15 and collections.Counter(r['images'] for r in rows)=={3:4,4:1,5:3,6:1,7:3,8:3},'Unexpected larger-session inventory; halt instead of changing selection')
    sources={r['scenario']+'.json':split['hashes'][r['scenario']+'.json'] for r in selected};req(all(h7['source_hashes'][k]==v for k,v in sources.items()),'Source hash mismatch')
    return rows,selected,sources

def load_module(name,p,h):
    req(digest(p)==h,f'Helper mismatch: {p}');spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def build_episode(ep,alias,payloads,d,h9,h7):
    d.mkdir();(d/'original_images').mkdir();(d/'images').mkdir();rows=[];m=len(ep['images']);ids=[f'i{i:03d}' for i in range(1,m+1)]
    req([i['image_id'] for i in ep['images']]==ids,'Image order mismatch');rounds=ep['rounds'];text=sum(len(r[k].encode('utf-8')) for r in rounds for k in ('user','assistant'))
    for im in ep['images']:
        iid=im['image_id'];raw=payloads[iid]
        with Image.open(io.BytesIO(raw)) as z:fmt=z.format;z.verify()
        req(fmt in ('JPEG','PNG','WEBP'),'Unsupported original format');ext={'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt];rel=f'original_images/{iid}.{ext}';(d/rel).write_bytes(raw)
        levels={'D':dict(bytes=0,sha256=None,asset=None,dimensions=None)}
        for state,size in [('L',128),('M',512)]:
            b,orig,dim=h9.encode(raw,size);req(state!='L' or (b,orig,dim)==h7.encode(raw),'H7 L parity mismatch');h=sha(b);asset=f'images/{h}.jpg';(d/asset).write_bytes(b);levels[state]=dict(bytes=len(b),sha256=h,asset=asset,dimensions=dim)
        rows.append(dict(image_id=iid,round_ids=im['round_ids'],asset=rel,sha256=sha(raw),bytes=len(raw),original_dimensions=orig,levels=levels))
    arms=[]
    for ss in itertools.product('DLM',repeat=m):
        a=''.join(ss);b=sum(im['levels'][s]['bytes'] for im,s in zip(rows,ss));arms.append(dict(allocation=a,memory_bytes=text+b,image_bytes=b))
    arms.sort(key=lambda r:(r['memory_bytes'],r['allocation']));counts=collections.Counter(a['memory_bytes'] for a in arms);costs=sorted(counts);span=costs[-1]-costs[0];req(span>0 and costs[0]==text and next(a['memory_bytes'] for a in arms if a['allocation']=='M'*m)==costs[-1],'Budget endpoint mismatch; do not silently relabel all-M maximum');ends=0;budgets=[]
    for j,c in enumerate(costs):
        ends+=counts[c];w=costs[j+1]-c if j+1<len(costs) else 0;budgets.append(dict(budget=c,end=ends,width=w))
    req(ends==3**m and sum(b['width'] for b in budgets)==span,'Budget accounting')
    calibration={i:['D'*m,'D'*j+'L'+'D'*(m-j-1),'D'*j+'M'+'D'*(m-j-1)] for j,i in enumerate(ids)}
    dump(d/'history.json',dict(episode_alias=alias,rounds=rounds,images=rows));dump(d/'allocations.json',arms);dump(d/'budgets.json',dict(span=span,nodes=budgets));dump(d/'calibration_states.json',calibration)
    # Check actual historical renderer for arbitrary image counts; don't store 3^m full prompts.
    q='__H11D3_SENTINEL__';req(h7.render(rounds,rounds,ids,q).endswith(q+'\nAnswer:'),'H7 renderer changed')
    return dict(episode_alias=alias,rounds=len(rounds),images=m,allocations=len(arms),unique_budget_nodes=len(costs),text_bytes=text,all_M_bytes=costs[-1],original_hashes=[r['sha256'] for r in rows],equal_L_M_payload_pairs=sum(r['levels']['L']['sha256']==r['levels']['M']['sha256'] for r in rows))

def packet(stage,selected):
    idx=[];template=[]
    with zipfile.ZipFile(stage/'evidence_annotation_packet.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for ep in selected:
            a=ep['episode_alias'];hist=read(stage/a/'history.json')
            for im in hist['images']:
                aid=a+'__'+im['image_id'];name='images/'+aid+Path(im['asset']).suffix;raw=(stage/a/im['asset']).read_bytes();req(sha(raw)==im['sha256'],'Image hash mismatch');z.writestr(name,raw)
                idx.append(dict(annotation_id=aid,asset=name,sha256=im['sha256'],dimensions=im['original_dimensions']))
                for slot in (1,2):template.append(dict(annotation_id=aid,slot=slot,status='',visible_fact='',evidence_location='',question='',reference_answer='',scoring_key=[]))
        z.writestr('image_index.json',json.dumps(idx,indent=2));z.writestr('annotation_template.json',json.dumps(template,indent=2));z.writestr('instructions.txt','For each original image, identify two distinct directly visible factual propositions before writing questions. Fill fixed slots; use ABSTAIN for unavailable facts. Record exact evidence location. No dialogue, external knowledge, model rewards, or future QA. No answer clues in the question. One to four scoring keys appearing verbatim in reference. Review independently before selecting the first valid slot. Do not revise after the review lock. Record annotation and review labor.\n')
    req(len(idx)==15 and len(template)==30,'Packet count mismatch')

def run(root,mode):
    rows,selected,sources=source_lock(root);design=protocol(selected);out=root/OUT
    if mode=='plan':print(json.dumps(dict(status='plan_only',selected=selected,limits=design['limits']),indent=2));return
    req(not out.exists(),'Output exists; preserve lock or use verify')
    h9=load_module('h9_scale_ref',root/'experiments/memgallery/h9/prepare_h9_quality_pool.py',H9_SHA);h7,h8=h9.helpers(root/'experiments/memgallery/h8')
    docs={name:read(root/'data/memgallery/data/dialog'/name,h) for name,h in sources.items()}
    from huggingface_hub import hf_hub_download
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'pool';stage.mkdir();records=[];paths=set()
        for r in selected:
            ep,_=h8.extract(docs[r['scenario']+'.json'],r);req(ep['episode_alias']==r['episode_alias'] and len(ep['rounds'])==r['rounds'] and len(ep['images'])==r['images'],'Extraction dimensions differ')
            data={}
            for im in ep['images']:
                p=im['source_path'];parts=PurePosixPath(p).parts;req(parts[:2]==('data','image') and r['scenario'] in parts and p not in paths,'Unapproved or duplicate image path');local(root/'data/memgallery',p);paths.add(p)
                raw=Path(hf_hub_download(repo_id=h9.REPO,repo_type='dataset',revision=h9.REVISION,filename=p)).read_bytes();cached=local(root/'data/memgallery',p)
                if cached.exists():req(cached.is_file() and cached.read_bytes()==raw,'Local image differs from pinned source')
                data[im['image_id']]=raw
            row=build_episode(ep,r['episode_alias'],data,stage/r['episode_alias'],h9,h7);records.append(row);print(row['episode_alias'],row['allocations'],row['unique_budget_nodes'],flush=True)
        orig=[h for r in records for h in r['original_hashes']];dup=[h for h,c in collections.Counter(orig).items() if c>1];req(len(orig)==15,'Image count mismatch')
        for name,obj in [('eligible_inventory.json',rows),('selected_episodes.json',selected),('design_protocol.json',design)]:dump(stage/name,obj)
        packet(stage,selected)
        summary=dict(protocol=PROTOCOL,status='evidence_packet_ready' if not dup else 'duplicate_content_review_required',episodes=records,limits=design['limits'],sources=sources,source_locks=dict(b2_summary=B2_SUM,b2_manifest=B2_MAN,h11d2_summary=D2_SUM,h11d2_manifest=D2_MAN,h7_inventory=H7_INV,split=SPLIT),packet_sha256=digest(stage/'evidence_annotation_packet.zip'),duplicate_original_hashes_within_pilot=dup,script_sha256=digest(Path(__file__)),raw_dialogue_files_opened=len(docs),target_qa_fields_used=0,validation_test_dialogue_files_opened=0,model_calls=0,reward_calls_authorized=0,context_certified=False)
        dump(stage/'summary.json',summary);dump(stage/'manifest.json',{p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob('*')) if p.is_file()});stage.rename(out)
    print(json.dumps(summary,indent=2))

def self_test(root,reference_dir=None):
    # Reference-only test can run outside the full repo; local self-test also exercises pinned H8 extraction.
    ref=Path(reference_dir) if reference_dir else root/'experiments/memgallery/h9'
    h9=load_module('h9_scale_test',ref/'prepare_h9_quality_pool.py',H9_SHA)
    if reference_dir:h7=load_module('h7_scale_test',ref/'prepare_h7_allocation_pools.py',h9.H7_HELPER_SHA);h8=None
    else:h7,h8=h9.helpers(root/'experiments/memgallery/h8')
    def row(j,m):return dict(episode_id=f'S::D{j}',scenario='S',session_id=f'D{j}',rounds=max(8,m),images=m,eligible=True,reasons=[],scenario_rank='x',episode_rank='x')
    inv=[row(j,m) for j,m in enumerate([2,3,3,5,7,8])];r,s=select(inv,{'S'},{'S::D1'});req(s==select(inv[::-1],{'S'},{'S::D1'})[1] and [x['images'] for x in s]==list(SIZES),'Selection test');req(protocol(s)['limits']['max_unique_reward_calls']==141,'Call cap')
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp)
        for r in s:
            a=r['episode_alias'];m=r['images'];rounds=[dict(round_id=f'r{j:03d}',user=f'user{j}',assistant=f'answer{j}',image_ids=[f'i{j:03d}'] if j<=m else []) for j in range(1,r['rounds']+1)];images=[dict(image_id=f'i{j:03d}',round_ids=[f'r{j:03d}']) for j in range(1,m+1)];ep=dict(episode_alias=a,rounds=rounds,images=images)
            if h8:
                doc={'human-annotated QAs':[{'answer':'QA_SENTINEL'}],'multi_session_dialogues':[dict(session_id=r['session_id'],dialogues=[dict(round=f"{r['session_id']}:{j}",user=f'user{j}',assistant=f'answer{j}',image_id=[f'IMG_{j}'] if j<=m else [],input_image=[f"../image/S/{r['session_id']}_IMG_{j}.png"] if j<=m else []) for j in range(1,r['rounds']+1)])]}
                ep,_=h8.extract(doc,r);req('QA_SENTINEL' not in json.dumps(ep) and len(ep['images'])==m,'H8 extraction or QA isolation')
            data={}
            for j,im in enumerate(ep['images']):
                b=io.BytesIO();Image.new('RGB',(800,400),(j*25,m*20,120)).save(b,format='PNG');data[im['image_id']]=b.getvalue()
            x=build_episode(ep,a,data,stage/a,h9,h7);req(x['allocations']==3**m and x['equal_L_M_payload_pairs']==0,'Grid test')
            b=read(stage/a/'budgets.json');req(b['nodes'][-1]['end']==3**m and sum(v['width'] for v in b['nodes'])==b['span'],'Budget test')
        packet(stage,s)
        with zipfile.ZipFile(stage/'evidence_annotation_packet.zip') as z: req(len(json.loads(z.read('image_index.json')))==15 and all('history' not in n for n in z.namelist()),'Packet isolation test')
    print('H11d.3a self-test passed: deterministic disjoint selection, 3/5/7-image grids, H7/H9 encoding and renderer, compact budget prefixes, evidence-only packet, call cap.'+(' Actual H8 extraction checked.' if h8 else ' H8 extraction not tested in reference-only mode.')+' No inference.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['self-test','plan','run','verify']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--reference-dir',type=Path);args=ap.parse_args();root=args.root.resolve()
    if args.command=='self-test':self_test(root,args.reference_dir)
    elif args.command=='verify':
        d=root/OUT;man=read(d/'manifest.json');actual={p.relative_to(d).as_posix():digest(p) for p in d.rglob('*') if p.is_file() and p.relative_to(d).as_posix()!='manifest.json'};req(man==actual,'Pool manifest mismatch');print(json.dumps(read(d/'summary.json'),indent=2))
    else:run(root,args.command)
if __name__=='__main__':main()
