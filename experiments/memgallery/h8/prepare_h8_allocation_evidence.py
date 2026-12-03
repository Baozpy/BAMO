#!/usr/bin/env python3
"""H8b: history-only allocation pool + structural evidence and comparison protocol. No inference."""
import argparse, hashlib, itertools, json, math, tempfile, zipfile, io
from pathlib import Path
from fractions import Fraction
import prepare_h7_allocation_pools as h7
from PIL import Image, __version__ as PIL_VERSION, features

PROTOCOL='bamo-h8-allocation-evidence-v1'
COHORT_SHA='1163d1564a6c9510dece992c611d8de8a2f392eeb88777acabdca04158e4f63f'
H7_SHA='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
SPLIT_SHA='f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d'
HELPER_SHA='202771d5ad6abd43eaaf72c1e61d64418ae42ed0e686f3cb34484f3fbe21c56b'
REPO='Ethan-Bei/Mem-Gallery'; REVISION='af912daba984e896e253016b7c7e334ef92c2a6f'
EXPECTED=[(22,3),(15,2),(15,2),(14,2),(10,2)]

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p,d=None):
    b=p.read_bytes(); require(d is None or sha(b)==d,'Hash mismatch: '+str(p)); return json.loads(b)
def dump(p,x): p.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def digest(p): return sha(p.read_bytes())
def fr(x): return {'numerator':x.numerator,'denominator':x.denominator}

def comparison_protocol():
    return dict(protocol='bamo-h8-probe-comparison-v1',scope='post-H7 session-disjoint original-train exploratory development; no target QA fields used before probe/reward locks',
        methods=['direct_generation','uniform_evidence','structured_evidence','allocation_discriminative'],
        requested_slots_per_episode_method=6, generation_calls_per_episode_method=1, planned_generation_calls=20, requested_probes=120,
        generation=dict(model=h7.MODEL,model_digest=h7.DIGEST,num_ctx=16384,num_predict=4096,temperature=0,seed=2026,think=False,retries=0, original_images=True),
        evaluation=dict(model=h7.MODEL,model_digest=h7.DIGEST,options=h7.OPTIONS,think=False,instruction=h7.INSTRUCTION,primary_reward='answer correctness only; two fixed binary criteria; uncertain remains interval',image_encoding='H7 thumbnail 128x128 RGB EXIF transpose LANCZOS JPEG quality 90; no upscale'),
        slots=dict(text_singleton=3,image_singleton=2,text_image_AND=1),
        candidates='all round text singletons; all original image singletons; text-image pairs with text round within one index of an image occurrence; same universe for three evidence-guided methods; direct generation receives the same slot type quotas without anchors',
        evidence='round = both user and assistant text, rubric must identify exact supported proposition; AND requires both modalities necessary, no text-only substitute or independent redundant evidence',
        selection=dict(order=['text_singleton']*3+['image_singleton']*2+['text_image_AND'],uniform='seeded SHA256 order without replacement within stratum',structured='greedy maximize new temporal-block coverage of evidence round(s), then minimize reuse of exact evidence units, then SHA256 order; no allocation reward or pair-weight access',allocation_discriminative='greedy maximize uncovered weighted allocation-pair separation across all earlier slots, then minimize exact unit reuse, then SHA256 order; no reward or target access',seed='BAMO-H8-evidence-v1',tie='lexicographic SHA256 of seed|episode|candidate ID, identical across three guided methods',no_replacement='no repeat evidence candidate within a method; stop if quota infeasible; no replacement for semantic rejection'),
        pair_weight='for each sorted distinct budget B, interval width / Bmax; distribute equally over unordered feasible pairs; singleton intervals contribute zero; terminal weight zero; normalize positive total to one per episode; report terminal separately',
        review='allocation/method-blind semantic review of every proposed question; same criteria as H7 plus quota/anchor compliance and AND member necessity; no reward access; exclude invalid/uncertain; deduplicate propositions within each method; across methods retain shared proposition attribution and score identical prompt+images once with cost attributed transparently; no replacement',
        analysis='report requested/generated/accepted/unique per method; structural coverage planned and accepted; weighted identical reward vector pair fraction and mean absolute contrast (on exact cells only, missing intervals reported); compare equal-effective-probe-count sensitivity with deterministic hash subsample; macro equal scenario weight, all five sessions including zero yields; target protocol lock before accessing target QA fields; no test',
        caveat='structural coverage is a surrogate, not measured reward or target transfer. H8c must lock actual evidence schedules and prompt text before generation; no post-output changes.')

def validate(root,cohort,prior,split):
    require(digest(Path(h7.__file__))==HELPER_SHA,'H7 helper changed')
    s=read(root/cohort/'summary.json',COHORT_SHA); old=read(root/prior/'summary.json',H7_SHA); sp=read(root/split,SPLIT_SHA)
    require(s['status']=='h8_development_sessions_locked' and s['model_calls']==0 and s['raw_dialogue_files_opened']==0,'Invalid H8 lock')
    for name,h in s['output_hashes'].items(): require(name in ('inventory.json','selected_episodes.json') and digest(root/cohort/name)==h,'H8 output lock changed')
    selected=read(root/cohort/'selected_episodes.json'); require(selected==s['selected_episodes'],'Selected list changed')
    require([(r['rounds'],r['images']) for r in selected]==EXPECTED,'Cohort dimensions changed')
    require([r['episode_alias'] for r in selected]==[f'h8ep{i:02d}' for i in range(1,6)],'Aliases changed')
    require(len({r['scenario'] for r in selected})==5 and set(r['scenario'] for r in selected)==set(old['new_train_scenarios']),'Scenario set changed')
    require(not set(r['episode_id'] for r in selected)&set(s['excluded_h7_episodes']),'H7 overlap')
    require(sp['revision']==REVISION,'Dataset revision changed')
    require(all(sp['membership'][r['scenario']]=='train' for r in selected),'Non-train episode')
    require(all(old['source_hashes'][r['scenario']+'.json']==sp['hashes'][r['scenario']+'.json'] for r in selected),'Source lock mismatch')
    return selected,old['source_hashes']

def extract(doc,row):
    sc,sid=row['scenario'],row['session_id']; matches=[s for s in doc['multi_session_dialogues'] if s['session_id']==sid]; require(len(matches)==1,'Session missing/duplicate')
    rounds=[]; images={}; rmap={}; imap={}
    for i,r in enumerate(matches[0]['dialogues'],1):
        rid=r['round']; require(isinstance(rid,(str,int)) and rid not in rmap,'Invalid round ID'); ra=f'r{i:03d}'; rmap[rid]=ra
        ids,paths=r.get('image_id',[]),r.get('input_image',[])
        require(isinstance(ids,list) and isinstance(paths,list) and len(ids)==len(paths)==len(set(ids)),'Invalid image mapping')
        require(all(isinstance(r[k],str) for k in ('user','assistant')),'Invalid text')
        for iid,p in zip(ids,paths):
            require(isinstance(iid,str) and isinstance(p,str),'Invalid image ID/path')
            if p.startswith('../image/'): p='data/image/'+p[len('../image/'):]
            parts=p.split('/'); require(len(parts)==4 and parts[:3]==['data','image',sc] and parts[3].startswith(sid+'_IMG_') and all(x not in ('','.','..') for x in parts) and not any(c in p for c in '\\:%?#') and not any(ord(c)<32 for c in p),'Unexpected image source '+p)
            if iid not in imap: imap[iid]=f'i{len(imap)+1:03d}'; images[iid]=dict(image_id=imap[iid],source_path=p,round_ids=[])
            require(images[iid]['source_path']==p,'Inconsistent image path'); images[iid]['round_ids'].append(ra)
        rounds.append(dict(round_id=ra,user=r['user'],assistant=r['assistant'],image_ids=[imap[x] for x in ids]))
    require((len(rounds),len(images))==(row['rounds'],row['images']),'History dimensions mismatch')
    require(len({x['source_path'] for x in images.values()})==len(images),'Repeated source asset under distinct IDs')
    return dict(episode_alias=row['episode_alias'],rounds=rounds,images=list(images.values())),dict(round_alias_map=[{'source_round':r,'alias':a} for r,a in rmap.items()],image_alias_map=imap)

def structural(ep,payloads,out):
    out.mkdir(); (out/'original_images').mkdir(); (out/'images').mkdir(); (out/'prefixes').mkdir()
    rounds=ep['rounds']; images=[]; meta={}
    for im in ep['images']:
        iid=im['image_id']; raw=payloads[iid]
        with Image.open(io.BytesIO(raw)) as z: fmt=z.format; z.verify()
        require(fmt in ('JPEG','PNG','WEBP'),'Unsupported original image')
        ext={'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt]; rel=f'original_images/{iid}.{ext}'; (out/rel).write_bytes(raw)
        low,osize,lsize=h7.encode(raw); h=sha(low); (out/'images'/f'{h}.jpg').write_bytes(low)
        images.append(dict(image_id=iid,round_ids=im['round_ids'],asset=rel,sha256=sha(raw),bytes=len(raw)))
        meta[iid]=dict(image_id=iid,original_sha256=sha(raw),original_bytes=len(raw),original_dimensions=osize,low_sha256=h,low_bytes=len(low),low_dimensions=lsize)
    bs=h7.blocks(rounds); arms=[]
    for t,v in h7.masks(len(images)):
        kept=[r for bit,block in zip(t,bs) if bit=='1' for r in block]; avail=[im['image_id'] for bit,im in zip(v,images) if bit=='L']
        u=sum(len(r['user'].encode()) for r in kept); a=sum(len(r['assistant'].encode()) for r in kept); b=sum(meta[i]['low_bytes'] for i in avail)
        arms.append(dict(allocation=t+':'+v,memory_bytes=u+a+b,user_bytes=u,answer_bytes=a,image_bytes=b,retained_rounds=len(kept),total_rounds=len(rounds),kept_rounds=[r['round_id'] for r in kept],image_ids=avail,image_hashes=[meta[i]['low_sha256'] for i in avail]))
    arms.sort(key=lambda a:(a['memory_bytes'],a['allocation'])); require(arms[0]['memory_bytes']==0 and arms[-1]['allocation']=='111:'+'L'*len(images),'Budget endpoints')
    units=[r['round_id'] for r in rounds]+[im['image_id'] for im in images]; X=[]
    for j,a in enumerate(arms):
        aid=a['arm_id']=f'A{j:02d}'; kept=[r for r in rounds if r['round_id'] in a['kept_rounds']]
        prefix=h7.render(rounds,kept,a['image_ids'],'__H8_QUESTION__'); require(prefix.endswith('Evaluation question: __H8_QUESTION__\nAnswer:'),'Renderer changed'); (out/'prefixes'/f'{aid}.txt').write_bytes(prefix.removesuffix('__H8_QUESTION__\nAnswer:').encode())
        X.append([int(i in a['kept_rounds'] or i in a['image_ids']) for i in units])
    B=sorted({a['memory_bytes'] for a in arms}); bmax=B[-1]; require(bmax>0,'Zero max budget')
    W={p:Fraction(0) for p in itertools.combinations(range(len(arms)),2)}; budgets=[]
    for k,b in enumerate(B):
        feasible=[i for i,a in enumerate(arms) if a['memory_bytes']<=b]; pairs=list(itertools.combinations(feasible,2)); width=B[k+1]-b if k+1<len(B) else 0
        mass=Fraction(width,bmax)
        if pairs:
            for p in pairs: W[p]+=mass/len(pairs)
        budgets.append(dict(budget=b,width=width,weight=fr(mass),feasible=[arms[i]['arm_id'] for i in feasible],pair_count=len(pairs)))
    total=sum(W.values()); require(total>0,'No positive pair mass')
    weights=[dict(a=arms[i]['arm_id'],b=arms[j]['arm_id'],weight=fr(w/total)) for (i,j),w in W.items()]
    require(sum(Fraction(**r['weight']) for r in weights)==1,'Pair normalization failed')
    pos={p for p,w in W.items() if w>0}; require(all(X[i]!=X[j] for i,j in W),'Identical structural arms')
    # Fixed candidate universe; text-image anchors use only occurrence positions, not QA/rewards.
    C=[]
    for u in units:
        C.append(dict(candidate_id=u,kind='text_singleton' if u.startswith('r') else 'image_singleton',units=[u]))
    for im in images:
        for r in rounds:
            if any(abs(int(r['round_id'][1:])-int(rr[1:]))<=1 for rr in im['round_ids']): C.append(dict(candidate_id=r['round_id']+'+'+im['image_id'],kind='text_image_AND',units=[r['round_id'],im['image_id']]))
    for c in C:
        col=[units.index(i) for i in c['units']]; c['availability']=[int(all(x[j] for j in col)) for x in X]
    require(all(sum(c['kind']==k for c in C)>=n for k,n in [('text_singleton',3),('image_singleton',2),('text_image_AND',1)]),'Candidate quota infeasible')
    for name,obj in [('history.json',dict(episode_alias=ep['episode_alias'],rounds=rounds,images=images)),('allocations.json',arms),('image_manifest.json',list(meta.values())),('evidence_matrix.json',dict(arm_ids=[a['arm_id'] for a in arms],unit_ids=units,X=X)),('budgets.json',budgets),('pair_weights.json',weights),('candidate_evidence.json',C)]: dump(out/name,obj)
    return dict(episode_alias=ep['episode_alias'],rounds=len(rounds),images=len(images),arms=len(arms),units=len(units),matrix_entries=len(arms)*len(units),all_pairs=len(W),positive_weight_pairs=len(pos),zero_weight_pairs=len(W)-len(pos),unique_unit_signatures=len(set(zip(*X))),unique_budgets=len(B),budget_max=bmax,raw_pair_mass=fr(total),candidate_counts={k:sum(c['kind']==k for c in C) for k in ('text_singleton','image_singleton','text_image_AND')},low_image_bytes=sum(x['low_bytes'] for x in meta.values()))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--cohort',type=Path,default=Path('results/memgallery/h8_development_cohort_v1'));p.add_argument('--prior',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2'));p.add_argument('--split',type=Path,default=Path('results/memgallery/structural_audit/scenario_split.json'));p.add_argument('--data',type=Path,default=Path('data/memgallery'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_allocation_evidence_v1'));p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    root=a.root.resolve(); selected,hashes=validate(root,a.cohort,a.prior,a.split); out=root/a.output; require(not out.exists(),'Output exists; no overwrite'); eps=[]; paths=[]
    for r in selected:
        name=r['scenario']+'.json'; ep,aliases=extract(read(root/a.data/'data/dialog'/name,hashes[name]),r); eps.append((ep,aliases)); paths.extend(im['source_path'] for im in ep['images'])
    require(len(paths)==len(set(paths))==11,'Expected exactly 11 unique originals')
    if a.plan:
        print(json.dumps(dict(episodes=selected,original_image_paths=paths,planned_arms=72,planned_matrix_entries=1268,planned_pairs=484,model_calls=0),indent=2)); return
    from huggingface_hub import hf_hub_download
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'lock';stage.mkdir(); rows=[]
        for ep,aliases in eps:
            payloads={}
            for im in ep['images']:
                raw=Path(hf_hub_download(repo_id=REPO,repo_type='dataset',revision=REVISION,filename=im['source_path'])).read_bytes(); local=root/a.data/im['source_path']
                if local.exists(): require(local.is_file() and local.read_bytes()==raw,'Local original differs from pinned source: '+str(local))
                payloads[im['image_id']]=raw
            epout=stage/ep['episode_alias']; rows.append(structural(ep,payloads,epout)); dump(epout/'source_map.json',dict(**aliases,images=ep['images'])); print(rows[-1],flush=True)
        dump(stage/'comparison_protocol.json',comparison_protocol()); dump(stage/'episode_index.json',selected)
        files={f.relative_to(stage).as_posix():digest(f) for f in sorted(stage.rglob('*')) if f.is_file()};dump(stage/'manifest.json',files)
        summary=dict(protocol=PROTOCOL,status='h8_allocation_evidence_locked',scope='original train; only selected session fields used; whole raw scenario JSON parsed; target QA fields ignored; no validation/test access',cohort_sha256=COHORT_SHA,h7_cohort_sha256=H7_SHA,split_sha256=SPLIT_SHA,source_hashes=hashes,repo=REPO,revision=REVISION,script_sha256=digest(Path(__file__)),helper_sha256=HELPER_SHA,comparison_protocol_sha256=files['comparison_protocol.json'],manifest_sha256=digest(stage/'manifest.json'),manifest_files=len(files),pillow=PIL_VERSION,jpeg_version=features.version_codec('jpg'),episodes=rows,totals={k:sum(r[k] for r in rows) for k in ('rounds','images','arms','units','matrix_entries','all_pairs','positive_weight_pairs','zero_weight_pairs')},model_calls=0,raw_dialogue_files_opened=5,target_qa_fields_used=0,validation_test_dialogue_files_opened=0)
        require(summary['totals']['arms']==72 and summary['totals']['all_pairs']==484 and summary['totals']['matrix_entries']==1268,'Unexpected total inventory');dump(stage/'summary.json',summary);stage.rename(out)
    print(json.dumps(summary,indent=2))

def self_test():
    require(digest(Path(h7.__file__))==HELPER_SHA,'Helper changed')
    z=io.BytesIO(); Image.new('RGB',(200,100),'red').save(z,format='PNG'); raw=z.getvalue()
    row=dict(scenario='S',session_id='D1',episode_alias='h8ep01',rounds=6,images=2)
    doc={'human-annotated QAs':[{'answer':'QA_DO_NOT_EXPORT'}],'multi_session_dialogues':[{'session_id':'D1','dialogues':[{'round':f'D1:{i}','user':'secret'+str(i),'assistant':'answer'+str(i),'image_id':[f'D1:IMG_{i:03d}'] if i in (1,4) else [],'input_image':[f'../image/S/D1_IMG_{i:03d}.png'] if i in (1,4) else []} for i in range(1,7)]}]}
    ep,_=extract(doc,row); require('QA_DO_NOT_EXPORT' not in json.dumps(ep),'QA leakage')
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/'pool'; s=structural(ep,{i['image_id']:raw for i in ep['images']},out); require(s['arms']==14 and s['all_pairs']==91 and s['matrix_entries']==112,'Inventory self-test')
        require('secret' not in (out/'prefixes/A00.txt').read_text() and 'Historical image IDs: i001' in (out/'prefixes/A00.txt').read_text(),'Discarded text leakage')
        out2=Path(d)/'again'; structural(ep,{i['image_id']:raw for i in ep['images']},out2); require({f.relative_to(out):digest(f) for f in out.rglob('*') if f.is_file()}=={f.relative_to(out2):digest(f) for f in out2.rglob('*') if f.is_file()},'Nondeterministic build')
    print('H8b self-test passed: locked H7 helper, structural inventory, pair weights, no QA export, prefix isolation, deterministic build. No inference.')

if __name__=='__main__': main()
