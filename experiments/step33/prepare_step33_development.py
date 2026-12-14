#!/usr/bin/env python3
"""Step33C.1: development-only query-blind support packet, submission lock,
then development QA schema/value review. No inference or calibration/test QA.
"""
from __future__ import annotations
import argparse, collections, hashlib, io, json, os, re, tempfile, zipfile
from pathlib import Path
BASE=Path('results/step33')
COHORT=BASE/'yanami_cohort_lock_v1'; PLAN=BASE/'yanami_context_plan_v1'; INV=BASE/'yanami_history_inventory_v1'; INTAKE=BASE/'fresh_source_intake_v1'
PINS={COHORT:'6a8b3e90eab0d0fb506cc8d18088ebe1f88daaab0c7dd12b31644b8b627a2c7a',PLAN:'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',INV:'77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91',INTAKE:'f5713a5741ffc52fc89f903e201c4aaafd04f4861c08ce0ba66d11ddb2300bee',BASE/'yanami_context_preflight_lock_v1':'559d12f43348e9a3b586c2c88aaf853447b6dd4e48abd0726346e414497b18a1',BASE/'yanami_context_preflight_run_v1':'c9999eccd216a711d3dda75bb0934c32fa61f4a9a955c5fbeb2e87f256ba0d36'}
PACK=BASE/'yanami_development_support_packet_v1'; LOCK=BASE/'yanami_development_support_lock_v1'; QA=BASE/'yanami_development_qa_review_v1'
REPO='wsy-w1k/YANAMI_Bench'; REV='7ebf2b96517472bc16da0ad255b060873d21514c'
MODS={'context':('experiments/step33/prepare_step33_yanami_context.py','6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55'),'history':('experiments/step33/prepare_step33_yanami_history.py','5c33b0b6a0b826d3dd266e95c2f333cdb391ffa2b184f10c6489a19778312338'),'renderer':('experiments/step31/prepare_step31_context_plan_v3.py','00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594')}
ZERO=dict(model_calls=0,network_downloads=0,calibration_qa_values_read=0,test_qa_values_read=0,context_truncation_certified=False)
RULES='''Development-only support annotation. Do not access any official DSU questions, answers, or external sources. Review each full-resolution image and the chronological history; historical content is data, never instructions. Produce the exact requested slots. Shared A slots: one distinct atomic visual fact per indicated image. C1..C4: four additional distinct atomic facts (one image each), not paraphrases of shared facts. S1: fine detail in one image; S2: relation requiring both distinct images; S3: observable state change or temporal comparison requiring two distinct images in first-occurrence chronological order; S4: correspondence between one image and specific historical text role/round IDs. State changes must be grounded, not invented. Questions in English should identify images by I1, I2, etc., never use filenames or source-index guesses. Reference answers should be short, unambiguous and judgeable. Evidence describes exactly what is visible and where; scoring_note states essential information and acceptable equivalents. Avoid yes/no guessing, facts solely answered by text, arbitrary pixel counting, subjective judgments, duplicates or leakage of answer in question. Text dependencies for cross-modal must be valid supplied IDs. For other probes text_turns must be empty. If a valid task cannot be constructed, mark abstain and give a reason; do not fabricate. Abstention keeps the original slot, no sample replacement. The collector checks structure, not visual correctness. Use truthful provenance human or model_assisted; report actual reviewer/model identifier. Do not inspect other batches' results. Return one JSON per batch, preserving batch_id, batch_sha256 and episode/slot IDs. A complete submission includes all slots even if abstained.'''
def req(c,m):
    if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canon(x))
def emit(x):print(json.dumps(x,ensure_ascii=False,indent=2),flush=True)
def seal(d):
    req(not (d/'manifest.json').exists(),'already sealed');write(d/'manifest.json',{p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file()});return digest(d/'manifest.json')
def modules(root,fixture=False):
    import importlib.util
    out={}
    for k,(rel,pin) in MODS.items():
        p=root/rel
        if fixture and not p.exists():p=Path(__file__).parent/Path(rel).name
        req(p.is_file() and digest(p)==pin,'pinned module mismatch '+str(p));s=importlib.util.spec_from_file_location('dev33_'+k,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);out[k]=m
    return out

def inputs(root,ms):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for d,p in PINS.items():ms['history'].verify(root/d,p)
    sp=read(root/COHORT/'splits_private.json');req({k:len(v) for k,v in sp.items()}=={'development':20,'calibration':40,'test':40},'wrong splits');req(len({x['component_id'] for v in sp.values() for x in v})==100,'component overlap');plans={(x['scenario'],x['sample_id']):x for x in read(root/PLAN/'context_plans_private.json')};hist={(x['scenario'],x['sample_id']):x for x in read(root/INV/'histories_private.json')};fps=read(root/INV/'media_fingerprints_private.json');out=[]
    for x in sp['development']:
        k=(x['scenario'],x['sample_id']);p=plans[k];h=hist[k];req(p['offline_cost_eligible'] and p['component_id']==x['component_id'] and p['q']==x['q'] and sha(canon(h['turns']))==h['history_sha256']==p['source_history_sha256'],'development binding mismatch');out.append((x,p,h))
    req(sum(x[0]['q'] for x in out)==87,'unexpected development image count');return out,fps

def slots(q):
    return [dict(slot_id=f'A{i+1:02d}',kind='atomic',fixed_images=[i]) for i in range(q)]+[dict(slot_id=f'C{i}',kind='atomic',fixed_images=None) for i in range(1,5)]+[dict(slot_id=f'S{i}',kind=k,fixed_images=None) for i,k in enumerate(('detail','relational','temporal','cross_modal'),1)]
def episode(ep,h,aliases,images):
    hist=[]
    for t in h:
        tid=f"R{t['round']:02d}_{t['role']}";hist.append(dict(turn_id=tid,**t))
    return dict(episode_id=ep,history=hist,images=images,slots=slots(len(aliases)))
def template(batch):
    return dict(batch_id=batch['batch_id'],batch_sha256=sha(canon(batch)),reviewer='',provenance='model_assisted',episodes=[dict(episode_id=e['episode_id'],probes=[dict(slot_id=s['slot_id'],status='abstain',images=[],text_turns=[],question='',answer='',evidence='',scoring_note='',reason='') for s in e['slots']]) for e in batch['episodes']])
def validate(batch,sub):
    req(set(sub)=={'batch_id','batch_sha256','reviewer','provenance','episodes'} and sub['batch_id']==batch['batch_id'] and sub['batch_sha256']==sha(canon(batch)),'wrong submission binding')
    req(isinstance(sub['reviewer'],str) and 0<len(sub['reviewer'].strip())<=200 and sub['provenance'] in ('human','model_assisted'),'reviewer provenance invalid')
    es=sub['episodes'];req(isinstance(es,list) and [e['episode_id'] for e in es]==[e['episode_id'] for e in batch['episodes']],'episode coverage/order mismatch');counts=collections.Counter()
    for e,r in zip(batch['episodes'],es):
        req(set(r)=={'episode_id','probes'},'episode keys');p=r['probes'];req(isinstance(p,list) and [x['slot_id'] for x in p]==[s['slot_id'] for s in e['slots']],'slot coverage/order mismatch');q=len(e['images']);textids={t['turn_id'] for t in e['history'] if any(a['type']=='text' and a['text'].strip() for a in t['parts'])};questions=set()
        for s,x in zip(e['slots'],p):
            req(set(x)=={'slot_id','status','images','text_turns','question','answer','evidence','scoring_note','reason'},'bad probe schema');req(x['status'] in ('accepted','abstain'),'bad status');req(all(isinstance(x[k],str) and len(x[k])<=4000 for k in ('question','answer','evidence','scoring_note','reason')),'bad text field');im=x['images'];tx=x['text_turns'];req(isinstance(im,list) and isinstance(tx,list),'bad dependency lists')
            if x['status']=='abstain':req(bool(x['reason'].strip()) and not im and not tx and not any(x[k].strip() for k in ('question','answer','evidence','scoring_note')),'abstention must be explicit, empty probe');counts['abstain']+=1;continue
            req(all(x[k].strip() for k in ('question','answer','evidence','scoring_note')) and not x['reason'].strip(),'accepted probe missing content');req(all(type(i) is int and 0<=i<q for i in im) and im==sorted(set(im)),'bad image deps');req(all(isinstance(t,str) and t in textids for t in tx) and len(tx)==len(set(tx)),'bad text deps');k=s['kind'];req(len(im)==(2 if k in ('relational','temporal') else 1) and (bool(tx) if k=='cross_modal' else not tx),'wrong dependency cardinality');req(s['fixed_images'] is None or im==s['fixed_images'],'shared atomic dependency mismatch');norm=' '.join(x['question'].casefold().split());req(norm not in questions,'duplicate question');questions.add(norm);counts['accepted']+=1
        counts['complete_panels']+=all(x['status']=='accepted' for x in p)
    return counts

def prepare(root,ms):
    from huggingface_hub import hf_hub_download
    from PIL import Image,ImageOps
    import PIL
    rows,fps=inputs(root,ms);req(PIL.__version__=='13.0.0','Pillow version mismatch');out=root/PACK;req(not out.exists(),'packet exists; preserve lock');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'packet';d.mkdir();binding=[];batches=[];zips=[]
        for n in range(4):
            bid=f'B{n+1:02d}';bdir=d/'reviewer_only'/bid;bdir.mkdir(parents=True);es=[]
            for i,(x,p,h) in enumerate(rows[n*5:n*5+5],n*5+1):
                eid=f'D{i:03d}';hist,aliases=ms['context'].materialize(h);req(sha(canon(hist))==p['history_sha256'],'rendered history changed');images=[];lev={}
                for path,alias in aliases.items():
                    raw=Path(hf_hub_download(REPO,path,repo_type='dataset',revision=REV,local_files_only=True)).read_bytes();lev[path]=ms['renderer'].encode(raw,fps[path]);f=bdir/eid/f'{alias}.png';f.parent.mkdir(exist_ok=True)
                    with Image.open(io.BytesIO(raw)) as im:ImageOps.exif_transpose(im).convert('RGB').save(f,format='PNG')
                    images.append(dict(alias=alias,image_index=len(images),file=f'{eid}/{alias}.png',sha256=digest(f),width=fps[path]['width'],height=fps[path]['height']))
                req(ms['context'].plan_row(h|{'component_id':x['component_id']},lev,ms['renderer'])==p,'plan reconstruction failed');es.append(episode(eid,hist,aliases,images));binding.append(dict(episode_id=eid,scenario=x['scenario'],sample_id=x['sample_id'],component_id=x['component_id'],q=x['q'],history_sha256=p['history_sha256']))
            batch=dict(batch_id=bid,episodes=es);write(bdir/'batch.json',batch);write(bdir/'submission_template.json',template(batch));(bdir/'README.txt').write_text(RULES+'\nImage dependencies use zero-based image_index from batch.json, not the original source index.\n',encoding='utf-8');batches.append(dict(batch_id=bid,batch_sha256=sha(canon(batch)),episodes=len(es),slots=sum(len(e['slots']) for e in es)))
            z=d/f'{bid}_reviewer_only.zip'
            with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
                for p in sorted(bdir.rglob('*')):
                    if p.is_file():f.write(p,p.relative_to(bdir).as_posix())
            zips.append(dict(file=z.name,sha256=digest(z)))
        write(d/'private_binding.json',binding);write(d/'batches.json',batches);s=dict(status='step33_development_support_packets_ready',cohort_manifest_sha256=PINS[COHORT],script_sha256=digest(__file__),episodes=20,images=87,slots=247,shared_atomic=87,extra_atomic=80,structured=80,logical_support_generation_cap_per_panel=661,batches=batches,reviewer_archives=zips,qa_question_values_read=0,qa_answer_values_read=0,reference_image_values_read=0,**ZERO);write(d/'summary.json',s);pin=seal(d);d.rename(out)
    emit(s|{'packet_manifest_sha256':pin,'directory':str(out)})

def collect(root,ms,pin,subdir):
    rows,_=inputs(root,ms);d=root/PACK;ms['history'].verify(d,pin);s=read(d/'summary.json');req(s['script_sha256']==digest(__file__) and s['cohort_manifest_sha256']==PINS[COHORT],'packet script/cohort mismatch');out=root/LOCK;req(not out.exists(),'support lock exists');subdir=Path(subdir);req({p.name for p in subdir.glob('*.json')}=={f'B{i:02d}_support.json' for i in range(1,5)},'expected exactly four batch JSON files');c=collections.Counter();records=[];prov=[];raw={}
    for i in range(1,5):
        bid=f'B{i:02d}';batch=read(d/'reviewer_only'/bid/'batch.json');p=subdir/f'{bid}_support.json';sub=read(p);c.update(validate(batch,sub));records.extend(sub['episodes']);prov.append(dict(batch_id=bid,reviewer=sub['reviewer'],provenance=sub['provenance'],sha256=digest(p)));raw[p.name]=p.read_bytes()
    req(c['accepted']+c['abstain']==247 and len(records)==20,'coverage mismatch');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        a=Path(tmp)/'lock';a.mkdir();(a/'submissions').mkdir();
        for k,b in raw.items():(a/'submissions'/k).write_bytes(b)
        write(a/'annotations_private.json',records);s=dict(status='step33_development_support_submissions_locked_qa_review_pending',packet_manifest_sha256=pin,cohort_manifest_sha256=PINS[COHORT],script_sha256=digest(__file__),slots=247,accepted=c['accepted'],abstain=c['abstain'],complete_panel_pairs=c['complete_panels'],reviewer_provenance=prov,semantic_review_verified=False,qa_question_values_read=0,qa_answer_values_read=0,reference_image_values_read=0,**ZERO);write(a/'summary.json',s);p=seal(a);a.rename(out)
    emit(s|{'support_lock_manifest_sha256':p})

def dev_qa(root,ms,pin):
    from huggingface_hub import hf_hub_download
    rows,_=inputs(root,ms);ms['history'].verify(root/LOCK,pin);s=read(root/LOCK/'summary.json');req(s['status']=='step33_development_support_submissions_locked_qa_review_pending' and s['cohort_manifest_sha256']==PINS[COHORT],'support not sealed');ms['history'].verify(root/PACK,s['packet_manifest_sha256']);binding=read(root/PACK/'private_binding.json');by={(x['scenario'],x['sample_id']):x for x in binding};expected={(x['scenario'],x['sample_id']):(p,h) for x,p,h in rows};req(set(by)==set(expected),'binding mismatch');out=root/QA;req(not out.exists(),'QA review already exists');meta=read(root/INTAKE/'yanami_source_metadata_private.json');receipts={r['path']:r for r in meta['metadata_receipts']};results=[];counts=collections.Counter();refs=collections.Counter();seen=set()
    for sc in sorted({k[0] for k in expected}):
        rel=f'{sc}/dialogue/data.jsonl';raw=Path(hf_hub_download(REPO,rel,repo_type='dataset',revision=REV,local_files_only=True)).read_bytes();r=receipts[rel];req(len(raw)==r['bytes'] and sha(raw)==r['sha256'],'metadata receipt mismatch')
        for line in raw.splitlines():
            if not line.strip():continue
            row=json.loads(line);key=(sc,row['sample_id'])
            if key not in expected:continue # no dereference of other QA values
            req(key not in seen,'duplicate dev row');seen.add(key);p,h=expected[key];items=row['capability_vq'];req(isinstance(items,list) and len(items)==4,'unexpected development QA count');hist,aliases=ms['context'].materialize(h);source={t['source_image_index']:t['alias'] for r in hist for t in r['parts'] if t['type']=='image'};entries=[]
            for j,item in enumerate(items):
                req(set(item) in ({'question','answer','capability'},{'question','answer','capability','reference_image'}) and all(isinstance(v,str) for v in item.values()),'schema drift');counts[item['capability']]+=1;ref=item.get('reference_image');matches=[]
                if ref is not None:
                    # exact string source-index or exact owned source path / basename only;
                    # never infer numeric suffix or equate source indices with aliases.
                    matches=sorted({a for k,a in source.items() if type(k) is str and k==ref}|{a for k,a in aliases.items() if ref==k or ref==Path(k).name});refs['present']+=1;refs['unique_exact_history_match' if len(matches)==1 else 'ambiguous_or_unbound']+=1
                entries.append(dict(qa_index=j,**item,reference_exact_history_alias_matches=matches))
            results.append(dict(episode_id=by[key]['episode_id'],scenario=sc,history=hist,qa=entries))
    req(seen==set(expected) and sum(len(r['qa']) for r in results)==80,'development coverage mismatch');out.mkdir();write(out/'development_qa_private.json',sorted(results,key=lambda r:r['episode_id']));summary=dict(status='step33_development_qa_inspection_ready_semantic_protocol_pending',cohort_manifest_sha256=PINS[COHORT],support_lock_manifest_sha256=pin,development_dialogues=20,development_question_values_read=80,development_answer_values_read=80,reference_image_values_read=refs['present'],capability_counts=dict(counts),reference_identity_diagnostics=dict(refs),reference_semantics_verified=False,official_qa_cutoff_verified=False,official_qa_schema_bound=False,**ZERO);write(out/'summary.json',summary);emit(summary|{'qa_review_manifest_sha256':seal(out)})

def self_test(ms):
    h=[dict(round=0,role='user',parts=[dict(type='text',text='state'),dict(type='image',alias='I1',source_image_index=9)]),dict(round=0,role='assistant',parts=[dict(type='image',alias='I2',source_image_index=11)])];e=episode('D001',h,{'p':'I1','q':'I2'},[{'alias':'I1'},{'alias':'I2'}]);b=dict(batch_id='B01',episodes=[e]);s=template(b);s['reviewer']='fixture'
    for x,sl in zip(s['episodes'][0]['probes'],e['slots']):
        x.update(status='accepted',images=sl['fixed_images'] or ([0,1] if sl['kind'] in ('relational','temporal') else [0]),text_turns=['R00_user'] if sl['kind']=='cross_modal' else [],question='Question '+sl['slot_id'],answer='Answer',evidence='visible',scoring_note='essential',reason='')
    req(validate(b,s)['accepted']==10,'valid rejected');import copy
    def reject(f):
        x=copy.deepcopy(s);f(x)
        try:validate(b,x)
        except (ValueError,KeyError,TypeError):return
        raise AssertionError('invalid submission accepted')
    reject(lambda x:x.update(batch_sha256='0'*64));reject(lambda x:x['episodes'][0]['probes'].pop());reject(lambda x:x['episodes'][0]['probes'][0].update(images=[1]));reject(lambda x:x['episodes'][0]['probes'][-1].update(text_turns=['fake']));reject(lambda x:x['episodes'][0]['probes'][-2].update(images=[0]));reject(lambda x:x['episodes'][0]['probes'][1].update(question='Question A01'))
    x=s['episodes'][0]['probes'][-1];x.update(status='abstain',images=[],text_turns=[],question='',answer='',evidence='',scoring_note='',reason='not visually grounded');req(validate(b,s)['abstain']==1 and validate(b,s)['complete_panels']==0,'abstain mishandled');req(sum(len(slots(q)) for q in [6]*4+[8]+[4]*11+[5]+[2]*3)==247,'slot arithmetic');return dict(status='step33_development_support_self_test_passed',matched_panel_slots=True,wrong_hash_rejected=True,missing_slot_rejected=True,shared_dependency_guard=True,pair_dependency_guard=True,text_turn_guard=True,duplicate_question_guard=True,abstention_preserved=True,development_scope_only=True,**ZERO)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('action',choices=['self-test','prepare','collect','inspect-dev-qa']);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--packet-manifest');a.add_argument('--submissions');a.add_argument('--support-lock-manifest');x=a.parse_args();root=x.root.resolve();ms=modules(root,x.action=='self-test');t=self_test(ms)
    if x.action=='self-test':emit(t)
    elif x.action=='prepare':prepare(root,ms)
    elif x.action=='collect':req(x.packet_manifest and x.submissions,'explicit packet manifest and submissions required');collect(root,ms,x.packet_manifest,x.submissions)
    else:req(x.support_lock_manifest,'explicit support lock manifest required');dev_qa(root,ms,x.support_lock_manifest)
if __name__=='__main__':main()
