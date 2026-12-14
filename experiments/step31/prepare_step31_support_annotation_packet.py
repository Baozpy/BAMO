#!/usr/bin/env python3
"""Step31D.1: export blinded, image-only support annotation packets.
No model calls, history reads, official QA reads, or reward authorization.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, json, os, struct, tempfile, warnings, zipfile
from pathlib import Path
from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

BASE=Path('results/step31')
COHORT=BASE/'worldmemarena_cohort_lock_v1'
OUT=BASE/'worldmemarena_support_annotation_packet_v1'
COHORT_PIN='428e079450dcef40ed9614f6652b055d4b658aaae6f93e5b71ad8c92c3328781'
COHORT_SCRIPT='b357c8c743fde51943715f8fd90b10f4b704f36b0652894c5cccad9c4f2470ba'
PLAN_SCRIPT='00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'
MEDIA_PIN='9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0'
BATCH_SIZE=30
ZERO=dict(model_calls=0,support_calls_authorized=0,official_qa_calls_authorized=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,annotation_gate_passed=False)
INSTRUCTIONS='''STEP31D.1 — IMAGE-ONLY SUPPORT ANNOTATION

For each blinded image, provide exactly one independently verifiable atomic visual fact, one question about that fact, its short reference answer, and a precise evidence location. Read the original-resolution PNG; inspect at native scale as needed. Do not infer hidden state, off-screen content, intentions, prior actions, or external facts. Prefer an unambiguous visible label, value, icon state, count, or spatial relation. Do not quote the answer in the question. Use English. The question must be self-contained about the depicted screen; do not mention file names, annotation IDs, episode IDs, model names, history, budget, or image aliases. The downstream runner will bind the question to the target image alias. Do not use any other image to answer the question. Do not consult source data, official QA, previous rewards, or model outputs.

Fill the supplied JSON template, preserving every annotation_id and png_sha256. Set status=PROPOSED with nonempty visible_fact, question, reference_answer, evidence_location, and a short scoring_note describing the essential fact (not new facts). Or set status=ABSTAIN with a reason if no reliable fact can be obtained; leave the fact/question/answer/location/scoring_note empty. Do not omit, replace, add or reassign a slot. Record actual annotator identity or model/version and provenance; do not assert independence unless verified. A separate semantic review will check visibility, atomicity, grounding, answerability, non-leakage and scoring clarity. Proposal is not approval. All 179 slots must pass before any support inference is authorized. No post-lock sample replacement. Preserve all submissions and review failures. No automated substring scoring is implied by the template.
'''

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_bytes(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
def module(name,path,pin):
    req(path.is_file() and not path.is_symlink() and digest(path)==pin,'Script pin mismatch: '+str(path))
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def rgb_hash(im):return sha(b'RGBv1\0'+struct.pack('>QQ',*im.size)+im.tobytes())
def review_png(raw,receipt):
    req(len(raw)==receipt['bytes'] and sha(raw)==receipt['raw_sha256'],'Raw hash mismatch')
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as im:
            req(getattr(im,'n_frames',1)==1,'Multi-frame image rejected')
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            req(rgb.size==(receipt['width'],receipt['height']) and rgb_hash(rgb)==receipt['rgb_sha256'],'RGB receipt mismatch')
            # Reconstruct pixels into a fresh object, eliminating EXIF and source metadata.
            clean=Image.frombytes('RGB',rgb.size,rgb.tobytes());b=io.BytesIO();clean.save(b,format='PNG');png=b.getvalue()
        with Image.open(io.BytesIO(png)) as check:
            req(check.mode=='RGB' and check.size==(receipt['width'],receipt['height']) and rgb_hash(check)==receipt['rgb_sha256'] and not check.info,'Lossless clean PNG verification failed')
    return png

def collect_slots(rows,media,read_original,encode):
    slots=[];raw_seen=set();rgb_seen=set()
    for r in rows:
        q=r['unique_images'];paths=r['image_paths'];payload=r['image_payloads']
        req(len(paths)==len(set(paths))==len(payload)==q and 2<=q<=5,'Image slot coverage mismatch')
        byraw={media[x]['raw_sha256']:x for x in paths};req(len(byraw)==q,'Ambiguous raw image identity')
        req([x['alias'] for x in payload]==[f'I{i+1}' for i in range(q)] and {x['raw_sha256'] for x in payload}==set(byraw),'Locked aliases mismatch')
        for item in payload:
            rel=byraw[item['raw_sha256']];receipt=media[rel];raw=read_original(rel,receipt)
            req(receipt['raw_sha256'] not in raw_seen and receipt['rgb_sha256'] not in rgb_seen,'Duplicate image across locked slots')
            raw_seen.add(receipt['raw_sha256']);rgb_seen.add(receipt['rgb_sha256'])
            levels=encode(raw,receipt)
            for k in ('L','M'):
                req(sha(levels[k])==item[k+'_sha256'] and len(levels[k])==item[k+'_bytes'],'Encoded payload differs from locked plan')
            png=review_png(raw,receipt)
            rank=sha(canon(['BAMO-STEP31-SUPPORT-BLIND-v1',COHORT_PIN,r['episode_id'],item['alias']]))
            slots.append((rank,dict(episode_id=r['episode_id'],question_id=r['question_id'],component_id=r['component_id'],cross_model=r['cross_model'],image_alias=item['alias'],source_path=rel,raw_sha256=receipt['raw_sha256'],rgb_sha256=receipt['rgb_sha256'],width=receipt['width'],height=receipt['height'],png_sha256=sha(png),png_bytes=len(png),L_sha256=item['L_sha256'],M_sha256=item['M_sha256']),png))
    slots.sort(key=lambda t:t[0]);req(len({x[0] for x in slots})==len(slots),'Blind rank collision')
    return [(dict(row,annotation_id=f'A{i:03d}'),png) for i,(_,row,png) in enumerate(slots,1)]

def public_row(r):
    return dict(annotation_id=r['annotation_id'],asset='images/'+r['annotation_id']+'.png',png_sha256=r['png_sha256'],width=r['width'],height=r['height'],png_bytes=r['png_bytes'])

def write_packets(out,slots):
    batches=[];mapping=[]
    for start in range(0,len(slots),BATCH_SIZE):
        number=start//BATCH_SIZE+1;chunk=slots[start:start+BATCH_SIZE];name=f'annotation_batch_{number:02d}.zip'
        idx=[public_row(r) for r,_ in chunk];idx_hash=sha(canon(idx))
        template=dict(protocol='bamo-step31-support-proposal-v1',batch=number,image_index_canonical_sha256=idx_hash,annotator='',annotation_provenance='',rows=[dict(annotation_id=r['annotation_id'],png_sha256=r['png_sha256'],status='',visible_fact='',question='',reference_answer='',evidence_location='',scoring_note='',abstain_reason='') for r in idx])
        with zipfile.ZipFile(out/name,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('instructions.txt',INSTRUCTIONS);z.writestr('image_index.json',canon(idx));z.writestr('annotation_template.json',json.dumps(template,indent=2,ensure_ascii=False))
            for (r,png),pub in zip(chunk,idx):
                req(sha(png)==pub['png_sha256'],'Packet hash mismatch');z.writestr(pub['asset'],png);mapping.append(dict(r,batch=number))
        with zipfile.ZipFile(out/name) as z:
            req(z.testzip() is None and set(z.namelist())=={'instructions.txt','image_index.json','annotation_template.json'}|{x['asset'] for x in idx},'Packet inventory mismatch')
            req(sha(z.read('image_index.json'))==idx_hash,'Index mismatch')
            for x in idx:req(sha(z.read(x['asset']))==x['png_sha256'],'ZIP asset mismatch')
        batches.append(dict(batch=number,file=name,slots=len(chunk),zip_bytes=(out/name).stat().st_size,zip_sha256=digest(out/name),image_index_canonical_sha256=idx_hash))
    return mapping,batches

def inputs(root):
    scripts=root/'experiments/step31';c=module('cohort_locked',scripts/'lock_step31_worldmemarena_cohort.py',COHORT_SCRIPT);p=module('context_plan_locked',scripts/'prepare_step31_context_plan_v3.py',PLAN_SCRIPT)
    for d,h in {**c.PINS,**p.PINS,COHORT:COHORT_PIN}.items():c.verify(root/d,h)
    req(p.PINS[p.MEDIA]==MEDIA_PIN and digest(root/c.DESIGN/'protocol.json')==c.PROTOCOL,'Protocol mismatch')
    protocol=read(root/c.DESIGN/'protocol.json')
    req(protocol['algorithms']['support_rule'].startswith('One reviewed atomic visual fact per distinct image') and 'All selected image support slots must pass annotation gate' in protocol['selection']['rule'],'Annotation rule mismatch')
    for f,h in protocol['algorithms']['implementation_pins'].items():req(digest(root/f)==h,'Algorithm pin mismatch: '+f)
    s=read(root/COHORT/'summary.json');expected=dict(status='worldmemarena_prospective_cohort_locked_support_annotation_pending',script_sha256=COHORT_SCRIPT,cohort_selected=48,primary_components=48,cross_model_components=24,primary_support_annotation_slots=179,cross_model_shared_annotation_slots=88,combined_inference_calls_upper=4689,context_fit_audited=True,annotation_gate_passed=False,support_calls_authorized=0,official_qa_calls_authorized=0,reward_calls_authorized=0,qa_text_fields_accessed=0,model_calls=0)
    req(all(s.get(k)==v for k,v in expected.items()),'Cohort summary mismatch')
    rows=read(root/COHORT/'selected_cohort_private.json');candidates=read(root/c.ELIG/'candidate_checkpoints_private.json');plans=read(root/c.PLAN/'requests_private.json')
    chosen,reps,n,cross=c.select(candidates,plans)
    req(rows==chosen and n==320 and reps==read(root/COHORT/'component_representatives_private.json') and cross==read(root/COHORT/'cross_model_question_ids_private.json'),'Cohort reconstruction mismatch')
    req(len(rows)==48 and len({r['component_id'] for r in rows})==48 and sum(r['cross_model'] for r in rows)==24 and sum(r['unique_images'] for r in rows)==179 and sum(r['unique_images'] for r in rows if r['cross_model'])==88,'Locked slot counts mismatch')
    req(PILLOW_VERSION==read(root/c.PLAN/'summary.json')['pillow_version']=='13.0.0','Pillow version changed')
    media=read(root/p.MEDIA/'media_hashes_private.json');req(len(media)==15595,'Media coverage mismatch')
    from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/p.REV
    return p,rows,media,snap

def prepare(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');out=root/OUT;req(not out.exists(),'Preserve existing annotation packet')
    p,rows,media,snap=inputs(root);stats=collections.Counter();slots=collect_slots(rows,media,lambda x,e:p.cached(snap,x,e,stats),p.encode)
    req(len(slots)==179 and sum(x['cross_model'] for x,_ in slots)==88 and sum(stats.values())==179,'Slot or read accounting mismatch')
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'packet';d.mkdir();mapping,batches=write_packets(d,slots)
        summary=dict(status='worldmemarena_support_annotation_packets_ready_proposals_pending',script_sha256=digest(Path(__file__)),cohort_manifest_sha256=COHORT_PIN,media_manifest_sha256=MEDIA_PIN,primary_episodes=48,cross_model_episodes=24,support_slots=179,cross_model_shared_slots=88,unique_raw_images=179,unique_rgb_images=179,annotation_batches=len(batches),batch_sizes=[x['slots'] for x in batches],batch_files=batches,cache_read_counts=dict(stats),pillow_version=PILLOW_VERSION,source_history_files_read=0,network_downloads=0,scope='Full-resolution EXIF-transposed RGB lossless PNG without source metadata; only blinded IDs and image metadata exported in ZIPs. Private binding and cohort metadata stay local. One proposal per image; separate semantic review and annotation lock required. No claim of independent reviewer until provenance established.',**ZERO)
        dump(d/'summary.json',summary);dump(d/'slot_binding_private.json',mapping);dump(d/'batch_manifest.json',batches);dump(d/'annotation_protocol.json',dict(cohort_manifest_sha256=COHORT_PIN,slots=179,batch_size=BATCH_SIZE,blinding_rule='Rank SHA256(canonical JSON [BAMO-STEP31-SUPPORT-BLIND-v1,cohort manifest,episode_id,image_alias]); assign opaque A001..A179',image_rule='EXIF-transposed RGB PNG, original dimensions and identical decoded pixel fingerprint, strip source metadata',review_rule='Every fixed slot must pass separate semantic review before support inference; ABSTAIN or review failure blocks gate; no sample replacement; document actual annotator and reviewer provenance. No official QA or history text in annotation packet.',**ZERO));dump(d/'self_test.json',self_test())
        dump(d/'manifest.json',{f.name:digest(f) for f in sorted(d.iterdir())});req(not out.exists(),'Packet exists');d.rename(out)
    return dict(summary,annotation_packet_manifest_sha256=digest(out/'manifest.json'))

def self_test():
    # Full size synthetic packet; PNG pixel identity and cross-model slot counts.
    p_path=Path(__file__).with_name('prepare_step31_context_plan_v3.py');p=module('plan_for_test',p_path,PLAN_SCRIPT)
    rows=[];media={};raws={};counter=0
    # Cross subset: 1x2 +10x3+9x4+4x5=88; rest 91.
    qs=[2]+[3]*10+[4]*9+[5]*4+[2]*2+[3]*6+[4]*11+[5]*5
    for i,q in enumerate(qs):
        paths=[];payload=[]
        for j in range(q):
            counter+=1;im=Image.new('RGB',(140,70),(counter,counter//2,220));buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue();path=f'agent/gui/synthetic/{counter}.png';e=dict(bytes=len(raw),raw_sha256=sha(raw),rgb_sha256=rgb_hash(im),width=140,height=70);media[path]=e;raws[path]=raw;levels=p.encode(raw,e);paths.append(path);payload.append(dict(alias=f'I{j+1}',raw_sha256=e['raw_sha256'],L_sha256=sha(levels['L']),M_sha256=sha(levels['M']),L_bytes=len(levels['L']),M_bytes=len(levels['M'])))
        rows.append(dict(episode_id=f'WMA{i+1:03d}',question_id=f'q{i}',component_id=f'c{i}',cross_model=i<24,unique_images=q,image_paths=sorted(paths),image_payloads=payload))
    slots=collect_slots(rows,media,lambda x,e:raws[x],p.encode);req(len(slots)==179 and sum(x['cross_model'] for x,_ in slots)==88,'Synthetic counts')
    req(collect_slots(list(reversed(rows)),media,lambda x,e:raws[x],p.encode)==slots,'Order invariance')
    def reject(f):
        try:f()
        except ValueError:return
        raise AssertionError('Expected rejection')
    first=next(iter(raws));reject(lambda:review_png(raws[first]+b'x',media[first]));bad=dict(media[first],rgb_sha256='0'*64);reject(lambda:review_png(raws[first],bad));reject(lambda:collect_slots(rows+rows[:1],media,lambda x,e:raws[x],p.encode))
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);mapping,batches=write_packets(out,slots);req(len(mapping)==179 and [x['slots'] for x in batches]==[30,30,30,30,30,29],'Batch counts')
        for batch in batches:
            with zipfile.ZipFile(out/batch['file']) as z:
                idx=json.loads(z.read('image_index.json'));t=json.loads(z.read('annotation_template.json'))
                req(all(set(x)=={'annotation_id','asset','png_sha256','width','height','png_bytes'} for x in idx) and len(idx)==len(t['rows']) and all(r['status']=='' for r in t['rows']),'Blinding/template guard')
                req(all(z.read(x['asset']).startswith(b'\x89PNG\r\n\x1a\n') for x in idx),'Invalid asset')
    return dict(status='worldmemarena_support_annotation_packet_self_test_passed',synthetic_slots=179,synthetic_cross_model_slots=88,synthetic_batches=6,lossless_rgb_verified=True,locked_payload_hash_verified=True,opaque_order_invariance=True,raw_and_rgb_tamper_rejected=True,duplicate_image_rejected=True,zip_and_index_verified=True,private_mapping_excluded_from_zip=True,**ZERO)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','prepare']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();print(json.dumps(self_test() if a.action=='self-test' else prepare(a.root.resolve()),indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
