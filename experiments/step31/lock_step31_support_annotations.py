#!/usr/bin/env python3
"""Step31D.1d: lock reviewed image-only support annotations; no inference.
The gate accepts the documented same-assistant semantic review, not independent review.
All original submissions and review receipts are retained; no sample replacement.
"""
from __future__ import annotations
import argparse, collections, copy, hashlib, io, json, os, re, struct, tempfile, zipfile
from pathlib import Path, PurePosixPath
from PIL import Image, __version__ as PILLOW_VERSION

BASE=Path('results/step31')
PACKET=BASE/'worldmemarena_support_annotation_packet_v1'
SUB=BASE/'worldmemarena_support_annotation_submissions_v1'
COHORT=BASE/'worldmemarena_cohort_lock_v1'
MEDIA=BASE/'worldmemarena_media_audit_v1'
PLAN=BASE/'worldmemarena_context_plan_v1'
DESIGN=Path('results/step30/prospective_protocol_v1')
OUT=BASE/'worldmemarena_support_annotation_lock_v1'
PINS={PACKET:'e19cd6a72c6f59734b93ffeac0834309dc5ec8226e6bf0f4e175c6be0c25d8b3',COHORT:'428e079450dcef40ed9614f6652b055d4b658aaae6f93e5b71ad8c92c3328781',MEDIA:'9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0',PLAN:'736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd',DESIGN:'1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'}
PROTOCOL_SHA='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
BATCH_SIZES=[30,30,30,30,30,29]
ZIP_PINS=['38317f866c60f8ad77f66f0a17d09c7d16bc6c34fa0d1cd98924bb1ae86636e8','d32addbc2d64a9abaf0848920c55cd8bda7ca6a3ce0c31415117c26a6f6186d9','099232e03ee8cb2408463bd39a26df087c808f4de2d3d9e88e63a39a2174b341','88effe9543d5a81548f5810514c6b310cc3c93bf0614edd0e55918641f2587cc','053e69f09dfc985b23f29d51381e49bf9e03f63bc73ad8832ea6728d35f35fe0','f2375a53a44b1d3313ed8fde5501cd5b61bc1daf7d47cc31f7cf822bb16d0193']
INDEX_PINS=['6d9264adbedc18c256f9cb653063106ef6c3f9c0ef56489e2f4fb5e8b4a47388','9941ed260e4ebb1e4320e55a1c91d15295eb48db929d0b74593354c70a8c9fbf','4ea4bc0f7bae0836d86dbe865c31a5dd537f7d227e69457c9620d7e3b6860329','ac6eaddb48649bc673312698a53e5ac33bf9f9d1d0b18732a444f880d23ebdc1','eeda122c5be46bd8efa50522de6f1effa64e9afe9e453ea626ec27c31cf38fa3','04fa72e322543fc2248c34370364df325d5bee2a9cc14fdaa9070bd72e3b9efa']
SUB_PINS = {'annotation_batch_01_proposed.json': '962fe6230015db9b6ed4be3370f3319a9e5523a13aa20d2a744aa09955ddc439',
 'annotation_batch_01_proposed_v2.json': '68d7a7fbecfa489b3e298d9ab6d0dc0f78c6ef5d76cda628392a18c12188620b',
 'annotation_batch_01_semantic_review.json': '6a099597411d711bd5f0a850a61471921e162fd6503f0c2cb78b3fbd1c8d180a',
 'annotation_batch_02_proposed.json': '0f956c1bd9cb0551d3d967fc254c1beee2f96b3b6f36706618abb23cffea2959',
 'annotation_batch_02_proposed_v2.json': 'd3a9ec20cb1736d8d0a3f5ae0b97961ef83a853e30b7594e33db838a55104139',
 'annotation_batch_02_semantic_review.json': 'adb3864736335f9e47c705ce01e08240291436b0a846208df968c7ceb52f6742',
 'annotation_batch_03_proposed.json': '3a3bb19a5a2650b24a0f98fb326f466c51bb675a6a37d5a0fc6da42d6388af6d',
 'annotation_batch_03_proposed_v2.json': '7ef949fa9ce3171d493429a269a34620a5a8da44f5bca016bd123925eef50f83',
 'annotation_batch_03_semantic_review.json': 'a378118a7f36db5bc54ce36a0a6b216727d8a45e35ebf03ca0aac79f1cd38e67',
 'annotation_batch_04_proposed.json': '96ebe5e5bd10ae8a163c5d9c1d3489f205e7656d480175fed62aafa4a6b8057a',
 'annotation_batch_04_proposed_v2.json': '4eeab36eea1214e260c91fbf11f998a72bc6c84707966093133c956209b6b7a5',
 'annotation_batch_04_semantic_review.json': '118b6c7c8eb3bcbfd00a4849656b295a9630d2e384d2e51187eef5dd088957fc',
 'annotation_batch_05_proposed.json': 'e7603b58a5ffc88bbbbaa4c3b8db049898b5640057123f075909d0acecf4f8b1',
 'annotation_batch_05_proposed_v2.json': '3ae5776d8f9e20963856252d1502d5a629a0e4dd215a2f1f106469400e7f48e7',
 'annotation_batch_05_semantic_review.json': 'de87c45992e94dda59e064c54d5a528a8aa3d9cc6a2ceb32c1731c56a5df8a78',
 'annotation_batch_06_proposed.json': '224b5e2808441616d1b574d488f3c18cf16673764b3722a31708a7ca41bf727d',
 'annotation_batch_06_proposed_v2.json': 'd231b76272d9cafbb981edb739efd70c10cb01538821d5c521f2d5e18d42b861',
 'annotation_batch_06_semantic_review.json': 'dc51ee60ad38837d50a0e1774ffef0bfde88358183cf54013756d702ab76bdbf'}
FIELDS={'annotation_id','png_sha256','status','visible_fact','question','reference_answer','evidence_location','scoring_note','abstain_reason'}
CONTENT={'visible_fact','question','reference_answer','evidence_location','scoring_note'}
CHECKS={'visibility','atomicity','grounding','answerability','non_leakage','scoring_clarity'}
ZERO=dict(model_calls=0,support_calls_authorized=0,official_qa_calls_authorized=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,source_history_files_read=0,network_downloads=0)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_bytes(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
def hexhash(s):return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None
def file(p):req(p.is_file() and not p.is_symlink(),'Missing/unsafe file: '+str(p));return p
def verify(d,pin):
    req(d.is_dir() and not d.is_symlink(),'Missing/unsafe manifest directory: '+str(d));mfile=file(d/'manifest.json');req(digest(mfile)==pin,'Manifest pin mismatch: '+str(d));m=read(mfile)
    files=list(d.rglob('*'));req(not any(p.is_symlink() for p in files),'Symlink inside manifest directory: '+str(d));actual={p.relative_to(d).as_posix() for p in files if p.is_file()}-{'manifest.json'}
    req(isinstance(m,dict) and set(m)==actual and bool(m),'Manifest coverage mismatch: '+str(d))
    for rel,h in m.items():
        p=PurePosixPath(rel);req(not p.is_absolute() and '..' not in p.parts and str(p)==rel and hexhash(h),'Unsafe manifest entry');req(digest(file(d/rel))==h,'Member hash mismatch: '+str(d/rel))
    return m

def names(n):return [f'annotation_batch_{n:02d}_{s}.json' for s in ('proposed','proposed_v2','semantic_review')]
def rgb_hash(im):return sha(b'RGBv1\0'+struct.pack('>QQ',*im.size)+im.tobytes())
def identity(r):return r['annotation_id'],r['png_sha256']
def valid_text(s):return isinstance(s,str) and bool(s.strip())
def review_row(t,a,b,r):
    req(set(t)==set(a)==set(b)==FIELDS,'Proposal schema mismatch')
    req(identity(t)==identity(a)==identity(b)==identity(r),'Slot identity mismatch')
    for v in (a,b):
        req(v['status']=='PROPOSED' and v['abstain_reason']=='' and all(valid_text(v[k]) for k in CONTENT),'Unresolved/invalid annotation: '+t['annotation_id'])
    changes={k for k in FIELDS if a[k]!=b[k]}
    req(isinstance(r['changed_fields'],list) and len(r['changed_fields'])==len(changes) and set(r['changed_fields'])==changes,'Changed fields mismatch')
    req(r['original_reference_answer']==a['reference_answer'] and r['revised_reference_answer']==b['reference_answer'],'Answer linkage mismatch')
    req(r['revised_checks']=={k:'PASS' for k in CHECKS} and r['review_disposition']=='PASS_SAME_MODEL_REVIEW' and valid_text(r['original_issue']),'Semantic receipt failure')
    typ='unchanged' if not changes else 'scoring_only' if changes=={'scoring_note'} else 'substantive'
    expected={'unchanged':{'PASS_UNCHANGED'},'scoring_only':{'PASS_WITH_SCORING_CLARIFICATION'},'substantive':{'REVISE','REVISE_THEN_REVIEW'}}
    req(r['original_disposition'] in expected[typ],'Review disposition inconsistent')
    return typ

def public_audit(packet,sub,strict_dir=True):
    if strict_dir:
        req(sub.is_dir() and not sub.is_symlink(),'Missing submissions directory');req({p.name for p in sub.iterdir()}==set(SUB_PINS),'Expected exactly 18 submitted JSON files')
    for name,h in SUB_PINS.items():req(digest(file(sub/name))==h,'Submission SHA256 mismatch: '+name)
    out=[];counts=collections.Counter();receipts=[];batches=[];rgb={};answer_changes=[]
    for n,size in enumerate(BATCH_SIZES,1):
        zfile=file(packet/f'annotation_batch_{n:02d}.zip');req(digest(zfile)==ZIP_PINS[n-1],'ZIP pin mismatch')
        a,b,r=[read(sub/x) for x in names(n)]
        with zipfile.ZipFile(zfile) as z:
            idx=json.loads(z.read('image_index.json'));t=json.loads(z.read('annotation_template.json'));expected={'instructions.txt','image_index.json','annotation_template.json'}|{x['asset'] for x in idx}
            req(z.testzip() is None and len(z.namelist())==len(expected) and set(z.namelist())==expected,'ZIP inventory/CRC mismatch')
            h=sha(canon(idx));req(h==INDEX_PINS[n-1] and sha(z.read('image_index.json'))==h,'Index pin mismatch')
            req(len(idx)==len(t['rows'])==len(a['rows'])==len(b['rows'])==len(r['rows'])==size,'Batch coverage mismatch')
            for v in (t,a,b):req(set(v)==set(t) and v['protocol']=='bamo-step31-support-proposal-v1' and v['batch']==n and v['image_index_canonical_sha256']==h,'Proposal metadata mismatch')
            for v in (a,b):req(valid_text(v['annotator']) and valid_text(v['annotation_provenance']),'Missing annotator provenance')
            req(r['protocol']=='bamo-step31-support-semantic-review-receipt-v1' and r['batch']==n and r['zip_sha256']==ZIP_PINS[n-1] and r['image_index_canonical_sha256']==h and r['original_proposal_sha256']==SUB_PINS[names(n)[0]] and r['revised_proposal_sha256']==SUB_PINS[names(n)[1]],'Review provenance hash mismatch')
            req(all(r[k] is False for k in ('independent_review','formal_annotation_lock','annotation_gate_passed')) and valid_text(r['reviewer']) and valid_text(r['review_provenance']) and isinstance(r['limitations'],list) and r['limitations'],'Invalid review scope')
            local=collections.Counter()
            for x,tr,ar,br,rr in zip(idx,t['rows'],a['rows'],b['rows'],r['rows']):
                aid=f'A{len(out)+1:03d}';req(x['annotation_id']==aid and x['asset']==f'images/{aid}.png' and identity(x)==identity(tr),'Index identity mismatch')
                png=z.read(x['asset']);req(sha(png)==x['png_sha256'] and len(png)==x['png_bytes'],'PNG content mismatch')
                with Image.open(io.BytesIO(png)) as im:
                    req(im.format=='PNG' and im.mode=='RGB' and im.size==(x['width'],x['height']) and getattr(im,'n_frames',1)==1 and not im.info,'PNG metadata mismatch');rgb[aid]=rgb_hash(im)
                typ=review_row(tr,ar,br,rr);local[typ]+=1;counts[typ]+=1
                if ar['reference_answer']!=br['reference_answer']:answer_changes.append(aid)
                out.append(dict(br,batch=n,review_disposition=rr['review_disposition'],review_receipt_sha256=SUB_PINS[names(n)[2]],revised_proposal_sha256=SUB_PINS[names(n)[1]]))
            s=r['summary'];req(s['slots_reviewed']==s['revised_same_model_review_pass']==size and s['abstain']==s['experimental_model_calls']==s['support_calls_authorized']==s['official_qa_calls_authorized']==0,'Review summary mismatch')
            req(s['original_substantive_revisions']==local['substantive'] and s['original_scoring_only_clarifications']==local['scoring_only'] and s.get('original_unchanged',0)==local['unchanged'],'Revision count mismatch')
            counts['reported_reference_corrections']+=s['original_incorrect_reference_answers']
            receipts.append(dict(batch=n,annotator=b['annotator'],annotation_provenance=b['annotation_provenance'],reviewer=r['reviewer'],review_provenance=r['review_provenance'],limitations=r['limitations'],independent_review=False))
            batches.append(dict(batch=n,file=zfile.name,slots=size,zip_bytes=zfile.stat().st_size,zip_sha256=ZIP_PINS[n-1],image_index_canonical_sha256=h))
    req(len(out)==179 and len({x['png_sha256'] for x in out})==len(set(rgb.values()))==179,'Unique image coverage mismatch')
    req(dict(counts)==dict(substantive=80,scoring_only=53,unchanged=46,reported_reference_corrections=1) and len(answer_changes)==8,'Aggregate revision mismatch')
    return out,rgb,dict(counts),answer_changes,receipts,batches

def bind(rows,rgb,mapping,cohort,media):
    req(len(cohort)==48 and len({r['episode_id'] for r in cohort})==len({r['component_id'] for r in cohort})==48 and sum(r['cross_model'] is True for r in cohort)==24,'Cohort mismatch')
    expected=[]
    for e in cohort:
        q=e['unique_images'];paths=e['image_paths'];payload=e['image_payloads'];req(2<=q<=5 and len(paths)==len(set(paths))==len(payload)==q and [p['alias'] for p in payload]==[f'I{i+1}' for i in range(q)],'Episode coverage mismatch')
        byraw={media[x]['raw_sha256']:x for x in paths};req(len(byraw)==q and set(byraw)=={p['raw_sha256'] for p in payload},'Image identity mismatch')
        for p in payload:
            rel=byraw[p['raw_sha256']];m=media[rel];rank=sha(canon(['BAMO-STEP31-SUPPORT-BLIND-v1',PINS[COHORT],e['episode_id'],p['alias']]))
            expected.append((rank,dict(episode_id=e['episode_id'],question_id=e['question_id'],component_id=e['component_id'],cross_model=e['cross_model'],image_alias=p['alias'],source_path=rel,raw_sha256=m['raw_sha256'],rgb_sha256=m['rgb_sha256'],width=m['width'],height=m['height'],L_sha256=p['L_sha256'],M_sha256=p['M_sha256'])))
    expected.sort(key=lambda t:t[0]);req(len(expected)==len(mapping)==len(rows)==179 and len({x[0] for x in expected})==179,'Binding coverage mismatch')
    merged=[]
    for i,((_,e),m,r) in enumerate(zip(expected,mapping,rows),1):
        aid=f'A{i:03d}';req(m['annotation_id']==r['annotation_id']==aid and m['batch']==r['batch'] and m['png_sha256']==r['png_sha256'] and all(m.get(k)==v for k,v in e.items()) and rgb[aid]==m['rgb_sha256'],'Private binding mismatch: '+aid)
        merged.append(dict(r,**{k:m[k] for k in e}))
    req(len({m['raw_sha256'] for m in merged})==len({m['rgb_sha256'] for m in merged})==179 and sum(m['cross_model'] is True for m in merged)==88,'Unique binding or cross subset mismatch')
    return merged

def self_test():
    t=dict(annotation_id='A001',png_sha256='a'*64,status='',visible_fact='',question='',reference_answer='',evidence_location='',scoring_note='',abstain_reason='');a=dict(t,status='PROPOSED',visible_fact='The field shows 42.',question='What value is displayed?',reference_answer='42',evidence_location='Field on the left.',scoring_note='Accept 42.');b=dict(a,scoring_note='Accept equivalent numeric formatting of 42.');r=dict(annotation_id='A001',png_sha256='a'*64,changed_fields=['scoring_note'],original_reference_answer='42',revised_reference_answer='42',revised_checks={k:'PASS' for k in CHECKS},review_disposition='PASS_SAME_MODEL_REVIEW',original_disposition='PASS_WITH_SCORING_CLARIFICATION',original_issue='Clarify equivalent answers.')
    req(review_row(t,a,b,r)=='scoring_only','Synthetic review failed')
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected rejection')
    reject(lambda:review_row(t,a,dict(b,status='ABSTAIN'),r));reject(lambda:review_row(t,a,dict(b,png_sha256='b'*64),r));reject(lambda:review_row(t,a,dict(b,reference_answer='43'),r));reject(lambda:review_row(t,a,b,dict(r,revised_checks={})));reject(lambda:review_row(t,a,b,dict(r,changed_fields=[])))
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);dump(d/'x.json',{'test':1});dump(d/'manifest.json',{'x.json':digest(d/'x.json')});pin=digest(d/'manifest.json');verify(d,pin);dump(d/'x.json',{'test':2});reject(lambda:verify(d,pin))
    # Synthetic full-size binding: independently compute the same opaque rank from the protocol.
    cohort=[];media={};slots=[];fake_rows=[];fake_rgb={}
    qs=[2]+[3]*10+[4]*9+[5]*4+[2]*2+[3]*6+[4]*11+[5]*5
    for i,q in enumerate(qs,1):
        e=dict(episode_id=f'WMA{i:03d}',question_id=f'q{i}',component_id=f'c{i}',cross_model=i<=24,unique_images=q,image_paths=[],image_payloads=[])
        for j in range(1,q+1):
            rel=f'agent/gui/synthetic/{i}/{j}.png';alias=f'I{j}';raw=sha(f'raw {i}/{j}'.encode());rgb=sha(f'rgb {i}/{j}'.encode());png=sha(f'png {i}/{j}'.encode());lo=sha(f'L {i}/{j}'.encode());hi=sha(f'M {i}/{j}'.encode())
            media[rel]=dict(raw_sha256=raw,rgb_sha256=rgb,width=1280,height=720);e['image_paths'].append(rel);e['image_payloads'].append(dict(alias=alias,raw_sha256=raw,L_sha256=lo,M_sha256=hi))
            m=dict(episode_id=e['episode_id'],question_id=e['question_id'],component_id=e['component_id'],cross_model=e['cross_model'],image_alias=alias,source_path=rel,**media[rel],L_sha256=lo,M_sha256=hi,png_sha256=png,png_bytes=100)
            rank=sha(canon(['BAMO-STEP31-SUPPORT-BLIND-v1',PINS[COHORT],e['episode_id'],alias]));slots.append((rank,m))
        cohort.append(e)
    mapping=[]
    for i,(_,m) in enumerate(sorted(slots,key=lambda x:x[0]),1):
        aid=f'A{i:03d}';batch=(i-1)//30+1;m=dict(m,annotation_id=aid,batch=batch);mapping.append(m);fake_rows.append(dict(b,annotation_id=aid,png_sha256=m['png_sha256'],batch=batch));fake_rgb[aid]=m['rgb_sha256']
    req(len(bind(fake_rows,fake_rgb,mapping,cohort,media))==179,'Full-size binding test failed')
    req(bind(fake_rows,fake_rgb,mapping,list(reversed(cohort)),media)==bind(fake_rows,fake_rgb,mapping,cohort,media),'Binding order dependence')
    altered=copy.deepcopy(mapping);altered[0]['image_alias']='I99';reject(lambda:bind(fake_rows,fake_rgb,altered,cohort,media))
    altered=copy.deepcopy(mapping);altered[0]['cross_model']=not altered[0]['cross_model'];reject(lambda:bind(fake_rows,fake_rgb,altered,cohort,media))
    altered=dict(fake_rgb);altered['A001']='0'*64;reject(lambda:bind(fake_rows,altered,mapping,cohort,media))
    reject(lambda:bind(fake_rows,fake_rgb,mapping[:-1],cohort,media))
    return dict(status='worldmemarena_support_annotation_lock_self_test_passed',synthetic_semantic_receipt_verified=True,synthetic_bound_slots=179,synthetic_cross_model_slots=88,binding_order_invariance=True,wrong_alias_rejected=True,wrong_cross_flag_rejected=True,rgb_mismatch_rejected=True,missing_binding_rejected=True,abstention_rejected=True,slot_hash_mismatch_rejected=True,answer_change_mismatch_rejected=True,failed_review_rejected=True,revision_mismatch_rejected=True,manifest_tamper_rejected=True,**ZERO)

def lock(root,accept_same_assistant_review=False):
    req(accept_same_assistant_review is True,'Explicit --accept-same-assistant-review required; no independent review claimed')
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');out=root/OUT;req(not out.exists(),'Preserve existing annotation lock')
    for d,h in PINS.items():verify(root/d,h)
    protocol_file=file(root/DESIGN/'protocol.json');req(digest(protocol_file)==PROTOCOL_SHA,'Original protocol changed');protocol=read(protocol_file)
    req(protocol['algorithms']['support_rule'].startswith('One reviewed atomic visual fact per distinct image') and 'All selected image support slots must pass annotation gate' in protocol['selection']['rule'],'Protocol mismatch')
    for f,h in protocol['algorithms']['implementation_pins'].items():req(digest(file(root/f))==h,'Algorithm pin mismatch: '+f)
    ps=read(root/PACKET/'summary.json');cs=read(root/COHORT/'summary.json');req(ps['cohort_manifest_sha256']==PINS[COHORT] and ps['media_manifest_sha256']==PINS[MEDIA] and ps['support_slots']==179 and ps['cross_model_shared_slots']==88 and ps['annotation_gate_passed'] is False,'Packet summary mismatch')
    req(cs['cohort_selected']==48 and cs['cross_model_components']==24 and cs['primary_support_annotation_slots']==179 and cs['cross_model_shared_annotation_slots']==88 and cs['primary']['support_calls_upper']==1689 and cs['secondary']['support_calls_upper']==840 and cs['annotation_gate_passed'] is False,'Cohort summary mismatch')
    req(PILLOW_VERSION==ps['pillow_version']=='13.0.0','Pillow version mismatch')
    rows,rgb,counts,changes,provenance,batches=public_audit(root/PACKET,root/SUB)
    req(batches==ps['batch_files']==read(root/PACKET/'batch_manifest.json'),'Batch manifest mismatch')
    cohort=read(root/COHORT/'selected_cohort_private.json');mapping=read(root/PACKET/'slot_binding_private.json');media=read(root/MEDIA/'media_hashes_private.json');merged=bind(rows,rgb,mapping,cohort,media)
    summary=dict(status='worldmemarena_support_annotations_locked_acquisition_protocol_pending',script_sha256=digest(Path(__file__)),pins={str(k):v for k,v in PINS.items()},submission_files_verified=18,batches_verified=6,pngs_verified=179,primary_episodes=48,cross_model_episodes=24,support_slots=179,cross_model_shared_slots=88,reviewed_slots=179,abstentions=0,revision_counts=counts,reference_strings_changed=len(changes),independent_review=False,formal_annotation_lock=True,annotation_gate_passed=True,primary_support_calls_upper=1689,secondary_support_calls_upper=840,combined_support_calls_upper=2529,context_truncation_certified=False,complete_prior_exposure_certified=False,**ZERO)
    limitations=dict(scope='Structural, cryptographic and recorded same-assistant semantic review acceptance; not a new independent visual review. No claim of image necessity or fidelity sensitivity. Batch01 original OCR assistance retained. Some default GUI labels, timestamps and inferable values remain. No sample replacement or outcome-based edits.',per_batch=provenance,changed_reference_ids=changes,reported_reference_correction_ids=['A013'],judge_lock_required=True,execution_authorization_required=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        d=Path(td)/'lock';d.mkdir();docs={'summary.json':summary,'annotation_lock_protocol.json':dict(final_source='All six proposed_v2 files, exact previously submitted bytes',semantic_gate='Accept the documented same-assistant review of all 179 fixed slots; no independent-review claim',explicit_same_assistant_review_acceptance=True,submissions_sha256=SUB_PINS,**ZERO),'support_annotations_private.json':merged,'review_provenance.json':limitations,'submission_manifest.json':SUB_PINS,'self_test.json':self_test()}
        for name,obj in docs.items():dump(d/name,obj)
        # Preserve exact original, revised and review bytes inside the locked receipt.
        archive=d/'submissions';archive.mkdir()
        for name,h in SUB_PINS.items():
            raw=(root/SUB/name).read_bytes();req(sha(raw)==h,'Submission changed during lock');(archive/name).write_bytes(raw)
        dump(d/'manifest.json',{p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file()});req(not out.exists(),'Lock already exists');d.rename(out)
    return dict(summary,annotation_lock_manifest_sha256=digest(out/'manifest.json'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--accept-same-assistant-review',action='store_true');a=ap.parse_args();print(json.dumps(self_test() if a.action=='self-test' else lock(a.root.resolve(),a.accept_same_assistant_review),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
