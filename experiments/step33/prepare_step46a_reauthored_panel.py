#!/usr/bin/env python3
"""Step46A: outcome-blind remedial reauthoring of every B target, same Step45 cohort.
Lock, export and collect. No endpoint calls, no edits to original stages, no
old B wording/key/reviewer disposition in exported packets, no sketch parsing.
The new follow-up is NOT an independent replication or a rescued Step45 primary.
"""
import argparse
from collections import Counter
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

BASE=Path('results/step33')
LOCK=BASE/'yanami_step46a_reauthored_design_v1'
AUTHOR=BASE/'yanami_step46a_reauthored_author_packets_v1'
SUBMITTED=BASE/'yanami_step46a_reauthored_author_submissions_v1'
D_REL='experiments/step33/review_step45d_onepass_visual.py'
D_SCRIPT='39a0363a91a2e1b766b0c6d94541cc60bec52ba6f893b2d0a4a1bcd2416254dd'
DECISION_PIN='5f8e92acbef05a4861103ae69b20230bc60de8983ccc383a66ac1f82f2c10e49'
REVIEW_PIN='ae8f2c0a4227f284f7f31dc1f4cbf2eccd9671bdc5eec2107a6b3facc548f08d'
ATTRITION_DIR=BASE/'yanami_step45d_attrition_audit_v1'
ATTRITION_PIN='14900729a075726d322386be06dff6f1f759e3efb1b0f084f846041da92b1a0f'
ORDER_DIR=BASE/'yanami_step45d_author_order_audit_v1'
ORDER_PIN='7aa143556089de5c7c2835fb56d04ca0ba84427b3941e8a730be4ba4acc2fd9a'
EXPECTED={'pass':227,'unverifiable':55,'neither':16,'disagree':1,'author_abstain':1}
N,K,MIN_PAIRS,MAX_ENDPOINTS=150,25,135,596
BATCHES=tuple(f'B{i:02d}' for i in range(1,7))
VERIFIERS=tuple(f'V{i:02d}' for i in range(1,7))
SEED='BAMO-STEP46A-ALL-B-REAUTHOR-V1-20261217'
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,sketch_values_decoded=0,
    endpoint_outcomes_read=0,old_endpoint_outcomes_read=0,original_results_changed=False,
    original_labels_changed=False,source_step45_primary_gate_failed=True,source_step45_primary_evaluated=False,
    primary_evaluated=False,primary_positive_evidence=False,followup_evaluated=False,
    independent_replication=False,independent_human_gold=False,prospective_evidence=False,
    method_frozen_for_followup=True,inference_authorized=False,evaluation_authorized=False,
    per_query_routes_locked=False,endpoint_inference_authorized=False,
    calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False)


def need(c,m):
    if not c:raise ValueError(m)


def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()


def sha(x):return hashlib.sha256(x).hexdigest()


def own():return sha(Path(__file__).read_bytes())


def key(*p):return sha(enc([SEED,*p]))


def vzip(batch):return f'step46a_author_{batch}_only.zip'


def vjson(batch):return f'step46a_author_{batch}.json'


def dep(root):
    p=root/D_REL;need(p.is_file() and not p.is_symlink(),'Missing Step45D script')
    raw=p.read_bytes();need(sha(raw)==D_SCRIPT,'Pinned Step45D script mismatch')
    ns=dict(__name__='pinned_step46a_step45d',__file__=str(p));exec(compile(raw,str(p),'exec'),ns)
    d=SimpleNamespace(**ns);a,verify_rules=d.deps(root)
    parent=a.module(root,a.AUTHOR_REL,a.PARENT_AUTHOR_SCRIPT)
    return d,a,parent.RULES,verify_rules


def guard(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    # No access to old or new downstream endpoint outputs. Directory names only.
    for patt in ('yanami_step45e*','yanami_step45f*','yanami_step45g*','yanami_step45h*',
                 'yanami_step45i*','yanami_step46b*','yanami_step46c*','yanami_step46d*',
                 'yanami_step46e*','yanami_step46f*'):
        need(not any((root/BASE).glob(patt)),'Downstream stage exists; stop before reauthoring')


def source(root,d,a,verify_rules):
    guard(root)
    # Source artifacts were previously audited; replay original byte commitments.
    old=a.read_stage(root/d.DECISION,DECISION_PIN)
    orig=a.strict_json(old['summary.json'])
    need(orig['script_sha256']==D_SCRIPT and orig['review_manifest_sha256']==REVIEW_PIN and
         orig['complete_verified_pairs']==77 and orig['item_counts']==EXPECTED and
         orig['primary_minimum_complete_pairs']==MIN_PAIRS and orig['primary_sample_count_gate_met'] is False and
         orig['primary_evaluated'] is False and orig['endpoint_inference_authorized'] is False,
         'Original failed gate identity')
    attr=a.strict_json(a.read_stage(root/ATTRITION_DIR,ATTRITION_PIN)['summary.json'])
    need(attr['source_decision_manifest_sha256']==DECISION_PIN and attr['original_packet_and_decision_byte_replay'] is True and
         attr['primary_sample_count_gate_met'] is False,'Pinned attrition audit')
    order=a.strict_json(a.read_stage(root/ORDER_DIR,ORDER_PIN)['summary.json'])
    need(order['source_attrition_manifest_sha256']==ATTRITION_PIN and order['source_decision_manifest_sha256']==DECISION_PIN and
         order['semantic_misbinding_certified'] is False and order['original_results_changed'] is False and
         all(order['batches'][b]['pass_set_equals_fixed_point_set'] is False for b in ('B01','B04','B05')),
         'Pinned order diagnosis')
    rows=d.load_sources(root,a,d.SUBMISSION_PIN)
    packets=a.read_stage(root/d.OUT,REVIEW_PIN)
    rebuilt,refs,_=d.assemble(a,rows,verify_rules)
    need(rebuilt==packets,'Original review packets replay')
    need(set(old)=={d.vjson(v) for v in d.VS}|{'pairs_private.json','summary.json'},'Original decision members')
    pairs,report=d.decide(a,rows,refs,{v:old[d.vjson(v)] for v in d.VS})
    report.update(author_manifest_sha256=d.AUTHOR_PIN,author_submission_manifest_sha256=d.SUBMISSION_PIN,
        review_manifest_sha256=REVIEW_PIN,design_manifest_sha256=a.DESIGN_PIN,
        write_run_manifest_sha256=a.WRITE_RUN_PIN,script_sha256=D_SCRIPT)
    need(old['pairs_private.json']==d.enc(pairs) and old['summary.json']==d.enc(report),'Original decision byte replay')
    parent=a.read_stage(root/a.DESIGN,a.DESIGN_PIN)
    protocol=a.strict_json(parent['protocol.json'])
    need(protocol['sample_size']['components']==N and protocol['sample_size']['minimum_complete_verified_pairs']==MIN_PAIRS
         and protocol['primary']['cap_index']==2 and protocol['evaluation']['generation_upper']==600 and
         protocol['matched_control']['minimum_accepted_draws']==10000 and
         protocol['statistics']['bootstrap_draws']==20000,'Original fixed evaluation design')
    pins=dict(step45a_design=a.DESIGN_PIN,step45b_write_lock=a.WRITE_LOCK_PIN,step45b_write_run=a.WRITE_RUN_PIN,
              step45c_author=d.AUTHOR_PIN,step45c_submissions=d.SUBMISSION_PIN,step45d_review=REVIEW_PIN,
              step45d_decision=DECISION_PIN,step45d_attrition=ATTRITION_PIN,step45d_order=ORDER_PIN)
    return rows,pairs,parent['protocol.json'],pins


def make_plan(rows,pairs):
    eps={f'R{i:03d}' for i in range(1,N+1)}
    need(set(pairs)==eps and set(rows)=={(e,r) for e in eps for r in ('A','B')},'Exact 150 original components')
    old_ids={row['author_id'] for row in rows.values()};need(len(old_ids)==2*N,'Unique old author IDs')
    retained,targets={},{}
    for e in sorted(eps):
        pa=pairs[e]['items']['A']; ar=rows[e,'A']; br=rows[e,'B']; b=br['binding']
        need(pa['review']['outcome']=='pass' and pa['author_id']==ar['author_id'] and
             pa['M_sha256']==ar['binding']['M_sha256'] and ar['question']['status']=='ok', 'Every A must be unchanged and verified')
        need(br['author_batch'] in BATCHES and pairs[e]['scenario']==b['scenario']==ar['binding']['scenario'], 'Original component identity')
        need(sha(br['image'])==b['M_sha256'] and len(br['image'])==b['M_bytes'] and b['correct_position'] in ('A','B'),'Original B image and key position')
        # Preserve exact A evaluation item, including prior evidence, not exposed publicly.
        retained[e]=copy.deepcopy(pa)
        rid=key('new_author_id',br['author_id'])[:24]
        need(rid not in old_ids and rid not in targets,'New opaque author identity')
        targets[rid]=dict(episode=e,role='B',old_author_id=br['author_id'],author_batch=br['author_batch'],
                         scenario=b['scenario'],alias=b['alias'],M_sha256=b['M_sha256'],M_bytes=b['M_bytes'],
                         correct_position=b['correct_position'],original_author_position=b['author_position'])
    need(len(targets)==N and len({x['M_sha256'] for x in targets.values()})==N and
         Counter(x['correct_position'] for x in targets.values())=={'A':75,'B':75},'Complete B panel and frozen option balance')
    for batch in BATCHES:
        rs=sorted((rid for rid,t in targets.items() if t['author_batch']==batch),key=lambda rid:targets[rid]['original_author_position'])
        need(len(rs)==K and [targets[r]['original_author_position'] for r in rs]==list(range(K)),'Full original tranche')
        for i,rid in enumerate(rs,1):
            targets[rid]['author_position']=i
            targets[rid]['image']=f'images/{i:03d}_{rid}.jpg'
    # Freeze later reviewer grouping now, before new questions exist; shuffle
    # independently from author order, keep one target per component.
    ranked=sorted(targets,key=lambda rid:(key('verify_split',rid),rid))
    for i,rid in enumerate(ranked):
        targets[rid]['verifier_batch']=VERIFIERS[i//K]
        targets[rid]['verifier_position']=i%K+1
        targets[rid]['verifier_id']=key('new_verifier_id',rid)[:24]
    need(len({t['verifier_id'] for t in targets.values()})==N and
         not ({t['verifier_id'] for t in targets.values()}&(old_ids|set(targets))), 'New verifier IDs')
    return targets,retained


def author_rules(original):
    return original+'\n\nFILE BINDING REQUIREMENT: Each JPEG is named with a 3-digit sequence and a unique ID. Match the actual file to its exact `image` path and `id` in review_packet.json; do not rely on thumbnail or attachment order. Inspect the actual pixels of each named JPEG before writing its item. Do not use a guessed description, a result from another file, or a vision-free answer. If even one file is inaccessible, explicitly abstain for that file (empty question, correct, foil; explain access failure in evidence). Copy the image path verbatim from submission_template.json. Never alter IDs, image paths, packet_sha256, schema, or the packet. Return exactly one JSON response file after checking all 25 entries.'


def lock_files(d,a,rules,vr,rows,pairs,proto,pins):
    targets,retained=make_plan(rows,pairs)
    protocol=dict(version='step46a_all_B_reauthor_outcome_blind_remedial_v1',seed=SEED,source_manifests=pins,
        script_sha256=own(),parent_step45a_protocol_sha256=sha(proto),
        scope='Separate methodological follow-up after Step45 pre-inference sample gate failure; same 150 selected components and targets, not a fresh independent cohort. No original primary efficacy result can be rescued.',
        authoring='Reauthor every B target (including all previously passing, failed and abstained B rows), preserve every original A item and A disposition exactly. Original B batch, target image and evaluation key position fixed. Fresh isolated author contexts. New opaque IDs and ordinal filenames; exact explicit image path binding. No old B question text/key/outcome, prior scores, A question, history, sketch, alias or episode exposed. One attempt per packet; true abstention kept. Record actual author identity and provenance; ChatGPT recommended uniformly, deviations recorded.',
        verification='Verify all newly authored non-abstained B questions in the prelocked independently shuffled B verifier batches, exact same visual-only Step41C rules: only original image, question, hash-shuffled choices, new opaque verifier ID and exact image filename. No author key/rationale, old B labels, prior outcomes, A items, history, sketch or episode. Distinct fresh contexts from authors; prefer a different capable model family where practical, actual provenance mandatory; same-family overlap descriptive, not exclusion. No retries or replacement. Prior 150 A checks carried forward without new review.',
        verifier_rules=vr,author_rules=author_rules(rules),minimum_complete_pairs=MIN_PAIRS,
        pair_gate='Only complete A/B pairs; A is exactly the prior accepted item; B must be author-ok and new blind verifier A/B exactly agrees with key. Any other decision or abstention excludes pair. No missing-pair replacement, relabel, or resampling.',
        model_and_evaluation='Use the exact frozen Step45A model, renderer, route feature rule, cap2, matched null, seeds, endpoints, unknown bounds, paired inference and cost definitions. No route retuning. Retain same numerical conjunctive criterion (>=135 complete pairs, >=10000 accepted null draws, adjusted lower accuracy and lower byte-saving both >0) as a separately labeled remedial-follow-up criterion; never original prospective primary or independent replication. Report attrition and all-150 bounds. Endpoint lock and separate explicit call authorization required; if new sample gate fails, no positive follow-up.',
        maximum_generation_attempts=MAX_ENDPOINTS,frozen_upper=600,new_sketch_writes=0,
        cost_note='Reuse exact Step45B notes, including omissions. Report all original 300 writer attempts in cold cost. Separately report additional external reauthor/review effort; no claim of free repair or independent test.',
        limits=['Step45 primary remains failed before evaluation.', 'All B chosen for procedural restart after observed label attrition, not a new sample; A selectively retained by whole role and was already verified. Authors/verifiers may share model family. New external image access is not certified by IDs or hashes. No endpoint outcome access before revised route lock.'])
    report=dict(status='step46a_reauthored_design_locked_no_inference',script_sha256=own(),source_manifests=pins,
        locked_components=N,original_A_questions_retained=N,B_targets_to_reauthor=N,old_B_questions_retired_for_followup=N,
        previous_B_passes_also_reauthored=77,previous_B_failures_and_abstentions_also_reauthored=73,
        author_packets=len(BATCHES),items_per_packet=K,planned_new_verification_items=N,
        original_target_images_preserved=2*N,original_writer_attempts_reused=300,original_stored_sketches_reused=298,
        no_new_cohort=True,original_sample_gate_count=77,primary_minimum_complete_pairs=MIN_PAIRS,
        maximum_future_generation_attempts=MAX_ENDPOINTS,original_design_generation_ceiling=600,
        author_export_authorized=False,selection_sha256=sha(enc(targets)),retained_A_sha256=sha(enc(retained)),
        parent_step45a_protocol_sha256=sha(proto),followup_scope='Outcome-blind remedial follow-up on previously exposed images; not independent prospective replication.',**FLAGS)
    return {'selection_private.json':enc(targets),'retained_A_private.json':enc(retained),
            'protocol.json':enc(protocol),'step45a_protocol_frozen.json':proto,'summary.json':enc(report)},targets,retained,report


def lock(root,d,a,rules,vr):
    need(not (root/AUTHOR).exists() and not (root/SUBMITTED).exists(),'Author stage already exists')
    files,_,_,report=lock_files(d,a,rules,vr,*source(root,d,a,vr))
    return dict(report,design_manifest_sha256=a.seal(root/LOCK,files))


def replay_lock(root,d,a,rules,vr,pin):
    saved=a.read_stage(root/LOCK,pin)
    src=source(root,d,a,vr);files,targets,retained,report=lock_files(d,a,rules,vr,*src)
    need(saved==files,'Step46 design lock replay')
    return targets,retained,report,src[0]


def make_packets(a,targets,rows,rules):
    files,refs={},{};rules=author_rules(rules)
    for batch in BATCHES:
        group=sorted((rid for rid,t in targets.items() if t['author_batch']==batch),key=lambda r:targets[r]['author_position'])
        need(len(group)==K,'Batch size')
        items,blobs,bindings=[],{},{}
        for rid in group:
            t=targets[rid];old=rows[t['episode'],'B'];img=old['image']
            need(old['author_id']==t['old_author_id'] and sha(img)==t['M_sha256'] and len(img)==t['M_bytes'] and img[:2]==b'\xff\xd8','Exact original JPEG')
            items.append(dict(id=rid,image=t['image']));blobs[t['image']]=img;bindings[rid]=t
        packet=enc(dict(instructions=rules,return_filename=vjson(batch),items=items))
        template=dict(packet_sha256=sha(packet),reviewer='',provenance='model_assisted',items=[dict(**item,status='',question='',correct='',foil='',evidence='') for item in items])
        blobs.update({'review_packet.json':packet,'submission_template.json':enc(template)})
        data=a.archive(blobs);ref=dict(packet_sha256=sha(packet),archive_sha256=sha(data),bindings=bindings)
        verify_packet(a,batch,data,ref,rules,rows)
        files[vzip(batch)]=data;refs[batch]=ref
    need(sum(len(r['bindings']) for r in refs.values())==N,'All B targets exported exactly once')
    return files,refs


def verify_packet(a,batch,data,ref,rules,rows):
    need(sha(data)==ref['archive_sha256'],'Archive hash')
    group=sorted(ref['bindings'],key=lambda r:ref['bindings'][r]['author_position']);binds=ref['bindings']
    expected=[dict(id=r,image=binds[r]['image']) for r in group]
    names=[r['image'] for r in expected]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and len(z.namelist())==K+2 and set(z.namelist())==set(names)|{'review_packet.json','submission_template.json'},'Public members')
        need([n for n in z.namelist() if n.startswith('images/')]==names==sorted(names),'ZIP, packet and file order must agree')
        raw=z.read('review_packet.json')
        need(sha(raw)==ref['packet_sha256'] and a.strict_json(raw)==dict(instructions=rules,return_filename=vjson(batch),items=expected),'Public packet')
        need(a.strict_json(z.read('submission_template.json'))==dict(packet_sha256=sha(raw),reviewer='',provenance='model_assisted',items=[dict(**item,status='',question='',correct='',foil='',evidence='') for item in expected]),'Public template')
        for rid in group:
            b=binds[rid];img=z.read(b['image']);need(img==rows[b['episode'],'B']['image'] and sha(img)==b['M_sha256'],'Exact original pixel payload')


def author_files(a,rules,targets,rows,pin):
    files,refs=make_packets(a,targets,rows,rules)
    report=dict(status='step46a_reauthored_author_packets_ready',script_sha256=own(),design_manifest_sha256=pin,
        components=N,author_packets=len(BATCHES),exported_images=N,items_per_packet=K,ordered_filename_packet_zip_binding=True,
        unchanged_original_M_payloads_verified=N,author_export_authorized=True,old_B_questions_exported=0,
        A_questions_exported=0,sketch_values_exported=0,answer_keys_exported=0,prior_outcomes_exported=0,
        archive_hashes={b:r['archive_sha256'] for b,r in refs.items()},packet_hashes={b:r['packet_sha256'] for b,r in refs.items()},
        recommended_author_model_family='gpt',later_generation_slots_upper=MAX_ENDPOINTS,**FLAGS)
    files.update({'bindings_private.json':enc(refs),'summary.json':enc(report)})
    return files,refs,report


def prepare(root,d,a,rules,vr,pin,limit):
    need(limit==N,'Explicit authorization for exactly 150 image exports')
    need(not (root/SUBMITTED).exists(),'Author submission stage already exists')
    targets,_,_,rows=replay_lock(root,d,a,rules,vr,pin)
    files,_,report=author_files(a,rules,targets,rows,pin)
    return dict(report,author_manifest_sha256=a.seal(root/AUTHOR,files))


def validate(a,raw,ref):
    obj=a.strict_json(raw)
    need(isinstance(obj,dict) and set(obj)=={'reviewer','provenance','packet_sha256','items'}
         and obj['provenance']=='model_assisted' and isinstance(obj['items'],list),'Submission schema or provenance')
    rows=[];seen=set()
    for item in obj['items']:
        need(isinstance(item,dict) and set(item)=={'id','image','status','question','correct','foil','evidence'}
             and all(isinstance(v,str) for v in item.values()),'Exact item schema')
        rid=item['id'];need(rid in ref['bindings'] and rid not in seen and item['image']==ref['bindings'][rid]['image'], 'Exact unique ID and image path')
        seen.add(rid);rows.append({k:v for k,v in item.items() if k!='image'})
    clean=dict(obj,items=rows)
    # Retain the original Step45C semantic/formal rules. The additional image
    # field was checked above; this projection is for validation only.
    a.validate(clean,ref)
    return obj,{x['id']:x for x in obj['items']}


def locate(a,folder,batch,ref):
    pat=re.compile(re.escape(Path(vjson(batch)).stem)+r'(?: ?\(\d+\))?\.json')
    valid,rejected={},[]
    for p in sorted(folder.iterdir()):
        if not pat.fullmatch(p.name):continue
        try:
            need(p.is_file() and not p.is_symlink(),'Unsafe candidate')
            raw=p.read_bytes();obj,rows=validate(a,raw,ref);valid.setdefault(sha(raw),(p,raw,obj,rows))
        except (ValueError,TypeError,KeyError,OSError) as e:rejected.append(f'{p.name}: {e}')
    need(len(valid)==1,f'{batch}: expected one distinct valid submission; found {len(valid)}; rejected={rejected}.')
    return next(iter(valid.values()))


def collect(root,d,a,rules,vr,pin,author_pin,folder):
    need(folder.is_dir() and not folder.is_symlink(),'Submission directory required')
    targets,retained,_,rows=replay_lock(root,d,a,rules,vr,pin)
    old=a.read_stage(root/AUTHOR,author_pin)
    files,refs,_=author_files(a,rules,targets,rows,pin);need(files==old,'Exact author packet replay')
    out,items,authors={}, {}, {}
    for batch in BATCHES:
        p,raw,obj,rs=locate(a,folder,batch,refs[batch]);fam=d.declared_family(obj['reviewer'])
        authors[batch]=dict(file=p.name,reviewer=obj['reviewer'],provenance=obj['provenance'],sha256=sha(raw),declared_family=fam,recommendation_matches=fam=='gpt')
        out[vjson(batch)]=raw
        for rid,x in rs.items():
            need(rid not in items and rid in targets,'Unique reauthored item')
            items[rid]=dict(author_batch=batch,**x,binding=targets[rid])
    need(set(items)==set(targets) and len(items)==N and len(retained)==N,'All B dispositions and all A retained')
    counts=Counter(x['status'] for x in items.values());n=counts['ok'];need(n+counts['abstain']==N,'Complete B disposition')
    report=dict(status='step46a_reauthored_submissions_locked_verification_pending',script_sha256=own(),
        design_manifest_sha256=pin,author_manifest_sha256=author_pin,components=N,retained_unchanged_A=N,
        submitted_B_items=N,author_submissions_read=len(BATCHES),new_authored_questions=n,author_abstentions=counts['abstain'],
        item_status_counts=dict(counts),author_complete_pairs=n,author_incomplete_pairs=N-n,
        verification_items_required=n,eligible_pairs_before_new_verification_at_most=n,primary_minimum_complete_pairs=MIN_PAIRS,
        later_generation_slots_upper=min(MAX_ENDPOINTS,4*n),recommended_author_model_family='gpt',reviewers=authors,
        family_recommendations_matched=sum(x['recommendation_matches'] for x in authors.values()),family_labels_self_reported=True,
        no_rewriting_or_replacement=True,all_B_dispositions_preserved=True,semantic_verification_completed=False,**FLAGS)
    out.update({'authored_B_private.json':enc(items),'summary.json':enc(report)})
    return dict(report,author_submission_manifest_sha256=a.seal(root/SUBMITTED,out))


def self_test(root,d,a,rules,vr):
    from PIL import Image
    rows,pairs={},{}
    for i in range(N):
        e=f'R{i+1:03d}';scenario=f'fixture-{i%4}';items={}
        for j,r in enumerate(('A','B')):
            n=i*2+j;buf=io.BytesIO();Image.new('RGB',(8,8),((n%8)*32,((n//8)%8)*32,((n//64)%8)*32)).save(buf,format='JPEG',quality=100)
            img=buf.getvalue();rid=key('fixture_orig',e,r)[:24];batch=f'{r}{i//K+1:02d}'
            q=dict(id=rid,status='ok',question='What color?',correct='red',foil='blue',evidence='PRIVATE OLD LABEL')
            b=dict(scenario=scenario,alias=f'I{j+1}',M_sha256=sha(img),M_bytes=len(img),correct_position=('A','B')[i%2],author_position=i%K)
            rows[e,r]=dict(author_id=rid,author_batch=batch,binding=b,question=q,image=img)
            items[r]=dict(author_id=rid,M_sha256=sha(img),question=q['question'],review=dict(outcome='pass' if r=='A' or i%2==0 else 'unverifiable'),correct_position=b['correct_position'])
        pairs[e]=dict(scenario=scenario,eligible=items['B']['review']['outcome']=='pass',items=items)
    proto=enc({'mock':'original protocol'});pins={'mock':'pin'}
    files,targets,retained,report=lock_files(d,a,rules,vr,rows,pairs,proto,pins)
    need(len(targets)==N and retained=={e:p['items']['A'] for e,p in pairs.items()},'All B and only unchanged A carried')
    packets,refs=make_packets(a,targets,rows,rules)
    need(make_packets(a,targets,dict(reversed(list(rows.items()))),rules)==(packets,refs),'Deterministic packets')
    # Changing all previous B semantic content and decisions has zero effect on lock/export.
    altered=copy.deepcopy(rows);p2=copy.deepcopy(pairs)
    for e in p2:
        altered[e,'B']['question']['question']='DIFFERENT PRIVATE OLD QUESTION?'
        p2[e]['items']['B']['review']['outcome']='neither';p2[e]['eligible']=False
    need(lock_files(d,a,rules,vr,altered,p2,proto,pins)==(files,targets,retained,report) and make_packets(a,targets,altered,rules)==(packets,refs),'Previous B semantic outcome isolation')
    forms={}
    for batch in BATCHES:
        with zipfile.ZipFile(io.BytesIO(packets[vzip(batch)])) as z:
            t=a.strict_json(z.read('submission_template.json'))
        t['reviewer']='ChatGPT mock'
        for x in t['items']:x.update(status='ok',question='New mock color?',correct='red',foil='blue',evidence='Visible color.')
        forms[batch]=t
    forms['B03']['items'][0].update(status='abstain',question='',correct='',foil='',evidence='No clear visible evidence.')
    for b,t in forms.items():validate(a,enc(t),refs[b])
    def rejected(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected rejection')
    bad=copy.deepcopy(forms['B01']);bad['items'][0]['image']=bad['items'][1]['image']
    rejected(lambda:validate(a,enc(bad),refs['B01']))
    bad=copy.deepcopy(forms['B01']);bad['items'][0]['id']=bad['items'][1]['id']
    rejected(lambda:validate(a,enc(bad),refs['B01']))
    bad=copy.deepcopy(forms['B01']);bad['items'].pop();rejected(lambda:validate(a,enc(bad),refs['B01']))
    bad=copy.deepcopy(forms['B01']);bad['packet_sha256']='0'*64;rejected(lambda:validate(a,enc(bad),refs['B01']))
    # Exercise prepare and collect with real manifest, files and packets on a mock root.
    old_source=globals()['source']
    try:
        globals()['source']=lambda *args:(rows,pairs,proto,pins)
        with TemporaryDirectory() as td:
            rr=Path(td);(rr/BASE).mkdir(parents=True);down=rr/'downloads';down.mkdir()
            l=lock(rr,d,a,rules,vr);lp=l['design_manifest_sha256']
            rejected(lambda:prepare(rr,d,a,rules,vr,lp,149))
            pr=prepare(rr,d,a,rules,vr,lp,N);ap=pr['author_manifest_sha256']
            for b,t in forms.items():(down/vjson(b)).write_bytes(enc(t))
            duplicate=down/'step46a_author_B01 (1).json';duplicate.write_bytes((down/vjson('B01')).read_bytes())
            locate(a,down,'B01',refs['B01'])
            different=copy.deepcopy(forms['B01']);different['reviewer']='Different mock';duplicate.write_bytes(enc(different))
            rejected(lambda:locate(a,down,'B01',refs['B01']));duplicate.unlink()
            cr=collect(rr,d,a,rules,vr,lp,ap,down)
            need(cr['author_complete_pairs']==149 and cr['author_abstentions']==1 and cr['verification_items_required']==149,'Mock collection with abstention')
            need(collect(rr,d,a,rules,vr,lp,ap,down)==cr,'Idempotent exact mock replay')
            rejected(lambda:prepare(rr,d,a,rules,vr,lp,N));rejected(lambda:lock(rr,d,a,rules,vr))
    finally:globals()['source']=old_source
    return dict(status='step46a_reauthored_panel_self_test_passed',synthetic_components=N,synthetic_images=2*N,
        all_B_reauthored=True,unchanged_A_carryforward=True,old_B_semantics_isolation=True,exact_original_M_bytes=True,
        zip_packet_template_order=True,independent_future_verifier_split=True,strict_image_id_packet_binding=True,
        abstention_preserved=True,duplicate_conflict_rejected=True,mock_lock_prepare_collect=True,overwrite_guard=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('self-test','lock','prepare','collect'))
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--design-manifest');p.add_argument('--authorize-export-images',type=int)
    p.add_argument('--author-manifest');p.add_argument('--submissions-dir',type=Path)
    x=p.parse_args();root=x.root.resolve();d,a,rules,vr=dep(root)
    if x.action=='self-test':result=self_test(root,d,a,rules,vr)
    elif x.action=='lock':result=lock(root,d,a,rules,vr)
    elif x.action=='prepare':result=prepare(root,d,a,rules,vr,x.design_manifest,x.authorize_export_images)
    else:
        need(x.submissions_dir is not None,'Submission directory required')
        result=collect(root,d,a,rules,vr,x.design_manifest,x.author_manifest,x.submissions_dir.expanduser().resolve())
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=='__main__':main()
