#!/usr/bin/env python3
"""Step46B: verify all new B items, retain preverified A, no inference.
The original Step45 gate remains failed. This is a separate remedial follow-up.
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
OUT=BASE/'yanami_step46b_reauthored_verification_v1'
DECISION=BASE/'yanami_step46b_reauthored_decision_v1'
PARENT='experiments/step33/prepare_step46a_reauthored_panel.py'
PARENT_SCRIPT='23aca7299bda26ea1baac8b09ee45b68c1165591f4ed4dd8aa2dfc5f1dfe50f2'
DESIGN_PIN='e88029636588b0deec0df8fa97b9dd5a1e50d4d7c0f07d1bd2d999bd8acaf46e'
AUTHOR_PIN='ad4c62f7e24fc293361cc6e475d5c75f60f62c1c37c4d2b7e575e8222e840a0b'
SUBMISSION_PIN='bfd616d188cd030ba8a57255321e9a4bfecf0b6208523a6bfa1217153a3696d4'
AUTHOR_SHA=dict(zip((f'B{i:02d}' for i in range(1,7)),[
'291b6fafa716f7b9350b266bc1990b0d852738f6994d816a74450fb37289a004',
'02b5c66953df699cf7109a610261a140dd57120e1add252ff09b6f7dde637f36',
'7e70dc7b8157625c63c8ccbe779b5c488d75832ed41e1bd7307b47d9a9134edd',
'b1bf14201a67ed4feb2f69717d64ecce2933259cb68754436eb3b8f4612d608d',
'7ba4cc8d8095905617d43aad68f9fe49ccf7495071a72cd118a47f5eef6ab2e2',
'2d8d23ae09c7fa8b22d4b003c0a7a2a16c74ea11c94b1d3424c959b011f5ee87']))
N,K,MIN_PAIRS,MAX_ENDPOINTS=150,25,135,596
VS=tuple(f'V{i:02d}' for i in range(1,7))
SEED='BAMO-STEP46B-VERIFICATION-OPTIONS-V1-20261217'
CHOICES=('A','B','ambiguous','neither','unverifiable')
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,source_qa_values_read=0,
 test_qa_read=0,new_pool_histories_decoded=0,sketch_values_decoded=0,endpoint_outcomes_read=0,
 old_endpoint_outcomes_read=0,original_results_changed=False,original_labels_changed=False,
 source_step45_primary_gate_failed=True,source_step45_primary_evaluated=False,
 primary_evaluated=False,primary_positive_evidence=False,followup_evaluated=False,
 followup_positive_evidence=False,independent_replication=False,independent_human_gold=False,
 prospective_evidence=False,method_frozen_for_followup=True,inference_authorized=False,
 evaluation_authorized=False,per_query_routes_locked=False,endpoint_inference_authorized=False,
 calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False)

def need(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def key(*p):return sha(enc([SEED,*p]))
def vzip(v):return f'step46b_verify_{v}_only.zip'
def vjson(v):return f'step46b_verify_{v}.json'
def deps(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink(),'Missing Step46A script')
    raw=p.read_bytes();need(sha(raw)==PARENT_SCRIPT,'Pinned Step46A script mismatch')
    ns=dict(__name__='pinned_step46b_parent',__file__=str(p))
    exec(compile(raw,str(p),'exec'),ns)
    s=SimpleNamespace(**ns);d,a,ar,vr=s.dep(root)
    need(s.N==N and s.K==K and s.MIN_PAIRS==MIN_PAIRS and s.MAX_ENDPOINTS==MAX_ENDPOINTS
        and s.VERIFIERS==VS,'Pinned parent dimensions')
    return s,d,a,ar,vr

def guard(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    # No downstream artifacts may be inspected. This replaces the Step46A
    # pre-author guard only in an isolated in-memory namespace during replay.
    for pat in ('yanami_step45e*','yanami_step45f*','yanami_step45g*','yanami_step45h*','yanami_step45i*',
                'yanami_step46c*','yanami_step46d*','yanami_step46e*','yanami_step46f*'):
        need(not any((root/BASE).glob(pat)),'Downstream stage exists; stop')
    for p in (root/BASE).glob('yanami_step46b*'):
        need(p in (root/OUT,root/DECISION) and p.is_dir() and not p.is_symlink(),'Unexpected Step46B directory')

def load_sources(root,s,d,a,ar,vr,dp,ap,sp):
    guard(root)
    need((dp,ap,sp)==(DESIGN_PIN,AUTHOR_PIN,SUBMISSION_PIN),'Exact locked Step46A manifest pins required')
    ns=s.source.__globals__;old=ns['guard']
    try:
        ns['guard']=guard
        targets,retained,_,rows=s.replay_lock(root,d,a,ar,vr,dp)
    finally:
        ns['guard']=old
    old_author=a.read_stage(root/s.AUTHOR,ap)
    files,refs,_=s.author_files(a,ar,targets,rows,dp)
    need(files==old_author,'Exact Step46A author packet replay')
    submitted=a.read_stage(root/s.SUBMITTED,sp)
    need(set(submitted)=={s.vjson(b) for b in s.BATCHES}|{'authored_B_private.json','summary.json'},'Exact Step46A submission members')
    summary=a.strict_json(submitted['summary.json'])
    need(summary['status']=='step46a_reauthored_submissions_locked_verification_pending'
      and summary['script_sha256']==PARENT_SCRIPT and summary['design_manifest_sha256']==dp
      and summary['author_manifest_sha256']==ap and summary['new_authored_questions']==N
      and summary['author_abstentions']==0 and summary['retained_unchanged_A']==N
      and summary['author_complete_pairs']==N and summary['author_incomplete_pairs']==0
      and summary['source_step45_primary_gate_failed'] is True
      and summary['endpoint_inference_authorized'] is False
      and summary['semantic_verification_completed'] is False
      and summary['primary_evaluated'] is False and summary['followup_evaluated'] is False
      and set(summary['reviewers'])==set(AUTHOR_SHA),'Step46A submission state')
    items={};families={}
    for b in s.BATCHES:
        raw=submitted[s.vjson(b)]
        obj,rs=s.validate(a,raw,refs[b])
        record=summary['reviewers'][b]
        fam=d.declared_family(obj['reviewer'])
        need(sha(raw)==AUTHOR_SHA[b]==record['sha256'] and obj['reviewer']==record['reviewer']
          and obj['provenance']==record['provenance']=='model_assisted'
          and fam==record['declared_family']=='gpt','Pinned B author provenance')
        families[b]=fam
        for rid,x in rs.items():
            need(rid not in items and rid in targets and x['status']=='ok','Unique actual authored B')
            items[rid]=dict(author_batch=b,**x,binding=targets[rid])
    need(set(items)==set(targets) and len(items)==len(retained)==N and
      submitted['authored_B_private.json']==enc(items),'Exact all-B author join')
    images={rid:rows[t['episode'],'B']['image'] for rid,t in targets.items()}
    return targets,retained,items,images,families

def rules(vr):
    return vr+('\n\nEXACT FILE BINDING: For each item, match the actual JPEG to the exact image path '
       'and ID in review_packet.json. Never use attachment or thumbnail order alone. '
       'Open the actual pixels of each named file. If the corresponding image cannot be inspected '
       'reliably, choose unverifiable and explain the access limitation. Copy the image field '
       'verbatim from submission_template.json for every row. Do not add, delete or rename fields. '
       'Return exactly one JSON file after checking all items. Do not inspect any author materials.')

def options(v,uid,q):
    ps=sorted([q['correct'],q['foil']],key=lambda p:(key('options',v,uid,p),p))
    need(len(set(ps))==2,'Distinct options')
    return dict(zip(('A','B'),ps))

def assemble(a,vr,source,dp,ap,sp):
    targets,retained,items,images,families=source
    need(set(targets)==set(items)==set(images) and len(items)==len(retained)==N
      and {t['episode'] for t in targets.values()}==set(retained)
      and len({t['verifier_id'] for t in targets.values()})==N,'Complete frozen target panel')
    need(all(x['review']['outcome']=='pass' for x in retained.values()),'Unchanged passing A')
    files,refs={},{};rr=rules(vr)
    for v in VS:
        planned=sorted((rid for rid,t in targets.items() if t['verifier_batch']==v),
                       key=lambda rid:targets[rid]['verifier_position'])
        need(len(planned)==K and [targets[r]['verifier_position'] for r in planned]==list(range(1,K+1)),'Frozen batch order')
        public,bindings,blobs=[],{},{}
        for rid in planned:
            t=targets[rid];q=items[rid];img=images[rid]
            need(q['binding']==t and q['id']==rid and q['author_batch']==t['author_batch']
                 and sha(img)==t['M_sha256'] and len(img)==t['M_bytes'] and img[:2]==b'\xff\xd8','Exact author and JPEG binding')
            if q['status']=='abstain':continue
            need(q['status']=='ok','Unexpected author status')
            u=t['verifier_id'];fn=f"images/{t['verifier_position']:03d}_{u}.jpg"
            op=options(v,u,q)
            public.append(dict(id=u,image=fn,question=q['question'],options=op))
            bindings[u]=dict(episode=t['episode'],role='B',author_id=rid,old_author_id=t['old_author_id'],
                M_sha256=t['M_sha256'],M_bytes=t['M_bytes'],image=fn,
                expected='A' if op['A']==q['correct'] else 'B')
            blobs[fn]=img
        packet=enc(dict(instructions=rr,return_filename=vjson(v),items=public))
        template=dict(packet_sha256=sha(packet),reviewer='',provenance='model_assisted',
            items=[dict(id=x['id'],image=x['image'],choice='',reason='') for x in public])
        blobs.update({'review_packet.json':packet,'submission_template.json':enc(template)})
        raw=a.archive(blobs)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=[x['image'] for x in public]
            need(z.testzip() is None and [n for n in z.namelist() if n.startswith('images/')]==names==sorted(names)
               and len(z.namelist())==len(blobs) and set(z.namelist())==set(blobs)
               and all(z.read(n)==b for n,b in blobs.items()),'Exact deterministic packet and image replay')
        files[vzip(v)]=raw
        refs[v]=dict(packet_sha256=sha(packet),archive_sha256=sha(raw),bindings=bindings)
    n=sum(len(r['bindings']) for r in refs.values())
    need(n==sum(q['status']=='ok' for q in items.values()),'All authored B questions exactly once')
    report=dict(status='step46b_reauthored_blind_verification_ready',script_sha256=own(),
        parent_script_sha256=PARENT_SCRIPT,design_manifest_sha256=dp,author_manifest_sha256=ap,
        author_submission_manifest_sha256=sp,components=N,retained_unchanged_A=N,
        new_B_questions=n,author_abstentions=N-n,verifier_packets=len(VS),
        packet_item_counts={v:len(r['bindings']) for v,r in refs.items()},exported_images=n,
        original_M_payloads_verified=n,exact_frozen_verifier_split=True,ordered_filename_packet_zip_binding=True,
        author_key_exported=False,author_rationale_exported=False,retained_A_questions_exported=0,
        old_B_questions_exported=0,old_B_dispositions_exported=0,sketch_values_exported=0,
        prior_score_values_exported=0,evaluation_key_positions_preserved=True,
        verification_export_authorized=True,semantic_verification_completed=False,
        primary_minimum_complete_pairs=MIN_PAIRS,later_generation_slots_upper=min(4*n,MAX_ENDPOINTS),
        verifier_archives={v:r['archive_sha256'] for v,r in refs.items()},
        packet_hashes={v:r['packet_sha256'] for v,r in refs.items()},**FLAGS)
    protocol=dict(version='step46b_reauthored_B_blind_verification_v1',seed=SEED,
        parent_design_sha256=dp,parent_author_manifest_sha256=ap,parent_author_submission_manifest_sha256=sp,
        script_sha256=own(),rules_sha256=sha(rr.encode()),
        scope='All 150 newly reauthored B items; carry forward exact prior A items. Separate remedial follow-up, original Step45 gate remains failed.',
        gate='Only verifier A/B agreeing with author key passes. All other choices exclude the complete component; no replacements, rewrite, or retries. Minimum 135 of 150.',
        reviewer='Fresh isolated context per packet, different capable family preferred where practical; actual identities and overlap reported. No family-based exclusion.',
        limits='IDs and hashes bind files but do not certify semantic image access or human gold. Same-family errors and prior cohort exposure remain possible.')
    files.update({'bindings_private.json':enc(refs),'protocol.json':enc(protocol),'summary.json':enc(report)})
    return files,refs,report

def prepare(root,s,d,a,ar,vr,dp,ap,sp,limit):
    need(limit==N,'Explicit authorization for 150 image exports')
    need(not (root/DECISION).exists(),'Decision stage already exists')
    source=load_sources(root,s,d,a,ar,vr,dp,ap,sp)
    files,_,report=assemble(a,vr,source,dp,ap,sp)
    need(report['exported_images']==limit,'Unexpected author abstention in pinned actual panel')
    return dict(report,review_manifest_sha256=a.seal(root/OUT,files))

def validate(a,raw,ref):
    obj=a.strict_json(raw)
    need(isinstance(obj,dict) and set(obj)=={'packet_sha256','reviewer','provenance','items'}
      and obj['packet_sha256']==ref['packet_sha256'] and obj['provenance']=='model_assisted'
      and isinstance(obj['reviewer'],str) and obj['reviewer'].strip()
      and isinstance(obj['items'],list),'Packet hash/schema/provenance')
    out={}
    for x in obj['items']:
        need(isinstance(x,dict) and set(x)=={'id','image','choice','reason'}
          and all(isinstance(y,str) and y.strip() for y in x.values()),'Decision schema or missing evidence')
        uid=x['id']
        need(uid in ref['bindings'] and uid not in out and x['image']==ref['bindings'][uid]['image']
          and x['choice'] in CHOICES,'Exact ID/image path/choice')
        out[uid]=x
    need(set(out)==set(ref['bindings']),'Missing verifier item')
    return obj,out

def locate(a,folder,v,ref):
    pat=re.compile(re.escape(Path(vjson(v)).stem)+r'(?: ?\(\d+\))?\.json')
    found,invalid={},[]
    for p in sorted(folder.iterdir()):
        if not pat.fullmatch(p.name):continue
        try:
            need(p.is_file() and not p.is_symlink(),'Unsafe submission')
            raw=p.read_bytes();validate(a,raw,ref);found.setdefault(sha(raw),(p,raw))
        except (ValueError,TypeError,KeyError,OSError) as e:invalid.append(f'{p.name}: {e}')
    need(len(found)==1,f'{v}: expected one distinct valid submission, found {len(found)}; rejected={invalid}. Preserve only the intended valid file.')
    return next(iter(found.values()))

def decide(d,a,source,refs,verdicts):
    targets,retained,items,images,families=source
    need(set(verdicts)==set(refs)==set(VS),'All verifier batches required')
    records,reviewers={},{};relation=Counter();by_batch={}
    for v in VS:
        raw=verdicts[v];form,xs=validate(a,raw,refs[v]);fam=d.declared_family(form['reviewer'])
        reviewers[v]=dict(reviewer=form['reviewer'],provenance=form['provenance'],sha256=sha(raw),declared_family=fam)
        for uid,x in xs.items():
            b=refs[v]['bindings'][uid];rid=b['author_id'];t=targets[rid]
            need(rid not in records and t['episode']==b['episode'] and t['verifier_id']==uid
                 and t['verifier_batch']==v and t['M_sha256']==b['M_sha256'] and items[rid]['status']=='ok','Exact decision binding')
            af=families[t['author_batch']]
            rel='unclassified' if fam=='unclassified' or af=='unclassified' else ('same' if fam==af else 'different')
            relation[rel]+=1
            c=x['choice'];out='pass' if c==b['expected'] else ('disagree' if c in ('A','B') else c)
            records[rid]=dict(verifier=v,id=uid,choice=c,reason=x['reason'],outcome=out)
    need(set(records)=={r for r,q in items.items() if q['status']=='ok'},'All authored items reviewed once')
    for rid,q in items.items():
        if q['status']=='abstain':records[rid]=dict(outcome='author_abstain',reason='Preserved author abstention')
    need(set(records)==set(targets),'All dispositions preserved')
    pairs={};scenario_counts={}
    for rid,t in sorted(targets.items(),key=lambda x:x[1]['episode']):
        e=t['episode'];q=items[rid];pos=t['correct_position'];ar=copy.deepcopy(retained[e])
        need(ar['review']['outcome']=='pass','Retained A must pass')
        op={pos:q['correct'],('B' if pos=='A' else 'A'):q['foil']} if q['status']=='ok' else None
        br=dict(author_id=rid,original_author_id=t['old_author_id'],author_batch=t['author_batch'],
            alias=t['alias'],M_sha256=t['M_sha256'],M_bytes=t['M_bytes'],question=q['question'],
            options=op,correct_position=pos,author_status=q['status'],review=records[rid])
        out=records[rid]['outcome'];exc={} if out=='pass' else {'B':out}
        pairs[e]=dict(eligible=not exc,scenario=t['scenario'],exclusions=exc,items={'A':ar,'B':br})
        counts=scenario_counts.setdefault(t['scenario'],dict(locked=0,eligible=0,excluded=0,item_exclusions={}))
        counts['locked']+=1;counts['eligible' if not exc else 'excluded']+=1
        if exc:counts['item_exclusions'][out]=counts['item_exclusions'].get(out,0)+1
        by_batch.setdefault(t['author_batch'],Counter())[out]+=1
    need(set(pairs)==set(retained) and all(p['items']['A']==retained[e] for e,p in pairs.items()),'Every original A unchanged')
    counts=Counter(r['outcome'] for r in records.values());n=sum(p['eligible'] for p in pairs.values())
    need(n==counts['pass'],'Complete B pass/pair count')
    return pairs,dict(status='step46b_reauthored_verification_complete_no_inference',
        verifiers=reviewers,locked_components=N,retained_unchanged_A=N,planned_new_B_items=N,
        verified_new_B_items=N-counts['author_abstain'],new_B_item_counts=dict(counts),
        item_counts=dict(counts+Counter({'pass':N})),
        complete_verified_pairs=n,excluded_pairs=N-n,eligible_questions=2*n,
        excluded_by_episode={e:p['exclusions'] for e,p in pairs.items() if not p['eligible']},
        by_scenario=scenario_counts,new_B_dispositions_by_author_batch={b:dict(c) for b,c in sorted(by_batch.items())},
        reviewer_author_family_relation_counts=dict(relation),family_labels_self_reported=True,
        family_mismatch_not_a_semantic_exclusion=True,
        later_generation_slots_upper=min(4*n,MAX_ENDPOINTS),frozen_design_generation_ceiling=600,
        primary_minimum_complete_pairs=MIN_PAIRS,followup_sample_count_gate_met=n>=MIN_PAIRS,
        source_step45_primary_sample_count_gate_met=False,semantic_verification_completed=True,
        no_rewriting_or_replacement=True,all_dispositions_preserved=True,**FLAGS)

def collect(root,s,d,a,ar,vr,dp,ap,sp,rp,folder):
    need(folder.is_dir() and not folder.is_symlink(),'Submission directory required')
    source=load_sources(root,s,d,a,ar,vr,dp,ap,sp)
    existing=a.read_stage(root/OUT,rp)
    files,refs,_=assemble(a,vr,source,dp,ap,sp);need(files==existing,'Exact verification packet replay')
    verdicts={v:locate(a,folder,v,refs[v])[1] for v in VS}
    pairs,report=decide(d,a,source,refs,verdicts)
    report.update(script_sha256=own(),parent_script_sha256=PARENT_SCRIPT,design_manifest_sha256=dp,
        author_manifest_sha256=ap,author_submission_manifest_sha256=sp,review_manifest_sha256=rp)
    out={vjson(v):raw for v,raw in verdicts.items()}
    out.update({'pairs_private.json':enc(pairs),'summary.json':enc(report)})
    return dict(report,decision_manifest_sha256=a.seal(root/DECISION,out))

def self_test(s,d,a,ar,vr):
    from PIL import Image
    def rejected(f):
        try:f()
        except ValueError:return
        raise AssertionError('Expected rejection')
    targets,retained,items,images={},{},{},{}
    families={b:'gpt' for b in s.BATCHES}
    for i in range(N):
        e=f'R{i+1:03d}';rid=key('mock-author',i)[:24]
        buf=io.BytesIO();Image.new('RGB',(8,8),((i%8)*32,((i//8)%8)*32,((i//64)%8)*32)).save(buf,format='JPEG',quality=100)
        img=buf.getvalue()
        t=dict(episode=e,role='B',old_author_id=key('old',i)[:24],author_batch=f'B{i//K+1:02d}',
            scenario=f'mock-{i%4}',alias='I2',M_sha256=sha(img),M_bytes=len(img),correct_position=('A','B')[i%2],
            verifier_batch=VS[i//K],verifier_position=i%K+1,verifier_id=key('verify',i)[:24])
        targets[rid]=t;images[rid]=img;items[rid]=dict(id=rid,author_batch=t['author_batch'],
              status='ok',question='What color?',correct='red',foil='blue',evidence='PRIVATE AUTHOR REASON',binding=t)
        retained[e]=dict(author_id=key('A',i)[:24],question='PRIVATE OLD A',review=dict(outcome='pass'))
    src=(targets,retained,items,images,families);pins=(DESIGN_PIN,AUTHOR_PIN,SUBMISSION_PIN)
    files,refs,report=assemble(a,vr,src,*pins)
    need(report['exported_images']==N and all(len(r['bindings'])==K for r in refs.values()),'All packets complete')
    need(assemble(a,vr,(dict(reversed(list(targets.items()))),retained,items,images,families),*pins)==(files,refs,report),'Deterministic replay')
    altered=copy.deepcopy(items)
    for q in altered.values():q['correct'],q['foil']=q['foil'],q['correct'];q['evidence']='DIFFERENT PRIVATE RATIONALE'
    alt,_,_=assemble(a,vr,(targets,retained,altered,images,families),*pins)
    need(all(alt[vzip(v)]==files[vzip(v)] for v in VS),'Private key and rationale invariance')
    changed_A=copy.deepcopy(retained);changed_A['R001']['question']='OTHER PRIVATE A QUESTION'
    alt,_,_=assemble(a,vr,(targets,changed_A,items,images,families),*pins)
    need(all(alt[vzip(v)]==files[vzip(v)] for v in VS),'Private retained A isolation')
    forms={}
    for v in VS:
        with zipfile.ZipFile(io.BytesIO(files[vzip(v)])) as z:
            raw=z.read('review_packet.json')
            need(b'PRIVATE' not in raw,'No private content in public packet')
            form=a.strict_json(z.read('submission_template.json'))
        form['reviewer']='ChatGPT mock' if v=='V01' else 'Claude mock'
        for x in form['items']:x.update(choice=refs[v]['bindings'][x['id']]['expected'],reason='mock evidence')
        forms[v]=form;validate(a,enc(form),refs[v])
    for n in (135,134):
        fs=copy.deepcopy(forms)
        for x in fs['V01']['items'][:N-n]:x['choice']='unverifiable'
        pairs,r=decide(d,a,src,refs,{v:enc(f) for v,f in fs.items()})
        need(r['complete_verified_pairs']==n and r['followup_sample_count_gate_met']==(n>=135),'Frozen gate boundary')
        need(r['reviewer_author_family_relation_counts']=={'same':25,'different':125},'Family overlap not exclusion')
        need(all(p['items']['A']==retained[e] for e,p in pairs.items()),'Exact A carryforward')
    for field,value in [('image','WRONG'),('id','WRONG'),('choice','C'),('reason','')]:
        bad=copy.deepcopy(forms['V01']);bad['items'][0][field]=value
        rejected(lambda:validate(a,enc(bad),refs['V01']))
    bad=copy.deepcopy(forms['V01']);bad['items'].pop();rejected(lambda:validate(a,enc(bad),refs['V01']))
    bad=copy.deepcopy(forms['V01']);bad['items'].append(bad['items'][0]);rejected(lambda:validate(a,enc(bad),refs['V01']))
    bad=copy.deepcopy(forms['V01']);bad['packet_sha256']='0'*64;rejected(lambda:validate(a,enc(bad),refs['V01']))
    abst=copy.deepcopy(items);r=next(iter(abst));abst[r].update(status='abstain',question='',correct='',foil='',evidence='Unavailable')
    abst_src=(targets,retained,abst,images,families)
    _,abst_refs,arpt=assemble(a,vr,abst_src,*pins)
    ab_forms=copy.deepcopy(forms);v=targets[r]['verifier_batch'];uid=targets[r]['verifier_id']
    ab_forms[v]['items']=[x for x in ab_forms[v]['items'] if x['id']!=uid]
    ab_forms[v]['packet_sha256']=abst_refs[v]['packet_sha256']
    _,rpt=decide(d,a,abst_src,abst_refs,{v:enc(f) for v,f in ab_forms.items()})
    need(arpt['exported_images']==149 and rpt['new_B_item_counts']=={'pass':149,'author_abstain':1},'Preserve abstention')
    original=globals()['load_sources']
    try:
        globals()['load_sources']=lambda *args:src
        with TemporaryDirectory() as td:
            root=Path(td);(root/BASE).mkdir(parents=True);down=root/'downloads';down.mkdir()
            rejected(lambda:prepare(root,s,d,a,ar,vr,*pins,149))
            p=prepare(root,s,d,a,ar,vr,*pins,N)
            for v,f in forms.items():(down/vjson(v)).write_bytes(enc(f))
            dup=down/'step46b_verify_V01 (1).json';dup.write_bytes(enc(forms['V01']))
            locate(a,down,'V01',refs['V01'])
            bad=copy.deepcopy(forms['V01']);bad['reviewer']='Different mock';dup.write_bytes(enc(bad))
            rejected(lambda:locate(a,down,'V01',refs['V01']));dup.unlink()
            rp=p['review_manifest_sha256']
            cr=collect(root,s,d,a,ar,vr,*pins,rp,down)
            need(cr['complete_verified_pairs']==150 and cr['later_generation_slots_upper']==596,'Mock full decision')
            need(collect(root,s,d,a,ar,vr,*pins,rp,down)==cr,'Idempotent decision replay')
            rejected(lambda:prepare(root,s,d,a,ar,vr,*pins,N))
            bad=copy.deepcopy(forms['V01']);bad['items'][0]['choice']='neither'
            (down/vjson('V01')).write_bytes(enc(bad))
            rejected(lambda:collect(root,s,d,a,ar,vr,*pins,rp,down))
    finally:globals()['load_sources']=original
    return dict(status='step46b_reauthored_verification_self_test_passed',synthetic_components=N,
        synthetic_packets=6,synthetic_new_B_items=N,exact_frozen_split=True,private_key_and_rationale_isolation=True,
        retained_A_isolation=True,strict_image_path_binding=True,missing_duplicate_invalid_rejected=True,
        same_family_overlap_recorded=True,abstention_preserved=True,frozen_135_gate=True,
        deterministic_archives=True,conflicting_copies_rejected=True,mock_prepare_collect=True,
        overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('self-test','prepare','collect'))
    p.add_argument('--design-manifest');p.add_argument('--author-manifest');p.add_argument('--author-submission-manifest')
    p.add_argument('--review-manifest');p.add_argument('--authorize-export-images',type=int)
    p.add_argument('--submissions-dir',type=Path);x=p.parse_args()
    root=Path.cwd();s,d,a,ar,vr=deps(root)
    if x.action=='self-test':r=self_test(s,d,a,ar,vr)
    else:
        pins=(x.design_manifest,x.author_manifest,x.author_submission_manifest)
        need(pins==(DESIGN_PIN,AUTHOR_PIN,SUBMISSION_PIN),'Exact three manifest pins required')
        if x.action=='prepare':r=prepare(root,s,d,a,ar,vr,*pins,x.authorize_export_images)
        else:
            need(x.review_manifest and x.submissions_dir is not None,'Review manifest and submission directory required')
            r=collect(root,s,d,a,ar,vr,*pins,x.review_manifest,x.submissions_dir)
    print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
