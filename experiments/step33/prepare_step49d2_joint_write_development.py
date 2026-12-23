#!/usr/bin/env python3
"""Step49D2: disjoint development panel after Step49D failed sample gate.
No endpoint, writer, external data export or network download. All 144 locked
positions retained. Independent Gemma blind four-choice judgments are sealed
before native keys are joined. No replacement, no retries.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
SCRIPTS=Path('experiments/step33')
DESIGN=BASE/'captionqa_step49d2_joint_write_development_v1'
BIND=BASE/'captionqa_step49d2_native_binding_v1'
RUN=BASE/'captionqa_step49d2_blind_verifier_run_v1'
DEC=BASE/'captionqa_step49d2_native_decision_v1'
DP=SP=PP=None
OLD_DESIGN=BASE/'captionqa_step49c_joint_write_development_v1'
OLD_DEC=BASE/'captionqa_step49d_native_decision_v1'
OLD_DP='e4b4ac4e3085389103f5a3ffd49262bfc8fa40a917c23944e05b5eda573c6ec5'
OLD_SP='f9875eb19d7247bb1b0031f9cd5d4035a3dda73566649398bcd68ebcb00906f7'
OLD_PP='c8fbc6eab248ed82c42333ba8dd6157d1844c83fad3dcbc3886e8447e77847b7'
OLD_BP='3f058893c454937eaeb08d019d6f3c0a11761cee4e096f26997b08d41e613d37'
OLD_RP='e18ff088c7939faa0f40c9ea21aeaa8f594524801d3845eb4461501bc1d53f2b'
FAIL_PIN='95156bd23d0d55b1615d2520cbe34977aecc581710fb331a14511c7dfb2a1545'
PINS={
 'old_verify':('prepare_step49d_joint_write_native_verification.py','b31820a34fe847463b5d3e98e8f9dea7f9f57eb199c9bc95da6a983718ea1ce2'),
 'design':('prepare_step49c_joint_write_development.py','4bab924d14e23aa6f9cd23b34ee2d8478884c6e25bda0d7b824a839e58f18350'),
 'c5':('prepare_step48c5_captionqa_native_verification.py','62e19824bd0fdc22c87ff159ee9bbd3cf6de4d4407fea024edd87d88a673e091'),
 'c3':('prepare_step48c3_captionqa_panel_lock.py','7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4')}
N=36; PER_DOMAIN=9; H=4; MIN=16; CAP=262144
SEED=2026122101; Q_SEED=2026122102; POS_SEED=2026122103
FP=('raw_sha256','rgb_sha256','M_sha256'); FP_NUM=('bytes','width','height','M_bytes')
DOMAINS=('document','ecommerce','embodiedai','natural')
LABELS='ABCD'
ADAPTER_ERRORS={'blank_question','malformed_four_choices','duplicate_normalized_choices','blank_or_nontext_key','native_answer_not_unique_exact_text_match'}
FLAGS=dict(network_downloads=0,new_sketch_writes=0,endpoint_model_calls=0,endpoint_inference_authorized=False,
 evaluation_authorized=False,prior_endpoint_values_read=0,old_per_item_endpoint_values_read=0,
 raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,source_dataset_modified=False,
 original_results_changed=False,original_labels_changed=False,previous_step48_primary_changed=False,
 development_only=True,method_frozen_for_new_test=False,independent_human_gold=False,
 independent_replication=False,complete_prior_exposure_certified=False,prospective_evidence=False,
 primary_evaluated=False,primary_positive_evidence=False,calibration_authorized=False,risk_guarantee_claimed=False,
 official_evaluator_reproduced=False,context_truncation_certified=False,runtime_fit_verified=False)

def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def mod(root,key):
    f,pin=PINS[key];p=root/SCRIPTS/f
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,'Pinned dependency mismatch: '+str(p))
    name='_step49d2_'+key
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def coredeps(root):
    d=mod(root,'design');v=mod(root,'c5');c=mod(root,'c3');old=mod(root,'old_verify')
    need((24,H,MIN,DOMAINS)==(d.N,d.H,d.MIN,d.DOMAINS) and old.N==24 and old.H==H and v.MODEL==d.VERIFIER,'Frozen design and verifier identity')
    return SimpleNamespace(design=d,v=v,c=c)
def deps(root):
    x=coredeps(root);m=x.v.deps(root)
    m.design=x.design;m.v=x.v
    need(m.c.own()==PINS['c3'][1],'Exact C3 adapter')
    return m
def read_failed_summary(root,m):
    # Verify all prior decision member bytes, decode only summary; no old
    # question-level dispositions, private keys or eligible question values.
    a=m.design.verified(root/OLD_DEC,FAIL_PIN,{'summary.json','question_dispositions_private.json',
        'episode_dispositions_private.json','eligible_episodes_private.json','answer_keys_private.json'})
    s=json.loads(a['summary.json'])
    need(s['status']=='step49d_semantic_sample_gate_failed_stop' and s['script_sha256']==PINS['old_verify'][1] and
        s['design_manifest_sha256']==OLD_DP and s['selection_sha256']==OLD_SP and s['protocol_sha256']==OLD_PP and
        s['binding_manifest_sha256']==OLD_BP and s['verification_run_manifest_sha256']==OLD_RP and
        s['locked_images']==24 and s['locked_questions']==96 and s['verified_attempts']==96 and
        s['complete_verified_episodes']==15 and s['individually_eligible_questions']==84 and
        s['minimum_complete_verified_episodes']==16 and s['semantic_sample_gate_met'] is False and
        s['maximum_first_stage_attempts']==s['maximum_later_stage_attempts']==s['endpoint_model_calls']==0 and
        s['all_locked_images_quarantined_from_future_test'] is True and s['no_rewriting_or_replacement'] is True,
        'Expected preserved original failed gate')
    return s

def ranked(seq,seed,purpose,ident):
    return sorted(seq,key=lambda x:(sha(enc(['captionqa-step49d2-v1',seed,purpose,ident,x])),x))

def choose_new(rows,previous,per_domain=PER_DOMAIN):
    prev=set(previous);need(len(prev)==len(previous) and prev<=set(rows),'Prior ID coverage')
    residual={k:v for k,v in rows.items() if k not in prev}
    for key in FP:
        old={rows[k][key] for k in prev};new=[v[key] for v in residual.values()]
        need(len(new)==len(set(new)) and not old.intersection(new),'Exact raw/RGB/M prior collision '+key)
    pool={d:[] for d in DOMAINS}
    for cid,r in residual.items():
        qs=r['structurally_four_choice_indices']
        need(r['domain'] in pool and r['component_sha256']==cid and qs==sorted(set(qs)),'Structural row drift')
        if len(qs)>=H and r['M_bytes']<=CAP:pool[r['domain']].append(cid)
    out=[]
    for d in DOMAINS:
        ids=pool[d];need(len(ids)>=per_domain,'Insufficient domain capacity')
        for cid in ranked(ids,SEED,'image',d)[:per_domain]:
            r=rows[cid];qs=ranked(r['structurally_four_choice_indices'],Q_SEED,'query-order',cid)[:H]
            z=dict(domain=d,component_sha256=cid,row_index_zero_based=r['row_index_zero_based'],
                native_question_count=r['native_question_count'],structural_four_choice_count=len(r['structurally_four_choice_indices']),
                image_count=1,query_indices_in_frozen_order=qs,**{k:r[k] for k in FP+FP_NUM})
            z['display_option_permutations']=[ranked(list(range(4)),POS_SEED,'option-order',[cid,q]) for q in qs]
            out.append(z)
    for i,z in enumerate(out,1):z['episode_id']=f'R{i:03d}'
    need(len(out)==len({z['component_sha256'] for z in out})==per_domain*len(DOMAINS),'Selection cardinality')
    return out,{d:len(v) for d,v in pool.items()}

def protocol(m):
    # Reuse the exact original intervention and all writer/endpoint gates.
    p=m.design.protocol()
    p.update(status='step49d2_separate_development_design_not_confirmatory_or_inference_authorization',
        images=N,selection_seed=SEED,query_order_seed=Q_SEED,option_position_seed=POS_SEED,
        split='Separate development-only expansion after failed first sample gate (15/24). Exclude all prior 100 + 24 selected images regardless of status. Equal domain quotas, not population representative. All 36 newly locked images quarantined from future test or calibration. No pooling, no replacement, no further expansion if failed.',
        predecessor_failed_design_manifest_sha256=OLD_DP,predecessor_failed_decision_manifest_sha256=FAIL_PIN,
        design_adapted_after_prior_verification=True,independent_confirmatory_claim=False,
        predecessor_summary_only=True,no_further_expansion=True)
    p['stage_gates']['semantic']='>=16 complete verified episodes out of 36 fixed. No replacement. If failed, stop this development route; no further expansion.'
    p['caps']=dict(selected_questions=N*H,verification_attempts=N*H,first_stage_generation_attempts=4*N,
        later_stage_generation_attempts=4*N*(H-1),all_endpoint_and_writer_generation_attempts=4*N*H,
        total_local_attempts_including_verification=5*N*H)
    return p

def metadata_inputs(root,m):
    d=m.design;read_failed_summary(root,m)
    a=d.module(root/d.A_SCRIPT,d.A_SHA,'_step49d2_capacity')
    c=a.load_c3(root);need(a.C3_SHA==d.C3_SHA and c.N==100,'Pinned Step48 panel source')
    ca=json.loads(d.verified(root/d.CAPDIR,d.CAP_PIN,{'summary.json'})['summary.json'])
    da=d.verified(root/a.AUDIT,a.AP,c.AUDIT_MEMBERS)
    dd=d.verified(root/a.DESIGN,a.DP,{'summary.json','selection_private.json','protocol.json'})
    old=json.loads(dd['selection_private.json']);ds=json.loads(dd['summary.json'])
    rows=c.validate(json.loads(da['structural_rows_private.json']),json.loads(da['image_components_private.json']),json.loads(da['summary.json']))
    old2,q=c.select(rows);need(old==old2 and q==ds['selected_by_domain'],'Original Step48 selection replay')
    prev=[z['component_sha256'] for z in old]
    inv=a.inventory(rows,prev);need(all(ca[k]==v for k,v in inv.items()),'Step49A exact capacity replay')
    dd=d.verified(root/OLD_DESIGN,OLD_DP,{'summary.json','selection_private.json','protocol.json'})
    olddev=json.loads(dd['selection_private.json']);ods=json.loads(dd['summary.json'])
    need(sha(dd['selection_private.json'])==OLD_SP and sha(dd['protocol.json'])==OLD_PP and
        ods['status']=='step49c_joint_write_development_locked_no_inference' and
        ods['script_sha256']==PINS['design'][1] and json.loads(dd['protocol.json'])==d.protocol(),'Original failed development design identity')
    olddev2,_=d.choose(rows,prev);need(olddev==olddev2 and len(olddev)==24,'Original Step49C selection replay')
    for p,h in ods['pinned_scripts'].items():
        f=root/p;need(f.is_file() and not f.is_symlink() and sha(f.read_bytes())==h,'Pinned parent script mismatch '+p)
    prev+= [z['component_sha256'] for z in olddev]
    need(len(prev)==len(set(prev))==124 and len(rows)==573 and len(rows)-len(prev)==449,'Exact remaining pool')
    sel,counts=choose_new(rows,prev)
    need(sum(counts.values())==448,'H4 structural residual count') # previous 24 came from 472 H4-capable
    return sel,counts,ods['pinned_scripts']

def design_summary(m,sel,counts,pins):
    p=protocol(m)
    return dict(status='step49d2_joint_write_development_locked_no_inference',script_sha256=own(),
        source_failed_design_manifest_sha256=OLD_DP,source_failed_decision_manifest_sha256=FAIL_PIN,
        prior_failed_complete_verified_episodes=15,prior_failed_minimum=16,prior_failed_gate_preserved=True,
        structural_audit_manifest_sha256=m.c.AUDIT_PIN,old_panel_images_excluded=100,
        previous_development_images_excluded=24,total_prior_images_excluded=124,
        remaining_residual_images_before_selection=449,remaining_residual_images_unselected=413,
        locked_development_images=N,locked_question_slots=N*H,distinct_native_indices_per_image=H,
        minimum_complete_verified_episodes=MIN,H4_available_by_domain=counts,
        selected_by_domain=dict(Counter(z['domain'] for z in sel)),selected_M_bytes=sum(z['M_bytes'] for z in sel),
        selection_sha256=sha(enc(sel)),protocol_sha256=sha(enc(p)),pinned_scripts=pins,
        source_verifier_script_sha256=PINS['old_verify'][1],model_identity=m.design.MODEL,verifier_identity=m.design.VERIFIER,
        planned_attempt_ceiling=p['caps'],future_test_exclusion_all_selected=True,development_selection_locked=True,
        design_adapted_after_prior_verification=True,no_further_expansion=True,exact_disjoint_new_panel=True,
        prior_item_semantic_values_decoded=0,question_text_values_decoded=0,answer_key_values_decoded=0,
        image_pixels_decoded=0,parquet_data_pages_decoded=False,inference_authorized=False,verification_authorized=False,
        model_calls=0,judge_calls=0,**FLAGS)

def seal_design(root,files):
    out=root/DESIGN;need(not out.exists() and not out.is_symlink(),'Preserve existing design')
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.step49d2-',dir=out.parent) as t:
        p=Path(t)/'sealed';p.mkdir();b=enc({k:sha(v) for k,v in files.items()})
        for k,v in files.items():(p/k).write_bytes(v)
        (p/'manifest.json').write_bytes(b);need(not out.exists() and not out.is_symlink(),'Refuse overwrite');p.rename(out)
    return sha(b)

def lock(root,m,a):
    need(a.failed_decision_manifest==FAIL_PIN and a.authorize_development_components==N and
        a.confirm_local_noncommercial_research and os.environ.get('HF_HUB_OFFLINE')=='1',
        'Exact failed gate pin, 36 image authorization and offline confirmation')
    for d in (DESIGN,BIND,RUN,DEC):need(not (root/d).exists() and not (root/d).is_symlink(),'Preserve existing artifacts')
    sel,counts,pins=metadata_inputs(root,m);p=protocol(m);s=design_summary(m,sel,counts,pins)
    h=seal_design(root,{'summary.json':enc(s),'selection_private.json':enc(sel),'protocol.json':enc(p)})
    return dict(s,development_design_manifest_sha256=h)

def configure(root,m,dp):
    global DP,SP,PP
    need(isinstance(dp,str) and len(dp)==64 and all(x in '0123456789abcdef' for x in dp),'Exact D2 design manifest pin required')
    data=m.design.verified(root/DESIGN,dp,{'summary.json','selection_private.json','protocol.json'})
    DP=dp;SP=sha(data['selection_private.json']);PP=sha(data['protocol.json'])
    load_design(root,m)

def lineage():return dict(design_manifest_sha256=DP,selection_sha256=SP,protocol_sha256=PP,script_sha256=own(),
    design_script_sha256=own(),predecessor_design_script_sha256=PINS['design'][1],verifier_script_sha256=PINS['c5'][1],
    prior_failed_decision_manifest_sha256=FAIL_PIN,prior_failed_gate_preserved=True,no_further_expansion=True)

def guard(a):
    need(a.confirm_local_noncommercial_research and os.environ.get('HF_HUB_OFFLINE')=='1','Offline local noncommercial confirmation required')
def qid(e,t):return e+'_Q'+str(t)
def pngname(e):return 'V_'+e+'.png'
def mname(e):return 'M_'+e+'.jpg'
def load_design(root,m):
    data=m.design.verified(root/DESIGN,DP,{'summary.json','selection_private.json','protocol.json'})
    s=json.loads(data['summary.json']);sel=json.loads(data['selection_private.json']);p=json.loads(data['protocol.json'])
    expected,counts,pins=metadata_inputs(root,m)
    need(sel==expected and p==protocol(m) and s==design_summary(m,expected,counts,pins) and
        sha(data['selection_private.json'])==SP==s['selection_sha256'] and sha(data['protocol.json'])==PP==s['protocol_sha256'],
        'Full D2 selection and protocol replay')
    return sel

def project(c2,v,p,meta,wanted):
    """Materialize exactly four QA/image leaves with Arrow, semantically convert
    only locked scalars. One raw byte conversion per selected image."""
    pa,pq=c2.arrow();cols=v.leaves(meta);count=Counter();found={}
    with pq.ParquetFile(p) as f:
        for b in f.iter_batches(batch_size=4,columns=cols,use_threads=False,use_pandas_metadata=False):
            need(set(b.schema.names)=={'questions','images'} and len(b.schema.names)==2,'Exact projected roots')
            qa=b.column(b.schema.get_field_index('questions'));im=b.column(b.schema.get_field_index('images'))
            for ar,fields in ((qa,{'question','choices','answer'}),(im,{'bytes'})):
                need(c2.list_type(pa,ar.type) and pa.types.is_struct(ar.type.value_type) and set(x.name for x in ar.type.value_type)==fields,'Exact projected leaf structure')
            for i in range(b.num_rows):
                idx=count['rows_projected'];count['rows_projected']+=1;qs=qa[i];images=im[i]
                if qs.is_valid:
                    vs=qs.values;count['question_slots_materialized']+=len(vs);count['answer_slots_materialized']+=len(vs)
                    for c in vs.field('choices'):
                        if c.is_valid:count['option_slots_materialized']+=len(c.values)
                if images.is_valid:count['image_slots_materialized']+=len(images.values)
                if idx not in wanted:continue
                s=wanted[idx];need(qs.is_valid and len(qs.values)==s['native_question_count'],'Locked question count drift')
                need(images.is_valid and len(images.values)==1 and images.values[0].is_valid and images.values.field('bytes')[0].is_valid,'Locked singleton image drift')
                vs=qs.values;vals=[]
                for j in s['query_indices_in_frozen_order']:
                    need(0<=j<len(vs) and vs[j].is_valid,'Locked native index drift')
                    ch=vs.field('choices')[j];need(ch.is_valid and len(ch.values)==4 and ch.values.null_count==0,'Locked choice cardinality drift')
                    vals.append((vs.field('question')[j].as_py(),ch.as_py(),vs.field('answer')[j].as_py()))
                    count['selected_question_values_converted']+=1;count['selected_answer_values_converted']+=1;count['selected_option_values_converted']+=4
                raw=images.values.field('bytes')[0].as_py();need(isinstance(raw,bytes) and bool(raw),'Selected image bytes')
                count['selected_raw_images_converted']+=1;found[idx]=(vals,raw)
    need(count['rows_projected']==meta['rows'] and set(found)==set(wanted),'Source projection coverage')
    return found,dict(count)

def metadata(s,t):
    return dict(query_id=qid(s['episode_id'],t),episode_id=s['episode_id'],turn=t,domain=s['domain'],
        component_sha256=s['component_sha256'],M_sha256=s['M_sha256'],native_question_index=s['query_indices_in_frozen_order'][t-1])
def bind_episode(c,s,vals):
    need(len(vals)==H,'Four native questions required')
    norms=[c.normalized_option(q) if isinstance(q,str) and q.strip() else None for q,_,_ in vals]
    dup={q for q,n in Counter(x for x in norms if x is not None).items() if n>1}
    rows={};dis={};keys={}
    for t,(q,ch,a) in enumerate(vals,1):
        r=metadata(s,t);k=r['query_id']
        try:
            idx=c.native_key(q,ch,a)
        except ValueError as exc:
            need(str(exc) in ADAPTER_ERRORS,'Unexpected native key adapter error');rows[k]=dict(r,binding_status=str(exc));continue
        if norms[t-1] in dup:rows[k]=dict(r,binding_status='duplicate_normalized_question_within_episode');continue
        p=s['display_option_permutations'][t-1]
        d=dict(question=q,options={LABELS[i]:ch[j] for i,j in enumerate(p)})
        key=dict(correct_label=LABELS[p.index(idx)],native_correct_index=idx)
        need(d['options'][key['correct_label']]==ch[idx],'Exact native key binding')
        dis[k]=d;keys[k]=key;rows[k]=dict(r,binding_status='bound')
    return rows,dis,keys

def bind_members(sel,rows):
    bound_episodes={r['episode_id'] for r in rows.values() if r['binding_status']=='bound'}
    return {'summary.json','binding_rows_private.json','display4_private.json','answer_keys_private.json','verifier_jobs_private.json'}|{mname(s['episode_id']) for s in sel}|{pngname(e) for e in bound_episodes}
def bind(root,m,cap):
    need(cap==N*H,'Authorize exactly 144 frozen native question slots')
    for d in (BIND,RUN,DEC):m.scout.empty_out(root/d)
    sel=load_design(root,m)
    scout,files=m.c2.source(root)
    t=scout.read_seal(root/m.c2.FOOTER,m.c.INTAKE_PIN,m.c.INTAKE_MEMBERS)
    ts=json.loads(t['summary.json']);cache=json.loads(t['cached_payloads_private.json'])
    need(ts['source_revision']==m.c2.REV and ts['script_sha256']==m.c.C2_SHA and ts['noncommercial_local_research_confirmed'] and
        ts['source_rows']==657 and ts['footer_schema_projection_compatible'] and set(cache)==set(files)==set(DOMAINS),'Pinned source intake')
    import PIL
    pa,_=m.c2.arrow();need(pa.__version__==ts['pyarrow_version']=='18.1.0' and PIL.__version__=='13.0.0','Pinned PyArrow/Pillow')
    rows={};d4={};keys={};jobs=[];media={};proj={}
    for d in DOMAINS:
        wanted={s['row_index_zero_based']:s for s in sel if s['domain']==d};need(len(wanted)==PER_DOMAIN,'Domain quota')
        e=cache[d];p=Path(e['cache_path']);need(p.is_absolute() and e['source_path']==files[d]['path'],'Pinned cache identity')
        v=m.c2.verify_payload(p,files[d]);need(all(e[k]==z for k,z in v.items()),'Parquet digest mismatch')
        meta=m.c2.footer(p);need(all(ts['by_domain'][d].get(k)==z for k,z in meta.items()),'Footer mismatch')
        vv,c=project(m.c2,m.v,p,meta,wanted);proj[d]=c
        for i,(vals,raw) in vv.items():
            s=wanted[i];ep=s['episode_id'];fp,jpg=m.d.fp(raw,m.renderer)
            need(set(fp)==set(m.design.FP+m.design.FP_NUM) and all(s[k]==val for k,val in fp.items()) and sha(jpg)==s['M_sha256'] and len(jpg)==s['M_bytes'],'Exact raw/RGB/M media fingerprint')
            media[mname(ep)]=jpg
            r,disp,kk=bind_episode(m.c,s,vals);rows.update(r);d4.update(disp);keys.update(kk)
            if disp:
                png=m.v.original_png(raw,s);media[pngname(ep)]=png
                for k in disp:jobs.append(m.v.make_job(k,disp[k],png))
        print(json.dumps(dict(phase='native_selected_scalar_binding',domain=d,selected_images=PER_DOMAIN,selected_questions=PER_DOMAIN*H,bound_questions=sum(r['domain']==d and r['binding_status']=='bound' for r in rows.values()),model_calls=0)),flush=True)
    jobs.sort(key=lambda j:j['panel_id']);n=len(jobs)
    nee=sum(all(rows[qid(s['episode_id'],t)]['binding_status']=='bound' for t in range(1,H+1)) for s in sel)
    info=dict(status='step49d2_native_binding_complete_verification_pending' if nee>=MIN else 'step49d2_binding_sample_gate_failed',
        **lineage(),locked_images=N,locked_questions=N*H,bound_native_questions=n,binding_excluded_questions=N*H-n,
        complete_bound_episodes=nee,minimum_complete_verified_episodes=MIN,binding_sample_gate_met=nee>=MIN,
        verification_authorization_required=n if nee>=MIN else 0,
        binding_dispositions=dict(Counter(z['binding_status'] for z in rows.values())),
        by_domain={d:dict(Counter(z['binding_status'] for z in rows.values() if z['domain']==d)) for d in DOMAINS},
        verifier_identity=m.v.MODEL,original_resolution_PNGs=sum(k.endswith('.png') for k in media),
        exact_M_payloads_verified=N,exact_M_bytes=sum(len(v) for k,v in media.items() if k.endswith('.jpg')),
        reviewer_request_body_bytes=sum(j['serialized_body_bytes'] for j in jobs),projection=proj,
        question_text_values_converted=N*H,answer_key_values_converted=N*H,option_text_values_converted=N*H*4,
        raw_selected_image_values_converted=N,unselected_qa_values_semantically_examined=0,
        projection_scope='Whole Arrow leaves materialized in batches; only 144 locked native question/answer/choice scalars and 36 selected image bytes converted. No category/source/path leaves.',
        verifier_calls_executed=False,model_calls=0,judge_calls=0,**FLAGS)
    data={'summary.json':enc(info),'binding_rows_private.json':enc(rows),'display4_private.json':enc(d4),
        'answer_keys_private.json':enc(keys),'verifier_jobs_private.json':enc(jobs),**media}
    need(len(rows)==N*H and set(d4)==set(keys)=={j['panel_id'] for j in jobs} and set(data)==bind_members(sel,rows),'Binding member coverage')
    return dict(info,binding_manifest_sha256=m.scout.seal(root/BIND,data))

class Bodies:
    # Construct one verifier body at a time. Avoid holding four base64 copies
    # of every original-resolution PNG in memory.
    def __init__(self,v,jobs,rows,dis,data):
        self.v=v;self.jobs={j['group']:j for j in jobs};self.rows=rows;self.dis=dis;self.data=data
    def __getitem__(self,g):
        j=self.jobs[g];k=j['panel_id'];p=self.data[pngname(self.rows[k]['episode_id'])]
        b=self.v.body(self.dis[k],p);need(sha(enc(b))==j['request_sha256'],'Exact verifier body replay')
        return b

def read_binding(root,m,pin):
    sel=load_design(root,m);data,r=m.old.tree_reader(root/BIND,pin);s=r('summary.json');rows=r('binding_rows_private.json');d4=r('display4_private.json');jobs=r('verifier_jobs_private.json')
    expected={qid(z['episode_id'],t):metadata(z,t) for z in sel for t in range(1,H+1)}
    need(set(rows)==set(expected) and all(all(rows[k][a]==b for a,b in v.items()) for k,v in expected.items()) and
        all(s[k]==v for k,v in lineage().items()) and s['locked_questions']==N*H and s['bound_native_questions']==len(jobs),'Binding/selection identity')
    need(set(data)==bind_members(sel,rows),'Bound members')
    for z in sel:
        jpg=data[mname(z['episode_id'])];need(sha(jpg)==z['M_sha256'] and len(jpg)==z['M_bytes'],'Stored M identity')
    bound={k for k,x in rows.items() if x['binding_status']=='bound'}
    need(set(d4)==bound=={j['panel_id'] for j in jobs} and len(jobs)==len(bound)==len({j['group'] for j in jobs}) and jobs==sorted(jobs,key=lambda j:j['panel_id']),'Verifier request schedule')
    for j in jobs:
        k=j['panel_id'];p=data[pngname(rows[k]['episode_id'])]
        need(m.v.make_job(k,d4[k],p)==j,'Exact blind verifier request')
    return SimpleNamespace(sel=sel,data=data,read=r,summary=s,rows=rows,d4=d4,jobs=jobs,bodies=Bodies(m.v,jobs,rows,d4,data))

def authorization(pin,n,m):
    return dict(**lineage(),binding_manifest_sha256=pin,authorized_local_verification_calls=n,authorized_endpoint_calls=0,verifier_identity=m.v.MODEL)
def run_summary(x,v,pin,m):
    return dict(status='step49d2_blind_verification_complete_key_join_pending',**lineage(),binding_manifest_sha256=pin,
        verified_attempts=len(x.jobs),verdict_dispositions=dict(Counter(z['disposition'] for z in v.values())),
        semantic_acceptance_not_joined=True,private_key_values_decoded=0,verifier_identity=m.v.MODEL,verifier_provenance='local_model_assisted',
        model_calls=len(x.jobs),judge_calls=len(x.jobs),**FLAGS)
def run(root,m,pin,cap,resume):
    need(not (root/DEC).exists(),'Preserve sealed decision');x=read_binding(root,m,pin);n=len(x.jobs)
    need(0<n<=N*H and cap==n and x.summary['binding_sample_gate_met'] and x.summary['verification_authorization_required']==n,'Binding gate or exact verification authorization not met')
    out=root/RUN;a=authorization(pin,n,m);gp=root/BASE/'.step49d2_captionqa_verifier_guard'
    need(not gp.is_symlink(),'Unsafe journal guard')
    with gp.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);need(not out.is_symlink() and not (out/'manifest.json').exists(),'Preserve sealed verifier run')
        api,verify=m.v.api_for(m)
        if not resume:
            need(not out.exists(),'Existing run; resume only');verify();out.mkdir();m.a.journal(out/'authorization.json',a)
        else:
            need(out.is_dir() and not (out/'authorization.json').is_symlink() and m.a.read(out/'authorization.json')==a,'Resume authorization mismatch')
        try:v=m.v.execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            u=len(list((out/'verify/intents').glob('*.json')))
            return dict(status='step49d2_verifier_paused_attempt_consumed',attempt_slots_consumed=u,remaining_attempt_slots=n-u,resume_only=True,model_calls=u,judge_calls=u,**FLAGS)
        verify();s=run_summary(x,v,pin,m)
        for k,z in (('summary.json',s),('verdicts_private.json',v)):m.a.save_equal(out/k,z)
        need({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==m.v.run_members(x.jobs) and not any(p.is_symlink() for p in out.rglob('*')),'Verifier run coverage')
        return dict(s,verification_run_manifest_sha256=m.a.seal(out))

def disposition(row,key,v,s,display):
    if row['binding_status']!='bound':return row['binding_status']
    need(set(key)=={'correct_label','native_correct_index'} and type(key['native_correct_index'])==int and 0<=key['native_correct_index']<4,'Native private key')
    p=s['display_option_permutations'][row['turn']-1]
    need(key['correct_label']==LABELS[p.index(key['native_correct_index'])] and set(display['options'])==set(LABELS),'Exact frozen display key')
    d=v['decision']
    if d=='UNVERIFIED':return 'verifier_'+v['disposition']
    if d not in tuple(LABELS):return 'verifier_'+d.lower()
    return 'eligible' if d==key['correct_label'] else 'verifier_native_key_conflict'

def join(sel,rows,d4,keys,v):
    need(set(keys)==set(d4)==set(v)=={k for k,r in rows.items() if r['binding_status']=='bound'},'Private key and verdict coverage')
    eligible={};outkeys={};allrows={};eps={}
    for s in sel:
        ep=s['episode_id'];rj=[]
        for t in range(1,H+1):
            k=qid(ep,t);r=rows[k];need(all(r[a]==b for a,b in metadata(s,t).items()),'Exact episode/turn identity')
            d=disposition(r,keys.get(k),v.get(k),s,d4.get(k))
            allrows[k]=dict(r,disposition=d);rj.append(d)
        ok=all(x=='eligible' for x in rj)
        eps[ep]=dict(episode_id=ep,domain=s['domain'],component_sha256=s['component_sha256'],
            M_sha256=s['M_sha256'],disposition='eligible' if ok else 'excluded_incomplete_episode',question_dispositions=rj)
        if ok:
            ids=[qid(ep,t) for t in range(1,H+1)]
            eligible[ep]=dict(episode_id=ep,domain=s['domain'],component_sha256=s['component_sha256'],M_sha256=s['M_sha256'],
                questions=[dict(query_id=k,turn=t,display=d4[k]) for t,k in enumerate(ids,1)])
            outkeys.update({k:keys[k]['correct_label'] for k in ids})
    return allrows,eps,eligible,outkeys

def collect(root,m,pin,rp):
    m.scout.empty_out(root/DEC);x=read_binding(root,m,pin);data,r=m.old.tree_reader(root/RUN,rp)
    need(set(data)==m.v.run_members(x.jobs) and r('authorization.json')==authorization(pin,len(x.jobs),m),'Sealed verifier authorization/coverage')
    v={}
    for j in x.jobs:
        g=j['group'];i=r('verify/intents/'+g+'.json');z=r('verify/receipts/'+g+'.json')
        need(i==z['intent']==m.v.intent(j),'Exact verifier receipt binding');v[j['panel_id']]=m.v.parse_verdict(z['result'])
    need(v==r('verdicts_private.json') and run_summary(x,v,pin,m)==r('summary.json'),'Exact sealed verifier result replay')
    # Only here decode keys, after sealed verdicts have been independently replayed.
    keys=x.read('answer_keys_private.json')
    rows,eps,eligible,outkeys=join(x.sel,x.rows,x.d4,keys,v)
    n=len(eligible);need(len(rows)==N*H and len(eps)==N and len(outkeys)==n*H,'Complete episode join cardinality')
    s=dict(status='step49d2_joint_write_native_verification_complete_first_stage_pending' if n>=MIN else 'step49d2_semantic_sample_gate_failed_stop',
        **lineage(),binding_manifest_sha256=pin,verification_run_manifest_sha256=rp,
        locked_images=N,locked_questions=N*H,bound_native_questions=len(keys),verified_attempts=len(v),
        individually_eligible_questions=sum(z['disposition']=='eligible' for z in rows.values()),
        complete_verified_episodes=n,excluded_episodes=N-n,eligible_questions=n*H,
        question_dispositions=dict(Counter(z['disposition'] for z in rows.values())),
        episode_dispositions=dict(Counter(z['disposition'] for z in eps.values())),
        by_domain={d:dict(locked=sum(z['domain']==d for z in eps.values()),eligible=sum(z['domain']==d and z['disposition']=='eligible' for z in eps.values()),
            question_dispositions=dict(Counter(z['disposition'] for z in rows.values() if z['domain']==d))) for d in DOMAINS},
        minimum_complete_verified_episodes=MIN,semantic_sample_gate_met=n>=MIN,
        maximum_first_stage_attempts=4*n if n>=MIN else 0,maximum_later_stage_attempts=12*n if n>=MIN else 0,
        semantic_verification_completed=True,no_rewriting_or_replacement=True,all_locked_images_quarantined_from_future_test=True,
        reviewer_identity=m.v.MODEL,reviewer_provenance='local_model_assisted',
        scope='Development-only original-resolution four-choice verifier, no human gold. Retain every locked question and episode; all four must pass. Selection by verifier agreement before endpoint outcomes may favor visually clear items.',
        model_calls=0,judge_calls=0,**FLAGS)
    files={'summary.json':enc(s),'question_dispositions_private.json':enc(rows),'episode_dispositions_private.json':enc(eps),
        'eligible_episodes_private.json':enc(eligible),'answer_keys_private.json':enc(outkeys)}
    return dict(s,decision_manifest_sha256=m.scout.seal(root/DEC,files))

def reject(f):
    try:f()
    except ValueError:return
    raise AssertionError('Expected rejection')
def coretest(m):
    from PIL import Image
    import struct
    p=io.BytesIO();im=Image.new('RGB',(40,30),(20,80,160));im.save(p,format='PNG');raw=p.getvalue()
    fp=dict(bytes=len(raw),raw_sha256=sha(raw),width=40,height=30,rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',40,30)+im.tobytes()))
    png=m.v.original_png(raw,fp);reject(lambda:m.v.original_png(raw,dict(fp,raw_sha256='f'*64)))
    s=dict(episode_id='D001',domain='document',component_sha256=sha(b'c'),M_sha256=sha(b'M'),
        query_indices_in_frozen_order=[0,1,2,3],display_option_permutations=[[2,0,1,3],[0,1,3,2],[3,2,1,0],[1,0,3,2]])
    vals=[('question '+str(i),['a','b','c','d'],'b') for i in range(4)]
    rows,ds,keys=bind_episode(m.c,s,vals)
    _,ds2,_=bind_episode(m.c,s,[(q,c,'a') for q,c,k in vals])
    need(ds==ds2,'Private key independence')
    jobs=[m.v.make_job(k,ds[k],png) for k in sorted(ds)]
    bb=Bodies(m.v,jobs,rows,ds,{pngname('D001'):png})
    for j in jobs:
        b=bb[j['group']];need(b['messages'][0]['content']==m.v.PROMPT+enc(ds[j['panel_id']]).decode() and 'native_correct_index' not in b['messages'][0]['content'],'Only one public question in verifier input')
    v={k:dict(decision=key['correct_label'],reason='mock',disposition='valid_response') for k,key in keys.items()}
    rr,ep,e,kk=join([s],rows,ds,keys,v);need(len(e)==1 and len(kk)==4,'Four correct joins')
    v['D001_Q3']=dict(decision='AMBIGUOUS',reason='mock',disposition='valid_response')
    rr,ep,e,kk=join([s],rows,ds,keys,v);need(not e and not kk and len(rr)==4 and rr['D001_Q3']['disposition']=='verifier_ambiguous','One invalid excludes full episode')
    vals[1]=(' QUESTION 0 ',['a','b','c','d'],'b')
    rows,ds,keys=bind_episode(m.c,s,vals);need(rows['D001_Q1']['binding_status']==rows['D001_Q2']['binding_status']=='duplicate_normalized_question_within_episode' and len(keys)==2,'Duplicate normalized native question rejection')
    vals[1]=('different',['a','a','c','d'],'a');rows,ds,keys=bind_episode(m.c,s,vals);need(rows['D001_Q2']['binding_status']=='duplicate_normalized_choices','Adapter rejection')
    return dict(status='step49d2_core_test_passed',synthetic_questions=4,key_independent_display=True,original_RGB_lossless_binding=True,
        single_question_blind_body=True,whole_episode_exclusion=True,duplicate_question_rejected=True,invalid_native_key_preserved=True,model_calls=0)
def selftest(m):
    r=coretest(m);r.update(selection_test(m))
    # Reuse exact C5 mock durable-intent and no-retry checks against pinned runtime.
    inherited=m.v.coretest(m);need(inherited['strict_no_retry'] and inherited['mock_chat_posts']==4,'Inherited call-once test')
    pa,pq=m.c2.arrow();need(pa.__version__=='18.1.0','Pinned PyArrow')
    schema=pa.schema([('id',pa.string()),('images',pa.list_(pa.struct([('bytes',pa.binary()),('path',pa.string())]))),
        ('questions',pa.list_(pa.struct([('answer',pa.string()),('category',pa.list_(pa.string())),('choices',pa.list_(pa.string())),('question',pa.string()),('source',pa.string())]))),
        ('domain',pa.string()),('image_paths',pa.list_(pa.string()))])
    def q(i,j):return dict(answer='b',choices=['a','b','c','d'],question=f'question {i} {j}',category=['private'],source='private')
    rr=[dict(id=str(i),domain='document',images=[dict(bytes=b'raw'+str(i).encode(),path='private')],image_paths=['private'],questions=[q(i,j) for j in range(6)]) for i in range(4)]
    with TemporaryDirectory() as t:
        p=Path(t)/'fixture.parquet';pq.write_table(pa.Table.from_pylist(rr,schema=schema),p,row_group_size=2)
        wanted={1:dict(native_question_count=6,query_indices_in_frozen_order=[5,0,4,2]),3:dict(native_question_count=6,query_indices_in_frozen_order=[4,1,0,2])}
        found,counts=project(m.c2,m.v,p,m.c2.footer(p),wanted)
        need(set(found)=={1,3} and found[1][0][0]==('question 1 5',['a','b','c','d'],'b') and found[1][1]==b'raw1' and
             counts['question_slots_materialized']==24 and counts['selected_question_values_converted']==8 and counts['selected_answer_values_converted']==8 and counts['selected_option_values_converted']==32 and counts['selected_raw_images_converted']==2,'Exact multi-index selective projection')
    r.update(status='step49d2_joint_write_native_verification_self_test_passed',parquet_projection_test_run=True,
        synthetic_projected_rows=4,synthetic_selected_question_values=8,pyarrow_version=pa.__version__,
        inherited_strict_no_retry_test=True,mock_chat_posts=4);return r
def selection_test(m):
    rows={};prev=[]
    for d in DOMAINS:
        for j in range(15):
            cid=sha(enc([d,j]));r=dict(domain=d,component_sha256=cid,row_index_zero_based=j,native_question_count=8,
                structurally_four_choice_indices=list(range(3 if j==14 else 8)),bytes=100,width=10,height=10,M_bytes=CAP+1 if j==13 else 100)
            r.update({k:sha(enc([k,cid])) for k in FP});rows[cid]=r
            if j in (0,1):prev.append(cid)
    sel,n=choose_new(rows,prev)
    need(len(sel)==36 and all(v==11 for v in n.values()) and Counter(z['domain'] for z in sel)=={d:9 for d in DOMAINS},'36-image balanced design')
    need(choose_new(dict(reversed(list(rows.items()))),list(reversed(prev)))==(sel,n),'Deterministic disjoint selection')
    need(not set(prev)&{z['component_sha256'] for z in sel} and all(len(set(z['query_indices_in_frozen_order']))==4 for z in sel),'Exclude all prior and distinct slots')
    bad={k:dict(v) for k,v in rows.items()};key=next(k for k in bad if k not in prev);bad[key]['rgb_sha256']=bad[prev[0]]['rgb_sha256']
    reject(lambda:choose_new(bad,prev));reject(lambda:choose_new(rows,prev,12))
    p=protocol(m);need(p['caps']==dict(selected_questions=144,verification_attempts=144,first_stage_generation_attempts=144,later_stage_generation_attempts=432,all_endpoint_and_writer_generation_attempts=576,total_local_attempts_including_verification=720),'Attempt ceiling')
    need(p['writer']==m.design.protocol()['writer'] and p['endpoints']==m.design.protocol()['endpoints'] and
        p['stage_gates']['first_stage']==m.design.protocol()['stage_gates']['first_stage'] and p['no_further_expansion'],'Intervention unchanged')
    with TemporaryDirectory() as t:
        root=Path(t);ss=design_summary(m,sel,n,{});need(ss['locked_question_slots']==144 and ss['prior_failed_gate_preserved'] and ss['exact_disjoint_new_panel'],'Summary contract');files={'summary.json':enc(ss),'selection_private.json':enc(sel),'protocol.json':enc(p)}
        h=seal_design(root,files);need(m.design.verified(root/DESIGN,h,files)==files,'Sealed design')
        reject(lambda:seal_design(root,files));(root/DESIGN/'summary.json').write_bytes(b'bad')
        reject(lambda:m.design.verified(root/DESIGN,h,files))
    return dict(synthetic_selected_images=36,exact_prior_exclusion=True,deterministic_balanced_selection=True,
        stage_budget_arithmetic=True,intervention_unchanged=True,manifest_tamper_overwrite_guard=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('core-test','self-test','lock','bind','verify','resume','collect'))
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--design-manifest');p.add_argument('--binding-manifest')
    p.add_argument('--failed-decision-manifest');p.add_argument('--authorize-development-components',type=int)
    p.add_argument('--verification-run-manifest');p.add_argument('--authorize-native-questions',type=int)
    p.add_argument('--authorize-verification-calls',type=int);p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.action not in ('verify','resume'):need(a.authorize_verification_calls in (None,0),'No verification call authorization')
    if a.action!='bind':need(a.authorize_native_questions in (None,0),'No new native projection authorization')
    if a.action!='lock':need(a.authorize_development_components in (None,0),'No new selection authorization')
    if a.action=='core-test':
        m=coredeps(root);result=coretest(m);result.update(selection_test(m))
    elif a.action=='lock':
        result=lock(root,coredeps(root),a)
    else:
        m=deps(root)
        if a.action=='self-test':result=selftest(m)
        else:
            guard(a);configure(root,m,a.design_manifest)
            if a.action=='bind':result=bind(root,m,a.authorize_native_questions)
            elif a.action=='collect':result=collect(root,m,a.binding_manifest,a.verification_run_manifest)
            else:result=run(root,m,a.binding_manifest,a.authorize_verification_calls,a.action=='resume')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
