#!/usr/bin/env python3
"""Step49D: bind and locally verify Step49C's four-question development episodes.
No endpoint, writer, external data export or network download. All 96 locked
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
DESIGN=BASE/'captionqa_step49c_joint_write_development_v1'
BIND=BASE/'captionqa_step49d_native_binding_v1'
RUN=BASE/'captionqa_step49d_blind_verifier_run_v1'
DEC=BASE/'captionqa_step49d_native_decision_v1'
DP='e4b4ac4e3085389103f5a3ffd49262bfc8fa40a917c23944e05b5eda573c6ec5'
SP='f9875eb19d7247bb1b0031f9cd5d4035a3dda73566649398bcd68ebcb00906f7'
PP='c8fbc6eab248ed82c42333ba8dd6157d1844c83fad3dcbc3886e8447e77847b7'
PINS={
 'design':('prepare_step49c_joint_write_development.py','4bab924d14e23aa6f9cd23b34ee2d8478884c6e25bda0d7b824a839e58f18350'),
 'c5':('prepare_step48c5_captionqa_native_verification.py','62e19824bd0fdc22c87ff159ee9bbd3cf6de4d4407fea024edd87d88a673e091'),
 'c3':('prepare_step48c3_captionqa_panel_lock.py','7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4')}
N=24; H=4; MIN=16; DOMAINS=('document','ecommerce','embodiedai','natural')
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
    name='_step49d_'+key
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def coredeps(root):
    d=mod(root,'design');v=mod(root,'c5');c=mod(root,'c3')
    need((N,H,MIN,DOMAINS)==(d.N,d.H,d.MIN,d.DOMAINS) and v.MODEL==d.VERIFIER,'Frozen design and verifier identity')
    return SimpleNamespace(design=d,v=v,c=c)
def deps(root):
    x=coredeps(root);m=x.v.deps(root)
    m.design=x.design;m.v=x.v
    need(m.c.own()==PINS['c3'][1],'Exact C3 adapter')
    return m
def lineage():return dict(design_manifest_sha256=DP,selection_sha256=SP,protocol_sha256=PP,script_sha256=own(),
    design_script_sha256=PINS['design'][1],verifier_script_sha256=PINS['c5'][1])
def guard(a):
    need(a.design_manifest==DP and a.confirm_local_noncommercial_research and os.environ.get('HF_HUB_OFFLINE')=='1',
        'Exact design pin, offline local noncommercial confirmation required')
def qid(e,t):return e+'_Q'+str(t)
def pngname(e):return 'V_'+e+'.png'
def mname(e):return 'M_'+e+'.jpg'
def load_design(root,m):
    data=m.design.verified(root/DESIGN,DP,{'summary.json','selection_private.json','protocol.json'})
    s=json.loads(data['summary.json']);sel=json.loads(data['selection_private.json']);pr=json.loads(data['protocol.json'])
    need(s['status']=='step49c_joint_write_development_locked_no_inference' and
        s['script_sha256']==PINS['design'][1] and s['selection_sha256']==sha(data['selection_private.json'])==SP and
        s['protocol_sha256']==sha(data['protocol.json'])==PP and pr==m.design.protocol() and
        s['model_calls']==s['question_text_values_decoded']==s['answer_key_values_decoded']==0 and
        s['future_test_exclusion_all_selected'] and s['locked_development_images']==N and s['locked_question_slots']==N*H and
        s['minimum_complete_verified_episodes']==MIN and s['development_only'] and not s['inference_authorized'],
        'Sealed Step49C design mismatch')
    need(len(sel)==N and [z['episode_id'] for z in sel]==[f'D{i:03d}' for i in range(1,N+1)] and
        Counter(z['domain'] for z in sel)=={d:6 for d in DOMAINS} and sum(z['M_bytes'] for z in sel)==s['selected_M_bytes']==1373379,
        'Exact development membership')
    for k in ('component_sha256','raw_sha256','rgb_sha256','M_sha256'):
        need(len({z[k] for z in sel})==N,'Duplicate sealed image identity')
    for z in sel:
        qs=z['query_indices_in_frozen_order'];ps=z['display_option_permutations']
        need(len(qs)==H and len(set(qs))==H and all(type(i)==int and 0<=i<z['native_question_count'] for i in qs) and
            len(ps)==H and all(sorted(p)==list(range(4)) for p in ps),'Frozen question or display indices')
        for t,j in enumerate(qs):
            need(ps[t]==m.design.ranked(list(range(4)),m.design.POS_SEED,'option-order',[z['component_sha256'],j]),'Option permutation replay')
    for p,h in s['pinned_scripts'].items():
        f=root/p;need(f.is_file() and not f.is_symlink() and sha(f.read_bytes())==h,'Changed parent script '+p)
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
    need(cap==N*H,'Authorize exactly 96 frozen native question slots')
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
        wanted={s['row_index_zero_based']:s for s in sel if s['domain']==d};need(len(wanted)==6,'Domain quota')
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
        print(json.dumps(dict(phase='native_selected_scalar_binding',domain=d,selected_images=6,selected_questions=24,bound_questions=sum(r['domain']==d and r['binding_status']=='bound' for r in rows.values()),model_calls=0)),flush=True)
    jobs.sort(key=lambda j:j['panel_id']);n=len(jobs)
    nee=sum(all(rows[qid(s['episode_id'],t)]['binding_status']=='bound' for t in range(1,H+1)) for s in sel)
    info=dict(status='step49d_native_binding_complete_verification_pending' if nee>=MIN else 'step49d_binding_sample_gate_failed',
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
        projection_scope='Whole Arrow leaves materialized in batches; only 96 locked native question/answer/choice scalars and 24 selected image bytes converted. No category/source/path leaves.',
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
    return dict(status='step49d_blind_verification_complete_key_join_pending',**lineage(),binding_manifest_sha256=pin,
        verified_attempts=len(x.jobs),verdict_dispositions=dict(Counter(z['disposition'] for z in v.values())),
        semantic_acceptance_not_joined=True,private_key_values_decoded=0,verifier_identity=m.v.MODEL,verifier_provenance='local_model_assisted',
        model_calls=len(x.jobs),judge_calls=len(x.jobs),**FLAGS)
def run(root,m,pin,cap,resume):
    need(not (root/DEC).exists(),'Preserve sealed decision');x=read_binding(root,m,pin);n=len(x.jobs)
    need(0<n<=N*H and cap==n and x.summary['binding_sample_gate_met'] and x.summary['verification_authorization_required']==n,'Binding gate or exact verification authorization not met')
    out=root/RUN;a=authorization(pin,n,m);gp=root/BASE/'.step49d_captionqa_verifier_guard'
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
            return dict(status='step49d_verifier_paused_attempt_consumed',attempt_slots_consumed=u,remaining_attempt_slots=n-u,resume_only=True,model_calls=u,judge_calls=u,**FLAGS)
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
    s=dict(status='step49d_joint_write_native_verification_complete_first_stage_pending' if n>=MIN else 'step49d_semantic_sample_gate_failed_stop',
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
    return dict(status='step49d_core_test_passed',synthetic_questions=4,key_independent_display=True,original_RGB_lossless_binding=True,
        single_question_blind_body=True,whole_episode_exclusion=True,duplicate_question_rejected=True,invalid_native_key_preserved=True,model_calls=0)
def selftest(m):
    r=coretest(m)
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
    r.update(status='step49d_joint_write_native_verification_self_test_passed',parquet_projection_test_run=True,
        synthetic_projected_rows=4,synthetic_selected_question_values=8,pyarrow_version=pa.__version__,
        inherited_strict_no_retry_test=True,mock_chat_posts=4);return r
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('core-test','self-test','bind','verify','resume','collect'))
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--design-manifest');p.add_argument('--binding-manifest')
    p.add_argument('--verification-run-manifest');p.add_argument('--authorize-native-questions',type=int)
    p.add_argument('--authorize-verification-calls',type=int);p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.action not in ('verify','resume'):need(a.authorize_verification_calls in (None,0),'No verification call authorization')
    if a.action!='bind':need(a.authorize_native_questions in (None,0),'No new native projection authorization')
    if a.action=='core-test':result=coretest(coredeps(root))
    else:
        m=deps(root)
        if a.action=='self-test':result=selftest(m)
        else:
            guard(a)
            if a.action=='bind':result=bind(root,m,a.authorize_native_questions)
            elif a.action=='collect':result=collect(root,m,a.binding_manifest,a.verification_run_manifest)
            else:result=run(root,m,a.binding_manifest,a.authorize_verification_calls,a.action=='resume')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
