#!/usr/bin/env python3
"""Step48C.4: query-blind local CaptionQA sketch writing, after frozen panel.
Only exact image byte leaves are projected. Arrow may materialize unselected
image bytes when scanning row groups; only 100 locked images are converted
or rendered. No QA leaf, note-dependent selection, source export or download.
Reuse original Step35 writer and pinned Step45B/47E durable attempt machinery.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
SCRIPTS=Path('experiments/step33')
DESIGN=BASE/'captionqa_step48c3_panel_lock_v1'
LOCK=BASE/'captionqa_step48c4_sketch_write_lock_v1'
RUN=BASE/'captionqa_step48c4_sketch_write_run_v1'
DP='78255794e29e90dee482692c54687b4b56369dfac8f1f7e2ee6df30b719da69d'
SP='f60a3a02f241ca5bbfd48dbbffa12f7eda60d22ed09838a6599c361e315cc856'
PP='871d1e1ccfe6d3919b297f3852b784da19d10ec407c4d66011032e3259932050'
N=100; M_BYTES=4908511
PINS={
 'c3':(SCRIPTS/'prepare_step48c3_captionqa_panel_lock.py','7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4'),
 'parent':(SCRIPTS/'run_step47e_memeye_sketch_write.py','c830f8438b4f0c768085c4ebed63957afafb5efa9f6bd84798f367c3d639357d'),
}
FLAGS=dict(question_text_values_decoded=0,option_text_values_decoded=0,answer_key_values_decoded=0,
 question_or_answer_columns_projected=False,test_qa_read=0,prior_endpoint_values_read=0,
 network_downloads=0,judge_calls=0,endpoint_model_calls=0,endpoint_inference_authorized=False,
 evaluation_authorized=False,native_semantic_validity_verified=False,native_answer_keys_verified=False,
 raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,source_dataset_modified=False,
 original_results_changed=False,original_labels_changed=False,method_frozen_for_new_test=True,
 independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
 official_evaluator_reproduced=False,prospective_evidence=False,primary_evaluated=False,
 primary_positive_evidence=False,calibration_authorized=False,risk_guarantee_claimed=False,
 context_truncation_certified=False,runtime_fit_verified=False)


def need(x,msg):
    if not x:raise ValueError(msg)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def module(p,pin,name):
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,'Pinned dependency mismatch: '+str(p))
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s)
    sys.modules[name]=m;s.loader.exec_module(m);return m


def deps(root):
    c=module(root/PINS['c3'][0],PINS['c3'][1],'_captionqa48c3')
    parent=module(root/PINS['parent'][0],PINS['parent'][1],'_captionqa47e')
    m=parent.deps(root)  # verifies Step35, Step45B, Step33 acquisition and diagnostics pins
    c2=module(root/c.C2,c.C2_SHA,'_captionqa48c2_writer')
    renderer=module(root/m.d.RENDER,m.d.RENDER_PIN,'_captionqa_writer_renderer')
    scout=module(root/c2.SCOUT,c2.SCOUT_SHA,'_captionqa48c1_writer')
    m.c=c;m.c2=c2;m.scout=scout;m.renderer=renderer;m.parent=parent
    need(c.N==N and c.MIN==80 and m.d.MEMORY_CAP==262144,'Selection or writer protocol drift')
    return m


def image_name(h):return 'M_'+h+'.jpg'


def load_design(root,m,pin):
    need(pin==DP,'Exact Step48C.3 design manifest required')
    scout,files=m.c2.source(root)
    b=scout.read_seal(root/DESIGN,pin,{'summary.json','selection_private.json','protocol.json'})
    s=json.loads(b['summary.json']);sel=json.loads(b['selection_private.json']);pr=json.loads(b['protocol.json'])
    need(sha(b['selection_private.json'])==s['selection_sha256']==SP and
         sha(b['protocol.json'])==s['protocol_sha256']==PP and pr==m.c.protocol(m.d), 'Exact frozen selection/protocol mismatch')
    need(s['status']=='step48c3_captionqa_paired_panel_locked_writer_pending' and
         s['script_sha256']==PINS['c3'][1] and s['manifest_pins']==m.c.PINS and
         s['source_revision']==m.c2.REV and s['model_identity']==m.d.MODEL and
         s['locked_components']==s['selected_unique_M_hashes']==N and s['selected_M_bytes']==M_BYTES and
         s['selected_M_over_memory_cap']==0 and s['maximum_future_sketch_write_attempts']==N and
         s['expected_pillow_version']=='13.0.0' and s['expected_pyarrow_version']=='18.1.0' and
         s['writer_must_complete_before_QA_binding'] and s['no_replacement'] and
         s['model_calls']==s['question_text_values_decoded']==s['answer_key_values_decoded']==0,'Design receipt')
    raw=scout.read_seal(root/m.c2.OUT,m.c.AUDIT_PIN,m.c.AUDIT_MEMBERS)
    byid=m.c.validate(json.loads(raw['structural_rows_private.json']),json.loads(raw['image_components_private.json']),json.loads(raw['summary.json']))
    expected,quotas=m.c.select(byid)
    need(expected==sel and quotas==s['selected_by_domain'],'Selection replay mismatch')
    t=scout.read_seal(root/m.c2.FOOTER,m.c.INTAKE_PIN,m.c.INTAKE_MEMBERS)
    ts=json.loads(t['summary.json']);cache=json.loads(t['cached_payloads_private.json'])
    need(ts['source_revision']==m.c2.REV and ts['script_sha256']==m.c.C2_SHA and
         ts['pyarrow_version']==s['expected_pyarrow_version'] and ts['noncommercial_local_research_confirmed'] and
         ts['footer_schema_projection_compatible'] and ts['source_rows']==657 and set(cache)==set(files), 'Intake metadata mismatch')
    return s,sel,pr,ts,cache,files


def project_images(c2,path,meta,wanted):
    """Return selected raw byte objects only; exact one-column projection.
    Counts describe entire materialized image-byte projection, not pixel decodes.
    """
    pa,pq=c2.arrow();need(meta['projection_compatible'],'Incompatible footer')
    col=meta['projected_image_leaf'];need(col in ('images.list.element.bytes','images.list.item.bytes'),'Unexpected image leaf')
    found={};rows=slots=nonnull=0
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(batch_size=4,columns=[col],use_threads=False,use_pandas_metadata=False):
            need(batch.schema.names==['images'],'Unexpected projected column; stop')
            a=batch.column(0)
            need(c2.list_type(pa,a.type) and pa.types.is_struct(a.type.value_type) and
                 [x.name for x in a.type.value_type]==['bytes'] and c2.byte_type(pa,a.type.value_type.field('bytes').type),
                 'Unexpected nested image projection; stop')
            for scalar in a:
                idx=rows;rows+=1
                if scalar.is_valid:
                    vals=scalar.values.field('bytes');slots+=len(vals);nonnull+=len(vals)-vals.null_count
                if idx not in wanted:continue
                need(scalar.is_valid and len(scalar.values)==1 and scalar.values[0].is_valid and vals[0].is_valid,'Selected image no longer singleton')
                b=vals[0].as_py()
                need(isinstance(b,bytes) and bool(b) and idx not in found,'Missing selected image bytes')
                found[idx]=b
    need(rows==meta['rows'] and set(found)==set(wanted),'Selected image or source row coverage')
    return found,dict(rows_projected=rows,image_byte_slots_materialized=slots,nonnull_image_byte_slots=nonnull,
                      selected_raw_image_values_converted=len(found))


def reproduce_media(root,m,sel,ts,cache,files,expected_pillow):
    import PIL
    pa,_=m.c2.arrow()
    need(pa.__version__==ts['pyarrow_version']=='18.1.0' and PIL.__version__==expected_pillow=='13.0.0','Pinned PyArrow/Pillow version drift')
    payloads={};counts={}
    for domain in m.c.DOMAINS:
        wanted={x['row_index_zero_based']:x for x in sel if x['domain']==domain}
        e=cache[domain];p=Path(e['cache_path'])
        need(p.is_absolute() and e['source_path']==files[domain]['path'],'Source cache identity')
        verified=m.c2.verify_payload(p,files[domain]);need(all(e[k]==v for k,v in verified.items()),'Parquet payload digest mismatch')
        meta=m.c2.footer(p)
        need(all(ts['by_domain'][domain].get(k)==v for k,v in meta.items()),'Footer replay mismatch')
        raw,c=project_images(m.c2,p,meta,wanted)
        for idx,b in raw.items():
            s=wanted[idx];fp,jpg=m.d.fp(b,m.renderer)
            need(all(s[k]==v for k,v in fp.items()) and sha(jpg)==s['M_sha256'] and len(jpg)==s['M_bytes'], 'Selected raw/RGB/M identity mismatch')
            h=s['M_sha256'];need(h not in payloads,'Duplicate M')
            payloads[h]=jpg
        counts[domain]=dict(c,selected_pixels_decoded=len(raw))
        print(json.dumps(dict(phase='image_only_projection_and_selected_fingerprint_replay',domain=domain,**counts[domain],model_calls=0)),flush=True)
    need(len(payloads)==N and sum(map(len,payloads.values()))==M_BYTES,'Pinned selected M count/bytes')
    return payloads,counts


def schedule(m,sel,payloads):
    need(len(sel)==len(payloads) and set(payloads)=={x['M_sha256'] for x in sel},'Exact selected M coverage')
    jobs=[];bodies={}
    for h,raw in sorted(payloads.items()):
        # NO question index, domain, row identity or answer in body.
        need(raw[:2]==b'\xff\xd8' and sha(raw)==h,'Pinned M bytes')
        body=m.w.write_body(m.a,raw);k=sha(enc(body));g=sha(enc(['captionqa-step48c4-image-note-v1',h]))
        j=dict(group=g,M_sha256=h,M_bytes=len(raw),request_sha256=k,serialized_body_bytes=len(enc(body)),linked_questions=1)
        m.old.verify_body(m,body,j);jobs.append(j);bodies[g]=body
    jobs.sort(key=lambda j:(sha(enc(['captionqa-step48c4-order-v1',j['request_sha256']])),j['request_sha256']))
    need(len({j['request_sha256'] for j in jobs})==len(jobs)==len(bodies),'Distinct writer bodies')
    return jobs,bodies


def make_plan(m,sel,pr,payloads,counts,pin):
    jobs,bodies=schedule(m,sel,payloads)
    need(len(jobs)==N and sum(j['M_bytes'] for j in jobs)==M_BYTES,'Real panel size')
    need(set(counts)==set(m.c.DOMAINS) and sum(x['rows_projected'] for x in counts.values())==657 and
         all(counts[d]['rows_projected']==m.c.DOMAINS[d] and
             counts[d]['selected_raw_image_values_converted']==counts[d]['selected_pixels_decoded']==sum(x['domain']==d for x in sel) for d in counts), 'Projection accounting')
    info=dict(status='step48c4_captionqa_sketch_write_locked_authorization_pending',script_sha256=own(),design_manifest_sha256=pin,
        selection_sha256=SP,design_protocol_sha256=PP,locked_components=N,unique_target_M_payloads=N,unique_writer_requests=N,
        selected_M_payload_bytes=M_BYTES,writer_request_serialized_body_bytes=sum(j['serialized_body_bytes'] for j in jobs),
        selected_raw_rgb_M_fingerprints_reproduced=N,by_domain_projection=counts,parquet_data_pages_decoded=True,
        image_pixels_decoded=N,unselected_image_pixels_decoded=0,selected_raw_image_values_converted=N,
        image_byte_slots_materialized=sum(x['image_byte_slots_materialized'] for x in counts.values()),
        projected_columns='Exact images.list.*.bytes only; whole row-group image byte leaves may be materialized by Arrow. No QA leaves or image/path strings projected.',
        private_M_payloads_sealed_locally=True,writer_native_semantic_isolation=True,write_authorization_required=N,
        maximum_future_endpoint_attempts=6*N,model_calls=0,new_sketch_writes=0,write_authorized=False,**FLAGS)
    protocol=dict(version='step48c4_captionqa_query_blind_write_v1',design_manifest_sha256=pin,selection_sha256=SP,
        script_sha256=own(),source_scripts={str(p):h for p,h in PINS.values()}|{p:h for p,h in m.parent.PINS.values()}|{str(m.d.RENDER):m.d.RENDER_PIN,str(m.c.C2):m.c.C2_SHA},
        identity=m.d.MODEL,writer=pr['writer'],writer_job_sha256=sha(enc(jobs)),maximum_write_attempts=N,
        attempt_rule='One durable attempt intent before local chat; failed/receipt-missing attempt consumes slot. No retry, repair, replacement or QA binding until sealed completion.',
        **FLAGS)
    files={'summary.json':enc(info),'protocol.json':enc(protocol),'jobs_private.json':enc(jobs)}
    files.update({image_name(h):v for h,v in payloads.items()})
    return SimpleNamespace(jobs=jobs,bodies=bodies,files=files,info=info,payloads=payloads)


def offline_guard(confirm=True):
    need(confirm and os.environ.get('HF_HUB_OFFLINE')=='1','Confirm local noncommercial research; set HF_HUB_OFFLINE=1')


def later(root):
    return any(any((root/BASE).glob('captionqa_step48c'+str(i)+'_*')) for i in range(5,10))


def lock(root,m,pin,cap,confirm):
    offline_guard(confirm);need(cap==N,'Authorize exactly 100 selected image decodes')
    need(not (root/RUN).exists() and not later(root),'Writer started or later stage exists')
    m.scout.empty_out(root/LOCK)
    s,sel,pr,ts,cache,files=load_design(root,m,pin)
    payloads,counts=reproduce_media(root,m,sel,ts,cache,files,s['expected_pillow_version'])
    x=make_plan(m,sel,pr,payloads,counts,pin)
    return dict(x.info,write_lock_manifest_sha256=m.scout.seal(root/LOCK,x.files))


def check_lock(root,m,pin,lp):
    s,sel,pr,_,_,_=load_design(root,m,pin)
    members={'summary.json','protocol.json','jobs_private.json'}|{image_name(x['M_sha256']) for x in sel}
    data=m.scout.read_seal(root/LOCK,lp,members)
    payloads={x['M_sha256']:data[image_name(x['M_sha256'])] for x in sel}
    need(all(len(payloads[x['M_sha256']])==x['M_bytes'] and sha(payloads[x['M_sha256']])==x['M_sha256'] for x in sel),'M/selection binding')
    counts=json.loads(data['summary.json'])['by_domain_projection']
    x=make_plan(m,sel,pr,payloads,counts,pin)
    need(x.files==data,'Exact writer lock replay')
    return x


def auth(pin,lp,cap):return dict(design_manifest_sha256=pin,write_lock_manifest_sha256=lp,script_sha256=own(),authorized_write_calls=cap,authorized_judge_calls=0,noncommercial_local_research_confirmed=True)


def report(m,x,rs,pin,lp):
    need(set(rs)=={j['group'] for j in x.jobs},'Complete receipts')
    records={};notes={}
    for j in x.jobs:
        h=j['M_sha256'];z=m.w.sketch_result(m.old.validate_result(rs[j['group']]))
        status=z['status'];txt=z['text'];size=block=0
        need(status in ('stored','empty','over_byte_cap','failed','interrupted','context_flagged'),'Writer status')
        if status=='stored':
            size=len(txt.encode());need(0<size<=512,'Original note cap')
            b=m.w.block({'I0':txt});need(b==m.w.HEADER+enc({'I0':txt}).decode(),'Original note renderer')
            block=len(b.encode());notes[h]=txt
        else:need(txt is None,'Failed note retained without text')
        records[h]=dict(M_sha256=h,group=j['group'],status=status,text=txt,note_text_bytes=size,note_block_bytes=block,linked_questions=1)
    n=len(x.jobs);kept=len(notes);total=sum(z['note_block_bytes'] for z in records.values())
    summary=dict(status='step48c4_captionqa_sketch_write_complete_native_binding_pending',script_sha256=own(),
        design_manifest_sha256=pin,write_lock_manifest_sha256=lp,selection_sha256=SP,design_protocol_sha256=PP,
        locked_components=n,unique_target_M_payloads=n,write_attempts=n,stored_sketches=kept,missing_sketches=n-kept,
        write_status_counts=dict(Counter(z['status'] for z in records.values())),generation_status_counts=dict(Counter(z['status'] for z in rs.values())),
        stored_note_text_bytes_total=sum(z['note_text_bytes'] for z in records.values()),stored_single_note_block_bytes_total=total,
        mean_single_note_block_bytes=total/kept if kept else None,
        writer_request_M_payload_bytes=sum(j['M_bytes'] for j in x.jobs),writer_request_serialized_body_bytes=sum(j['serialized_body_bytes'] for j in x.jobs),
        interrupted_without_receipt=sum(z['status']=='interrupted' for z in rs.values()),model_calls=n,new_sketch_writes=n,write_authorized=True,
        note_failures_preserved_without_replacement=True,parquet_data_pages_decoded=False,image_pixels_decoded=0,
        sealed_M_payloads_replayed=n,writer_completed_before_QA_binding=True,
        attempt_count_contract='Durable intent slots, not necessarily actual successful HTTP POST count.',**FLAGS)
    return summary,records,notes


def members(x):return {'authorization.json','summary.json','write_results_private.json','sketches_private.json'}|{'write/'+s+'/'+j['group']+'.json' for j in x.jobs for s in ('intents','receipts')}


def run(root,m,pin,lp,cap,confirm,resume):
    offline_guard(confirm);need(pin==DP and cap==N,'Authorize exactly 100 durable writer attempt slots')
    x=check_lock(root,m,pin,lp);out=root/RUN;a=auth(pin,lp,cap)
    guard=root/BASE/'.step48c4_captionqa_writer_guard';need(not guard.is_symlink(),'Unsafe guard')
    with guard.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not out.is_symlink() and not (out/'manifest.json').exists() and not later(root),'Preserve sealed writer/later stage')
        api,verify=m.old.api_for(m)
        if resume:
            need(out.is_dir() and not (out/'authorization.json').is_symlink() and m.a.read(out/'authorization.json')==a,'Resume authorization mismatch')
        else:
            need(not out.exists(),'Existing incomplete run; use resume')
            verify();out.mkdir();m.a.journal(out/'authorization.json',a)
        try:rs=m.old.execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            used=len(list((out/'write/intents').glob('*.json')))
            return dict(status='step48c4_captionqa_writer_paused_attempt_consumed',attempt_slots_consumed=used,remaining_attempt_slots=N-used,
                model_calls=used,new_sketch_writes=used,write_authorized=True,resume_only=True,**FLAGS)
        verify()
        summary,rec,notes=report(m,x,rs,pin,lp)
        for k,v in (('summary.json',summary),('write_results_private.json',rec),('sketches_private.json',notes)):m.a.save_equal(out/k,v)
        need({z.relative_to(out).as_posix() for z in out.rglob('*') if z.is_file()}==members(x) and not any(z.is_symlink() for z in out.rglob('*')),'Final journal coverage')
        return dict(summary,write_run_manifest_sha256=m.a.seal(out))


def replay_write(root,m,pin,lp,rp):
    x=check_lock(root,m,pin,lp);data,r=m.old.tree_reader(root/RUN,rp)
    need(set(data)==members(x) and r('authorization.json')==auth(pin,lp,N),'Sealed writer coverage or authorization')
    rs={}
    for j in x.jobs:
        k=j['group'];i=r('write/intents/'+k+'.json');z=r('write/receipts/'+k+'.json')
        need(i==z['intent']==dict(cell=k,model=m.d.MODEL['tag'],digest=m.d.MODEL['digest'],request_sha256=j['request_sha256']),'Writer receipt request binding')
        rs[k]=m.old.validate_result(z['result'])
    s,rec,notes=report(m,x,rs,pin,lp)
    need(s==r('summary.json') and rec==r('write_results_private.json') and notes==r('sketches_private.json'),'Exact writer result replay')
    return s,rec,notes,x


def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Expected rejection')


def coretest(m):
    from PIL import Image
    raw=[];fps=[];payloads={}
    for i in range(100):
        b=io.BytesIO();Image.new('RGB',(40,30),(i,2*i,255-i)).save(b,format='PNG')
        t=b.getvalue();fp,jpg=m.d.fp(t,m.renderer);h=fp['M_sha256'];need(h not in payloads,'Synthetic media unique')
        raw.append(t);fps.append(fp);payloads[h]=jpg
    sel=[{'M_sha256':v['M_sha256'],'private_question':'synthetic secret','private_key':'A'} for v in fps]
    jobs,bodies=schedule(m,sel,payloads)
    need(len(jobs)==100,'Synthetic 100 writer schedule')
    need(schedule(m,[{'M_sha256':v['M_sha256'],'private_key':'B'} for v in fps],payloads)==(jobs,bodies),'Writer ignores QA')
    wrong=dict(payloads);h=next(iter(wrong));wrong[h]+=b'bad';reject(lambda:schedule(m,sel,wrong))
    x=SimpleNamespace(jobs=jobs[:8],bodies=bodies);seen=[]
    tag=m.d.MODEL['tag'];digest=m.d.MODEL['digest']
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=tag,digest=digest,context_length=32768)])
        need(path=='/api/chat' and sha(enc(body)) not in seen,'Mock retry');seen.append(sha(enc(body)));i=len(seen)
        if i==3:raise TimeoutError('mock')
        ans='字'*171 if i==2 else ' ' if i==4 else 'A visible color.'
        return dict(model=tag,done=True,done_reason='length' if i==5 else 'stop',prompt_eval_count=120,eval_count=2,message=dict(content=ans))
    with TemporaryDirectory() as td:
        out=Path(td)
        try:m.old.execute(m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:need(len(seen)==3,'Failure attempt consumed')
        else:raise AssertionError('Mock should pause')
        j=x.jobs[3];m.a.journal(out/'write/intents'/(j['group']+'.json'),dict(cell=j['group'],model=tag,digest=digest,request_sha256=j['request_sha256']))
        rs=m.old.execute(m,x,out,mock,lambda:None,True,False)
        need(len(seen)==7 and len(rs)==8 and rs==m.old.execute(m,x,out,mock,lambda:None,True,False),'No retry')
        s,rec,notes=report(m,x,rs,'mock-design','mock-lock')
        need(s['write_status_counts']=={'stored':3,'over_byte_cap':1,'failed':1,'interrupted':1,'empty':1,'context_flagged':1} and len(notes)==3,'Writer failure accounting')
        d=out/'sealed';v={'M_'+fps[0]['M_sha256']+'.jpg':payloads[fps[0]['M_sha256']],'summary.json':b'{}'}
        h=m.scout.seal(d,v);need(m.scout.read_seal(d,h,set(v))==v,'Private image seal')
        reject(lambda:m.scout.seal(d,v));(d/'summary.json').write_bytes(b'bad');reject(lambda:m.scout.read_seal(d,h,set(v)))
    return dict(status='step48c4_captionqa_writer_core_test_passed',synthetic_writer_targets=100,synthetic_mock_attempt_slots=8,mocked_chat_posts=7,
        actual_pinned_writer_and_renderer=True,exact_M_binding=True,query_blind_request_invariance=True,strict_no_retry=True,
        over_byte_cap_and_missing_notes_preserved=True,manifest_tamper_and_overwrite_guard=True,parquet_projection_test_run=False,model_calls=0,new_sketch_writes=0,**FLAGS)


def selftest(m):
    r=coretest(m);pa,pq=m.c2.arrow();need(pa.__version__=='18.1.0','Use pinned PyArrow 18.1.0')
    t=pa.schema([('id',pa.string()),('images',pa.list_(pa.struct([('bytes',pa.binary()),('path',pa.string())]))),
        ('questions',pa.list_(pa.struct([('answer',pa.string()),('category',pa.list_(pa.string())),('choices',pa.list_(pa.string())),('question',pa.string()),('source',pa.string())]))),('domain',pa.string()),('image_paths',pa.list_(pa.string()))])
    def im(b):return dict(bytes=b,path='synthetic path')
    data=[dict(id=str(i),images=images,questions=[dict(answer='SECRET KEY',category=['test'],choices=['one','two','three','four'],question='SECRET QUESTION',source='test')],domain='natural',image_paths=['unused'])
        for i,images in enumerate([[im(b'one')],[im(b'invalid'),im(b'multi')],[im(b'three')],None])]
    with TemporaryDirectory() as td:
        p=Path(td)/'projection.parquet';pq.write_table(pa.Table.from_pylist(data,schema=t),p,row_group_size=2)
        meta=m.c2.footer(p);found,c=project_images(m.c2,p,meta,{0,2})
        need(found=={0:b'one',2:b'three'} and c==dict(rows_projected=4,image_byte_slots_materialized=4,nonnull_image_byte_slots=4,selected_raw_image_values_converted=2),'Nested image-only projection')
        reject(lambda:project_images(m.c2,p,meta,{1}))
    r.update(status='step48c4_captionqa_writer_self_test_passed',parquet_projection_test_run=True,pyarrow_version=pa.__version__,synthetic_projected_rows=4,selected_raw_image_values_converted=2)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('core-test','self-test','lock','write','resume','verify'))
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--design-manifest');p.add_argument('--write-lock-manifest');p.add_argument('--write-run-manifest')
    p.add_argument('--authorize-image-decodes',type=int);p.add_argument('--authorize-write-calls',type=int);p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();root=a.root.resolve();m=deps(root)
    if a.action not in ('write','resume'):need(a.authorize_write_calls in (None,0),'No write authorization during offline action')
    if a.action!='lock':need(a.authorize_image_decodes in (None,0),'No pixel decode authorization during this action')
    if a.action=='core-test':r=coretest(m)
    elif a.action=='self-test':r=selftest(m)
    elif a.action=='lock':r=lock(root,m,a.design_manifest,a.authorize_image_decodes,a.confirm_local_noncommercial_research)
    elif a.action=='verify':
        offline_guard(a.confirm_local_noncommercial_research);s,_,_,_=replay_write(root,m,a.design_manifest,a.write_lock_manifest,a.write_run_manifest)
        r=dict(status='step48c4_captionqa_writer_exact_replay_verified',stored_sketches=s['stored_sketches'],write_run_manifest_sha256=a.write_run_manifest,model_calls=0,new_sketch_writes=0,**FLAGS)
    else:r=run(root,m,a.design_manifest,a.write_lock_manifest,a.authorize_write_calls,a.confirm_local_noncommercial_research,a.action=='resume')
    print(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=='__main__':main()
