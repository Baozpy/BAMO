#!/usr/bin/env python3
"""BAMO Step52B.0B: official public Visual7W Telling annotation archive scout.
Inspection only, not permission to evaluate. No images, no endpoint, no split selection.
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, sys, unicodedata, urllib.request, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

URL='https://ai.stanford.edu/~yukez/papers/resources/dataset_v7w_telling.zip'
SOURCE_PAGE='https://ai.stanford.edu/~yukez/visual7w/'
TOOLKIT='https://github.com/yukezhu/visual7w-toolkit'
PARENT=Path('results/step33/ai2d_step52b0a_source_scout_local_v1')
PARENT_PIN='681288b23f1f7fe113330b3fc4751f2444cadd1af077ac92512cf3cf42c1de82'
OUT=Path('results/step33/visual7w_step52b0b_telling_metadata_v1')
CACHE=Path.home()/'.cache/bamo/visual7w-step52b0b-telling-v1'
ARCHIVE='dataset_v7w_telling.zip'
MEMBER='dataset_v7w_telling.json'
CAP=64*1024**2
JSON_CAP=256*1024**2
CHUNK=1024**2
W=frozenset(('what','where','when','who','why','how'))
SPLITS=frozenset(('train','val','test','validation'))
class Guard(ValueError): pass
def need(ok,msg):
    if not ok: raise Guard(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def own():return sha(Path(__file__).read_bytes())
def jload(b):
    def unique(pairs):
        res={}
        for k,v in pairs:
            need(k not in res,'Duplicate JSON key, stop rather than re-interpret')
            res[k]=v
        return res
    return json.loads(b,object_pairs_hook=unique)
def safe_read(p):
    need(p.is_file() and not p.is_symlink(),'Missing or unsafe local file')
    return p.read_bytes()
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
    return h.hexdigest()
def parent_check(root):
    d=root/PARENT;m=safe_read(d/'manifest.json')
    need(sha(m)==PARENT_PIN,'AI2D scout manifest mismatch')
    members=jload(m)
    need(set(members)=={'protocol.json','summary.json','source_license.txt'},'AI2D parent member scope mismatch')
    for k,v in members.items():need(sha(safe_read(d/k))==v,'AI2D parent digest mismatch')
    s=jload(safe_read(d/'summary.json'))
    need(s['status']=='step52b0a_ai2d_metadata_scout_complete_source_selection_pending' and
         s['episodes_at_least_H_raw_only']['4']==614 and
         s['by_source_category']['foodChainsWebs']['raw_only_H4']==605 and
         s['source_license_certified'] is False and s['large_sample_collection_authorized'] is False,
         'Unexpected AI2D parent decision scope')
def protocol():
    return dict(stage='Step52B.0B',parent_manifest_sha256=PARENT_PIN,
        prior_AI2D_raw_H4=614,prior_AI2D_food_web_H4=605,
        source_page=SOURCE_PAGE,source_url=URL,toolkit=TOOLKIT,
        license_status='UNRESOLVED: inspect officially offered annotation release, not allowed to evaluate or redistribute source data based on toolkit code license',
        source_kind='Official Telling QA v1.1 annotation archive linked by original project page; no pointing questions or any image bundle',
        maximum_response_body_bytes=CAP,maximum_json_member_uncompressed_bytes=JSON_CAP,maximum_get_attempts=1,no_retry=True,no_redirect=True,
        qualification='Native image_id/filename grouping only, exact one record per image and unique question IDs; count nonblank distinct normalized question text, one nonblank answer plus exactly three distinct nonblank native distractors. No choices written/replaced; count all structural and >=2 native W-type variety for H=4. Preserve official split counts only, no BAMO assignment.',
        notes='This is not label-quality or visual-grounding verification. Source QA text, option text and key parsed mechanically, no image content acquired, no sample identifier or QA exported, no semantic judgments, no inference. Question types are not domains. No historical independence, pretrained exposure, permission or eligibility certification.',
        source_license_certified=False,source_data_selected=False,endpoint_inference_authorized=False,
        large_sample_collection_authorized=False,calibration_authorized=False,prospective_evidence=False)
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise Guard('Unexpected redirect; no automatic alternative source')
def receive(r,dest):
    need(r.status==200 and r.geturl()==URL,'Unexpected response status/source URL')
    need(r.headers.get('Content-Encoding','identity').lower()=='identity','Unexpected transport encoding')
    length=r.headers.get('Content-Length')
    if length is not None:
        need(length.isdigit() and 0<int(length)<=CAP,'Official response exceeds predeclared transfer cap')
    n=0;h=hashlib.sha256()
    with dest.open('xb') as f:
        while True:
            b=r.read(min(CHUNK,CAP-n+1))
            if not b:break
            need(n+len(b)<=CAP,'Metadata transfer cap exceeded')
            n+=len(b);h.update(b);f.write(b)
        need(n>0 and (length is None or int(length)==n),'Truncated or inconsistent response body')
    return n,h.hexdigest()
def plan(z):
    infos=z.infolist();names=[i.filename for i in infos]
    need(len(names)==len(set(names)),'Duplicate ZIP names')
    need(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names),'Unexpected archive path')
    files=[i for i in infos if not i.is_dir()]
    js=[i for i in files if PurePosixPath(i.filename).name==MEMBER]
    need(len(js)==1 and js[0].file_size<=JSON_CAP and not(js[0].flag_bits&1),'Unexpected native annotation ZIP layout; no fallback')
    # No image or other data member is opened. Reject an archive carrying a media payload.
    need(not any(PurePosixPath(i.filename).suffix.lower() in ('.png','.jpg','.jpeg','.webp','.gif','.bmp','.tif','.tiff','.mp4') for i in files),
         'Unexpected image/media payload; wrong archive')
    doc=[i for i in files if PurePosixPath(i.filename).name.lower().startswith(('license','licence','copying','readme','terms','notice'))]
    need(all(i.file_size<=1024**2 and not(i.flag_bits&1) for i in doc),'Oversized or encrypted notice')
    digest=sha(enc([(i.filename,i.file_size,i.compress_size,i.CRC,i.header_offset) for i in infos]))
    return js[0],doc,digest,len(infos)
def download(root,cache):
    parent_check(root)
    need(not cache.exists() and not cache.is_symlink(),'Cache already exists; do not overwrite')
    cache.parent.mkdir(parents=True,exist_ok=True)
    need(shutil.disk_usage(cache.parent).free>=CAP+8*CHUNK,'Insufficient cache space')
    opener=urllib.request.build_opener(NoRedirect())
    req=urllib.request.Request(URL,headers={'Accept-Encoding':'identity','User-Agent':'BAMO-source-scout/1.0'},method='GET')
    with TemporaryDirectory(dir=cache.parent) as t:
        d=Path(t)/'stage';d.mkdir()
        with opener.open(req,timeout=90) as r:
            headers={k:r.headers.get(k) for k in ('ETag','Last-Modified','Content-Type','Content-Length')}
            n,digest=receive(r,d/ARCHIVE)
        with zipfile.ZipFile(d/ARCHIVE) as z:
            _,docs,dd,m=plan(z)
        receipt=dict(status='step52b0b_visual7w_telling_annotation_cached',source_url=URL,
                     headers=headers,received_bytes=n,archive_sha256=digest,central_directory_digest=dd,
                     archive_member_count=m,notice_members=len(docs),network_gets=1,model_calls=0,
                     image_members_opened=0,question_members_opened=0,source_license_certified=False,
                     script_sha256=own(),protocol_sha256=sha(enc(protocol())))
        (d/'receipt.json').write_bytes(enc(receipt))
        need(not cache.exists(),'Refuse overwrite');d.rename(cache)
    print(json.dumps({**receipt,'cache_path':str(cache/ARCHIVE)},indent=2))
def norm(v):return ' '.join(unicodedata.normalize('NFKC',v).casefold().split())
def ident(v):return isinstance(v,str) and bool(v.strip()) or type(v) is int
def hist_counts(vals):
    return dict(images=len(vals),at_least_H={str(h):sum(n>=h for n in vals) for h in range(1,5)},
                histogram=dict(sorted(Counter(vals).items())))
def analyze(obj):
    need(isinstance(obj,dict) and isinstance(obj.get('images'),list),'Unexpected top-level source schema')
    ims=obj['images'];seen_ids=set();seen_files=set();qa_ids=set()
    per_split=defaultdict(list);raw=[];valid=[];rejected=Counter();types=Counter()
    by_split_types=defaultdict(Counter);h4_diverse=Counter();type_H4=Counter();parsed=0
    for im in ims:
        need(isinstance(im,dict) and ident(im.get('image_id')) and isinstance(im.get('filename'),str)
             and im['filename'].strip() and isinstance(im.get('qa_pairs'),list),'Unexpected image record schema')
        iid=str(im['image_id']);filename=im['filename']
        need(iid not in seen_ids and filename not in seen_files,'Duplicate image group/native filename; stop')
        seen_ids.add(iid);seen_files.add(filename)
        split=im.get('split');split=split if isinstance(split,str) and split in SPLITS else '__unrecognized__'
        qlist=im['qa_pairs'];parsed+=len(qlist);raw.append(len(qlist));count=0;imtypes=set()
        qnorms=Counter(norm(q['question']) for q in qlist if isinstance(q,dict) and isinstance(q.get('question'),str))
        for q in qlist:
            reason=None
            if not isinstance(q,dict) or not ident(q.get('qa_id')):reason='invalid_qa_id'
            else:
                qid=str(q['qa_id']);need(qid not in qa_ids,'Duplicate native QA ID; stop')
                qa_ids.add(qid)
                # Keep image-group binding if explicit QA image ID is present.
                if 'image_id' in q and str(q['image_id'])!=iid:reason='qa_image_id_mismatch'
                elif not isinstance(q.get('question'),str) or not norm(q['question']):reason='blank_or_invalid_question'
                elif qnorms[norm(q['question'])]!=1:reason='duplicate_normalized_question'
                elif not isinstance(q.get('answer'),str) or not norm(q['answer']):reason='blank_or_invalid_native_answer'
                elif not isinstance(q.get('multiple_choices'),list) or len(q['multiple_choices'])!=3 or not all(isinstance(x,str) and norm(x) for x in q['multiple_choices']):reason='not_three_nonblank_native_distractors'
                elif len({norm(x) for x in [q['answer'],*q['multiple_choices']]})!=4:reason='duplicate_normalized_choice'
            if reason:rejected[reason]+=1;continue
            count+=1
            typ=q.get('type',q.get('question_type'))
            typ=typ.casefold() if isinstance(typ,str) else ''
            typ=typ if typ in W else '__unrecognized__'
            types[typ]+=1;by_split_types[split][typ]+=1
            if typ in W:imtypes.add(typ)
        valid.append(count);per_split[split].append(count)
        if count>=4:
            h4_diverse['all_H4']+=1
            if len(imtypes)>=2:h4_diverse['H4_with_at_least_two_distinct_W_types']+=1
            if len(imtypes)>=3:h4_diverse['H4_with_at_least_three_distinct_W_types']+=1
            for t in imtypes:type_H4[t]+=1
    need(bool(ims) and parsed==sum(valid)+sum(rejected.values()),'Question accounting mismatch')
    need(sum(valid)>0,'No structural matches; native schema may differ, stop')
    return dict(source_image_records=len(ims),parsed_native_questions=parsed,valid_structural_native_four_choice_questions=sum(valid),
                question_rejections=dict(sorted(rejected.items())),native_before_checks=hist_counts(raw),
                structurally_eligible=hist_counts(valid),by_original_source_split={k:hist_counts(v) for k,v in sorted(per_split.items())},
                by_question_type=dict(sorted(types.items())),by_split_question_type={k:dict(sorted(v.items())) for k,v in sorted(by_split_types.items())},
                H4_type_diversity=dict(h4_diverse),H4_images_containing_type=dict(sorted(type_H4.items())),
                images_verified_against_image_files=False,actual_image_overlap_checked=False,
                question_values_mechanically_parsed=True,answer_values_mechanically_parsed=True,
                qa_text_or_answer_values_exported=False,sample_identifiers_exported=False)
def seal(out,files):
    need(not out.exists() and not out.is_symlink(),'Refuse overwrite')
    out.parent.mkdir(parents=True,exist_ok=True)
    m=enc({k:sha(v) for k,v in files.items()})
    with TemporaryDirectory(dir=out.parent) as t:
        d=Path(t)/'stage';d.mkdir()
        for k,v in {**files,'manifest.json':m}.items():(d/k).write_bytes(v)
        need(not out.exists(),'Refuse overwrite');d.rename(out)
    return sha(m)
def scout(root,cache):
    parent_check(root);need(not(root/OUT).exists(),'Refuse old output overwrite')
    f=cache/ARCHIVE;rb=safe_read(cache/'receipt.json');receipt=jload(rb)
    need(receipt.get('source_url')==URL and receipt.get('script_sha256')==own() and
         receipt.get('protocol_sha256')==sha(enc(protocol())) and
         f.is_file() and not f.is_symlink() and f.stat().st_size==receipt.get('received_bytes') and
         f.stat().st_size<=CAP and hash_file(f)==receipt.get('archive_sha256'),'Cache pin or file hash mismatch')
    with zipfile.ZipFile(f) as z:
        js,docs,dd,m=plan(z)
        need(dd==receipt['central_directory_digest'] and m==receipt['archive_member_count'],'Directory mismatch')
        # Read notices for CRC/checksum only, never export their contents or treat them as permission automatically.
        notices=[dict(member_name=d.filename,bytes=d.file_size,sha256=sha(z.read(d))) for d in docs]
        raw=z.read(js);r=analyze(jload(raw))
    report=dict(status='step52b0b_visual7w_telling_metadata_scout_complete_permission_pending',
                script_sha256=own(),protocol_sha256=sha(enc(protocol())),parent_manifest_sha256=PARENT_PIN,
                source_url=URL,source_archive_sha256=receipt['archive_sha256'],source_archive_bytes=f.stat().st_size,
                cached_download_receipt_sha256=sha(rb),native_annotation_sha256=sha(raw),
                central_directory_digest=dd,source_archive_notices=notices,
                source_license_certified=False,source_notice_contents_exported=False,source_license_manual_review_pending=True,
                **r,source_data_selected=False,model_calls=0,judge_calls=0,images_downloaded=0,
                images_decoded=0,new_network_requests_during_scout=0,raw_or_derived_qa_exported=False,
                raw_or_rendered_images_exported=False,samples_locked=0,samples_assigned_to_splits=0,
                historical_independence_certified=False,independent_human_gold=False,
                large_sample_collection_authorized=False,endpoint_inference_authorized=False,
                evaluation_authorized=False,calibration_authorized=False,prospective_evidence=False)
    pin=seal(root/OUT,{'protocol.json':enc(protocol()),'summary.json':enc(report)})
    print(json.dumps({**report,'source_scout_manifest_sha256':pin},indent=2,ensure_ascii=False))
def export(root,pin):
    d=root/OUT;mb=safe_read(d/'manifest.json');need(sha(mb)==pin,'Manifest pin mismatch')
    m=jload(mb);need(set(m)=={'protocol.json','summary.json'},'Unexpected member set')
    raw={k:safe_read(d/k) for k in m}
    need(all(sha(raw[k])==v for k,v in m.items()) and raw['protocol.json']==enc(protocol()) and
         jload(raw['summary.json'])['script_sha256']==own(),'Invalid sealed output')
    raw['manifest.json']=mb;target=root/(str(OUT)+'_aggregate.zip')
    need(not target.exists() and not target.is_symlink(),'Refuse overwrite')
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(raw.items()):z.writestr(k,v)
    with zipfile.ZipFile(target) as z:need(z.testzip() is None and all(z.read(k)==v for k,v in raw.items()),'Export validation failed')
    print(json.dumps(dict(status='step52b0b_visual7w_telling_aggregate_export_complete',path=str(target.relative_to(root)),
                          archive_sha256=hash_file(target),source_scout_manifest_sha256=pin,model_calls=0),indent=2))
def self_test():
    def q(i,t='what',opts=None):return dict(qa_id=i,question=f'question {i}',answer='A',multiple_choices=opts or ['B','C','D'],type=t)
    data={'images':[dict(image_id=1,filename='1.jpg',split='test',qa_pairs=[q(1,'what'),q(2,'where'),q(3,'why'),q(4,'how')]),
                     dict(image_id=2,filename='2.jpg',split='train',qa_pairs=[q(5),q(6,opts=['A','C','D']),q(7,opts=['B','C'])])]}
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:z.writestr(MEMBER,enc(data));z.writestr('LICENSE.txt','fictional synthetic notice')
    with zipfile.ZipFile(b,'r') as z:
        js,docs,_,_=plan(z);r=analyze(jload(z.read(js)))
    need(len(docs)==1 and r['parsed_native_questions']==7 and r['valid_structural_native_four_choice_questions']==5 and
         r['structurally_eligible']['at_least_H']['4']==1 and r['H4_type_diversity']['H4_with_at_least_three_distinct_W_types']==1 and
         r['question_rejections']=={'duplicate_normalized_choice':1,'not_three_nonblank_native_distractors':1},'Synthetic structural accounting failed')
    class Fake:
        status=200
        headers={'Content-Length':str(CAP+1)}
        def geturl(self):return URL
        def read(self,n):raise Guard('body must not be read')
    with TemporaryDirectory() as t:
        try:receive(Fake(),Path(t)/'no')
        except Guard:need(not(Path(t)/'no').exists(),'Size guard opened file')
        else:raise Guard('Size guard failed')
    print(json.dumps(dict(status='step52b0b_visual7w_telling_metadata_self_test_passed',synthetic_images=2,
                          synthetic_questions=7,native_distractor_validation=True,exact_H4_and_type_counts=True,
                          oversized_transfer_rejected_before_body=True,protocol_sha256=sha(enc(protocol())),
                          script_sha256=own(),model_calls=0,network_requests=0),indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','download','scout','export'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--cache-dir',type=Path,default=CACHE)
    p.add_argument('--ai2d-source-scout-manifest')
    p.add_argument('--source-scout-manifest')
    p.add_argument('--authorize-annotation-inspection-bytes',type=int)
    p.add_argument('--confirm-source-inspection-only',action='store_true')
    p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();root=a.root.resolve();cache=a.cache_dir.expanduser().resolve()
    if a.action=='self-test':return self_test()
    need(a.confirm_local_noncommercial_research,'Local noncommercial research confirmation required')
    if a.action=='export':return export(root,a.source_scout_manifest)
    need(a.ai2d_source_scout_manifest==PARENT_PIN and a.confirm_source_inspection_only,'Explicit inspection-only authorization and AI2D parent pin required')
    if a.action=='download':
        need(a.authorize_annotation_inspection_bytes==CAP,'Exact annotation inspection cap authorization required')
        return download(root,cache)
    return scout(root,cache)
if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except Exception as e:
        print('VISUAL7W SCOUT STOPPED: '+(str(e) if isinstance(e,Guard) else type(e).__name__)+'; no automatic fallback',file=sys.stderr)
        sys.exit(2)
