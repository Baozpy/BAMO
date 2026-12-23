#!/usr/bin/env python3
"""BAMO Step52B.0A. Official AI2D ZIP directory/question metadata scout.

Only validated HTTP byte ranges, no full archive transfer or extracted images.
No selection, semantic evaluation, model, test assignment, or QA export.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
import re
import sys
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

URL = 'https://ai2-public-datasets.s3.amazonaws.com/diagrams/ai2d-all.zip'
SOURCE_REGISTRY = 'https://registry.opendata.aws/allenai-diagrams/'
LICENSE_REGISTRY = 'https://github.com/awslabs/open-data-registry/blob/main/datasets/allenai-diagrams.yaml'
BASE = Path('results/step33')
PARENT = BASE / 'captionqa_step52b_minus1_paid_cascade_headroom_v1'
PARENT_PIN = 'b989204426750b4fa218c92a93ad1da541d35dd7446755eedff0718b4502b97a'
OUT = BASE / 'ai2d_step52b0a_source_scout_v1'
MAX_BYTES = 32 * 1024**2
MAX_RANGES = 128
MAX_RANGE = 8 * 1024**2
MAX_MEMBER = 2 * 1024**2
PREFIX = 'ai2d/'

class ScoutError(ValueError): pass

def need(condition, message):
    if not condition: raise ScoutError(message)

def enc(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()

def sha(data): return hashlib.sha256(data).hexdigest()

def own(): return sha(Path(__file__).read_bytes())

def unique_obj(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, 'Duplicate JSON object key; stop instead of guessing')
        result[k] = v
    return result

def jload(raw): return json.loads(raw, object_pairs_hook=unique_obj)

def parent_check(root):
    p = root/PARENT
    m = (p/'manifest.json').read_bytes()
    need(sha(m) == PARENT_PIN, 'Step52B.-1 manifest pin mismatch')
    manifest = jload(m)
    need(set(manifest) == {'protocol.json','summary.json'}, 'Parent members mismatch')
    for k,v in manifest.items(): need(sha((p/k).read_bytes()) == v, 'Parent member digest mismatch')
    s = jload((p/'summary.json').read_bytes())
    need(s['status'] == 'step52b_minus1_paid_cascade_headroom_complete' and
         s['decision'] == 'headroom_not_ruled_out_source_scout_only' and
         s['primary_zero_harm_paid_oracle_pass_10pct'] is True and
         s['valid_only_zero_harm_paid_oracle_pass_10pct'] is True and
         s['large_sample_collection_authorized'] is False,
         'Prior source scout gate not satisfied')

def protocol():
    return dict(stage='Step52B.0A', parent_manifest_sha256=PARENT_PIN, source_url=URL,
                source_registry=SOURCE_REGISTRY, registry_license='CC BY-SA 4.0 (registry; archive terms also retained)',
                license_registry=LICENSE_REGISTRY, data_source='Original AI2D archive, no third-party processed mirror',
                max_response_body_bytes=MAX_BYTES, max_range_get_requests=MAX_RANGES,
                max_single_range_bytes=MAX_RANGE,
                counting_policy='Native image question files matched to image members by exact original filename. Count question IDs, four nonblank distinct options, valid 0-based native key, unique normalized question text and exact image-bound unique questionId. No semantic judgments.',
                primary_structural_pool='Only abcLabel is False; no placeholder overlay. Both all structurally valid and raw-only counts reported for H=1..4. Near duplicates and visual answerability not certified.',
                scope='Automated inventory across the source before selection. JSON keys/options/gold indices are mechanically parsed for structural eligibility but not displayed or exported. No sample IDs, QA text, image pixels, predicted answers or scores exported. Original official split not assigned; no development/calibration/test sets selected. No claim of historical independence or training-data exclusion.',
                network_scope='Official archive HEAD and validated version-pinned byte ranges only. ZIP directory/tail and selected questions/categories/license members; no image member requested for extraction. Tail/directory reads can include incidental adjacent bytes. No full archive SHA or full CRC claimed. Each opened member CRC checked by zipfile.',
                count_only=True, large_sample_collection_authorized=False, endpoint_inference_authorized=False,
                evaluation_authorized=False, calibration_authorized=False)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ScoutError('Unexpected redirect; source URL not silently changed')

class RangeReader(io.RawIOBase):
    """Bounded random-access reads; after prefetch, only cached bytes may be read."""
    def __init__(self, size, fetch):
        super().__init__()
        need(type(size) is int and size > 0, 'Invalid content length')
        self.size, self.fetch, self.pos = size, fetch, 0
        self.blocks = []  # (start, bytes); small bounded metadata ranges only
        self.bytes_received, self.gets = 0, 0
        self.cache_only = False
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        if whence == 1: offset += self.pos
        elif whence == 2: offset += self.size
        else: need(whence == 0, 'Unsupported seek mode')
        if offset < 0: raise OSError('Negative seek')
        self.pos = offset
        return offset
    def get(self, a, b):
        need(0 <= a <= b <= self.size, 'Invalid byte range')
        if a == b: return b''
        for start, data in reversed(self.blocks):
            if start <= a and b <= start+len(data): return data[a-start:b-start]
        need(not self.cache_only, 'Unexpected uncached member read; abort without downloading')
        n = b-a
        need(n <= MAX_RANGE and self.gets+1 <= MAX_RANGES and self.bytes_received+n <= MAX_BYTES,
             'Frozen metadata transfer budget exceeded; no full archive fallback')
        self.gets += 1
        data = self.fetch(a,b)
        need(len(data)==n, 'Short or inconsistent range body')
        self.bytes_received += n
        self.blocks.append((a,data))
        return data
    def read(self, size=-1):
        if self.pos >= self.size: return b''
        b = self.size if size is None or size < 0 else min(self.size, self.pos+size)
        ans = self.get(self.pos,b)
        self.pos = b
        return ans


def open_remote(opener=None):
    if opener is None: opener = urllib.request.build_opener(NoRedirect())
    base_headers = {'Accept-Encoding':'identity','User-Agent':'BAMO-Step52B0A-MetadataScout/1.0'}
    with opener.open(urllib.request.Request(URL, headers=base_headers, method='HEAD'), timeout=30) as r:
        need(r.status==200 and r.geturl()==URL, 'Official archive HEAD failed')
        size = int(r.headers['Content-Length'])
        etag = r.headers.get('ETag')
        modified = r.headers.get('Last-Modified')
        version = r.headers.get('x-amz-version-id')
        need(etag and re.fullmatch(r'"[^"\r\n]+"',etag), 'Strong quoted ETag unavailable; stop')
        need(r.headers.get('Content-Encoding','identity').lower()=='identity', 'Unexpected transport encoding')
    def fetch(a,b):
        headers = {**base_headers,'Range':f'bytes={a}-{b-1}','If-Match':etag}
        with opener.open(urllib.request.Request(URL,headers=headers),timeout=60) as r:
            # Check BEFORE reading body: a server ignoring Range could otherwise send the entire ZIP.
            need(r.status==206 and r.geturl()==URL, 'Range not honored; no full-file fallback')
            need(r.headers.get('Content-Range')==f'bytes {a}-{b-1}/{size}', 'Content-Range mismatch')
            need(r.headers.get('ETag')==etag, 'Archive ETag changed; stop')
            need(r.headers.get('Content-Encoding','identity').lower()=='identity','Unexpected range encoding')
            if version is not None: need(r.headers.get('x-amz-version-id')==version,'Archive version changed')
            need(int(r.headers['Content-Length'])==b-a, 'Unexpected range Content-Length')
            return r.read(b-a+1)
    return RangeReader(size, fetch), dict(url=URL, content_length=size, etag=etag,
                                         last_modified=modified, s3_version_id=version,
                                         source_identity='ETag/length and, if present, version pinned per range; NOT full-archive SHA256')


def source_plan(z):
    infos = z.infolist()
    names = [i.filename for i in infos]
    need(len(set(names))==len(names), 'Duplicate ZIP member names')
    need(all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names), 'Unexpected archive path')
    img = {i.filename[len(PREFIX+'images/'):]:i for i in infos if not i.is_dir() and
           i.filename.startswith(PREFIX+'images/') and '/' not in i.filename[len(PREFIX+'images/'):]
           and PurePosixPath(i.filename).suffix.lower() in ('.png','.jpg','.jpeg')}
    q = [i for i in infos if not i.is_dir() and i.filename.startswith(PREFIX+'questions/') and
         '/' not in i.filename[len(PREFIX+'questions/'):] and i.filename.endswith('.json')]
    cats, lic = PREFIX+'categories.json', PREFIX+'license.txt'
    need(img and q and cats in names and lic in names, 'Unexpected native AI2D layout; inspection required, no fallback')
    wanted = {i.filename for i in q}|{cats,lic}
    chosen = [i for i in infos if i.filename in wanted]
    need(all(0<=i.file_size<=MAX_MEMBER and not(i.flag_bits&1) for i in chosen), 'Oversized or encrypted metadata member')
    need(sum(i.file_size for i in chosen)<=MAX_BYTES, 'Uncompressed metadata budget exceeded')
    ordered = sorted(infos,key=lambda i:i.header_offset)
    need(len({i.header_offset for i in ordered})==len(ordered), 'Ambiguous ZIP local headers')
    spans = []
    for j,i in enumerate(ordered):
        if i.filename not in wanted: continue
        a=i.header_offset; b=ordered[j+1].header_offset if j+1<len(ordered) else z.start_dir
        need(0<=a<b<=z.start_dir and b-a<=MAX_RANGE,'Unexpected ZIP metadata span')
        # Merge only immediately adjacent selected entries, never span over an image entry.
        if spans and spans[-1][1]==a and b-spans[-1][0]<=MAX_RANGE: spans[-1]=(spans[-1][0],b)
        else: spans.append((a,b))
    directory_digest=sha(enc([(i.filename,i.header_offset,i.file_size,i.compress_size,i.CRC,i.flag_bits) for i in ordered]))
    return img, sorted(q,key=lambda i:i.filename), cats, lic, spans, directory_digest, len(infos)


def norm(s): return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

def hcounts(counts): return {str(h): sum(n>=h for n in counts) for h in range(1,5)}

def raw_structural(z, layout):
    images, files, cats, lic, _, _, _ = layout
    category_raw = z.read(cats)
    cat = jload(category_raw)
    need(isinstance(cat,dict), 'Unexpected categories schema')
    license_raw = z.read(lic)
    need(0<len(license_raw)<=65536, 'Unexpected source-license file size')
    try: license_raw.decode('utf-8-sig')
    except UnicodeDecodeError: raise ScoutError('Source license is not UTF-8; inspect manually')
    counts_all, counts_raw, counts_total = defaultdict(int), defaultdict(int), defaultdict(int)
    bad = Counter(); file_bad=Counter(); qids=set(); per_image=set(); parsed=0; unique_ids=0
    digest_entries = [(cats,sha(category_raw)),(lic,sha(license_raw))]
    for info in files:
        b=z.read(info); digest_entries.append((info.filename,sha(b)))
        data=jload(b)
        need(isinstance(data,dict) and isinstance(data.get('imageName'),str) and isinstance(data.get('questions'),dict),
             'Unexpected native question schema; stop without selecting items')
        name=data['imageName']; items=data['questions']
        parsed+=len(items)
        if name not in images or PurePosixPath(info.filename).name != name+'.json':
            file_bad['image_identity_mismatch']+=1; bad['image_identity_mismatch']+=len(items); continue
        need(name not in per_image,'Multiple question files claim one image')
        per_image.add(name); counts_total[name]=len(items)
        qnorms=Counter(norm(t) for t in items if isinstance(t,str))
        for t,meta in items.items():
            reason=None
            if not norm(t): reason='blank_question'
            elif qnorms[norm(t)]!=1: reason='duplicate_normalized_question'
            elif not isinstance(meta,dict): reason='malformed_record'
            else:
                ident=meta.get('questionId'); options=meta.get('answerTexts'); key=meta.get('correctAnswer'); abc=meta.get('abcLabel')
                if not isinstance(ident,str) or not re.fullmatch(re.escape(name)+r'-\d+',ident): reason='question_id_image_mismatch'
                else:
                    need(ident not in qids,'Duplicate native question ID; abort')
                    qids.add(ident); unique_ids+=1
                    if not isinstance(options,list) or len(options)!=4 or not all(isinstance(v,str) and norm(v) for v in options): reason='not_four_nonblank_text_choices'
                    elif len(set(norm(v) for v in options))!=4: reason='duplicate_normalized_choice'
                    elif type(key) is not int or not 0<=key<4: reason='invalid_native_key_index'
                    elif type(abc) is not bool: reason='invalid_abcLabel'
            if reason: bad[reason]+=1; continue
            counts_all[name]+=1
            if not abc: counts_raw[name]+=1
    n=len(images)
    av=[counts_all[i] for i in images]; rv=[counts_raw[i] for i in images]; tv=[counts_total[i] for i in images]
    need(sum(av)+sum(bad.values())==parsed,'Question disposition accounting mismatch')
    need(all(0<=r<=a<=t for r,a,t in zip(rv,av,tv)), 'Nested qualification mismatch')
    grouped=defaultdict(list)
    for i in images:
        value=cat.get(i)
        # Category strings are source taxonomy only, not image/QA IDs; no unknown nested content exposed.
        label=value if isinstance(value,str) and 0<len(value)<=80 and re.fullmatch(r'[\w &/(),.\-]+',value) else '__missing_or_unrecognized__'
        grouped[label].append(i)
    bycat={k:dict(images=len(v), raw_only_H4=sum(counts_raw[i]>=4 for i in v), all_structural_H4=sum(counts_all[i]>=4 for i in v)) for k,v in sorted(grouped.items())}
    need(sum(x['raw_only_H4'] for x in bycat.values())==hcounts(rv)['4'],'Category accounting')
    return dict(images_in_archive=n,question_files=len(files),matched_question_files=len(per_image),parsed_native_questions=parsed,
                distinct_valid_image_bound_ids_seen=unique_ids,question_rejections=dict(sorted(bad.items())),
                question_file_rejections=dict(sorted(file_bad.items())),structural_valid_questions_including_abcLabel=sum(av),
                raw_only_structural_valid_questions=sum(rv),structural_valid_questions_requiring_abcLabel_overlay=sum(av)-sum(rv),
                episodes_at_least_H_native_before_question_checks=hcounts(tv),
                episodes_at_least_H_all_structural=hcounts(av),episodes_at_least_H_raw_only=hcounts(rv),
                all_structural_question_count_histogram=dict(sorted(Counter(av).items())),
                raw_only_question_count_histogram=dict(sorted(Counter(rv).items())),by_source_category=bycat,
                parsed_metadata_member_content_digest=sha(enc(sorted(digest_entries))),source_license_sha256=sha(license_raw),
                source_license_retained_for_manual_review=True,
                no_images_opened=True, source_gold_values_mechanically_parsed=True, source_gold_values_exported=False,
                question_text_mechanically_parsed=True, raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
                scope='Structural capacity only. No visual answerability or label correctness certified. All native questions with abcLabel true excluded from primary raw-only candidate pool; do not claim all false-flag questions are valid without human review.'),license_raw


def analyze(rr):
    with zipfile.ZipFile(rr,'r') as z:
        layout=source_plan(z)
        images,q,cats,lic,spans,dd,n=layout
        need(rr.gets+len(spans)<=MAX_RANGES and rr.bytes_received+sum(b-a for a,b in spans)<=MAX_BYTES,
             'Metadata ranges exceed predeclared budget; stop before requesting the question members')
        for j,(a,b) in enumerate(spans,1):
            rr.get(a,b)
            if j<=1 or j%10==0 or j==len(spans):
                print(json.dumps(dict(phase='metadata_prefetch',completed_spans=j,total_spans=len(spans),response_body_bytes=rr.bytes_received)),file=sys.stderr,flush=True)
        rr.cache_only=True
        r,license_raw=raw_structural(z,layout)
        r.update(zip_central_member_count=n,zip_directory_digest=dd,selected_metadata_spans=len(spans),
                 range_gets=rr.gets,received_range_body_bytes=rr.bytes_received,
                 full_zip_downloaded=False,full_zip_sha256_computed=False,metadata_members_crc_verified=len(q)+2,
                 full_zip_crc_verified=False,images_decoded=0,model_calls=0,judge_calls=0)
        return r,license_raw


def seal(out, members):
    need(not out.exists() and not out.is_symlink(),'Refuse to overwrite old results')
    out.parent.mkdir(parents=True,exist_ok=True)
    manifest=enc({k:sha(v) for k,v in members.items()})
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        for k,v in {**members,'manifest.json':manifest}.items(): (stage/k).write_bytes(v)
        need(not out.exists() and not out.is_symlink(),'Refuse overwrite')
        stage.rename(out)
    return sha(manifest)


def self_test():
    def entry(img,k,abc=False,key=0,options=None):
        return dict(questionId=f'{img}-{k}',answerTexts=options or ['red','blue','white','green'],correctAnswer=key,abcLabel=abc)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('ai2d/images/1.png',b'synthetic media not opened')
        z.writestr('ai2d/questions/1.png.json',enc(dict(imageName='1.png',questions={f'question {k}':entry('1.png',k,abc=k==4) for k in range(5)})))
        z.writestr('ai2d/images/2.png',b'media interleaved with metadata')
        z.writestr('ai2d/questions/2.png.json',enc(dict(imageName='2.png',questions={'one':entry('2.png',0),'two':entry('2.png',1,True),'three':entry('2.png',2,key=8),'four':entry('2.png',3,options=['red','red','blue','white'])})))
        z.writestr('ai2d/categories.json',enc({'1.png':'A','2.png':'B'}))
        z.writestr('ai2d/license.txt',b'synthetic license test only')
        z.writestr('ai2d/images/3.png',b'media without any questions')
    data=buf.getvalue(); fetches=[]
    def fetch(a,b): fetches.append((a,b));return data[a:b]
    rr=RangeReader(len(data),fetch)
    r,l=analyze(rr)
    need(r['images_in_archive']==3 and r['parsed_native_questions']==9,'Synthetic scope mismatch')
    need(r['episodes_at_least_H_raw_only']=={'1':2,'2':1,'3':1,'4':1},'Raw H mismatch')
    need(r['episodes_at_least_H_all_structural']=={'1':2,'2':2,'3':1,'4':1},'All H mismatch')
    need(r['question_rejections']=={'duplicate_normalized_choice':1,'invalid_native_key_index':1},'Structural dispositions mismatch')
    need(r['structural_valid_questions_requiring_abcLabel_overlay']==2,'Placeholder qualification mismatch')
    # Verify exact prefetch spans never cross media local-header starts.
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        layout=source_plan(z); media=[i.header_offset for i in z.infolist() if '/images/' in i.filename]
        need(all(not any(a<=m<b for m in media) for a,b in layout[4]),'Prefetch crosses image header')
    rr2=RangeReader(100,lambda a,b:b'')
    try: rr2.get(0,10)
    except ScoutError: pass
    else: raise ScoutError('Short range guard failed')
    rr2.cache_only=True
    try: rr2.get(0,1)
    except ScoutError: pass
    else: raise ScoutError('Cache-only guard failed')
    class MockResponse:
        def __init__(self,status,headers,body=b''):
            self.status,self.headers,self.body=status,headers,body
            self.reads=0
        def __enter__(self): return self
        def __exit__(self,*a): return False
        def geturl(self): return URL
        def read(self,n): self.reads+=1;return self.body[:n]
    class MockOpener:
        def __init__(self,status,etag):
            self.reply=MockResponse(status,{'Content-Range':'bytes 2-4/10',
                                             'Content-Length':'3','ETag':etag,
                                             'x-amz-version-id':'v1'},b'234')
        def open(self,req,timeout):
            if req.get_method()=='HEAD':
                return MockResponse(200,{'Content-Length':'10','ETag':'"pin"','x-amz-version-id':'v1'})
            need(req.get_header('Range')=='bytes=2-4' and req.get_header('If-match')=='"pin"','Version or range request missing')
            return self.reply
    good=MockOpener(206,'"pin"');remote,_=open_remote(good)
    need(remote.get(2,5)==b'234' and good.reply.reads==1,'Valid range guard')
    for bad_status,bad_etag in [(200,'"pin"'),(206,'"changed"')]:
        bad_opener=MockOpener(bad_status,bad_etag);remote,_=open_remote(bad_opener)
        try: remote.get(2,5)
        except ScoutError: need(bad_opener.reply.reads==0,'Rejected response body was read')
        else: raise ScoutError('Range/version guard failed')
    print(json.dumps(dict(status='step52b0a_ai2d_metadata_self_test_passed',synthetic_images=3,synthetic_questions=9,
                          exact_H_counts=True,abcLabel_exclusion=True,invalid_key_and_duplicate_choices=True,
                          no_image_member_prefetch=True,short_range_guard=True,cache_only_guard=True,
                          range_200_rejected_before_body=True,etag_change_rejected_before_body=True,
                          script_sha256=own(),protocol_sha256=sha(enc(protocol())),model_calls=0,network_requests=0),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','scout','export'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--cascade-audit-manifest')
    p.add_argument('--source-scout-manifest')
    p.add_argument('--confirm-metadata-only-source-scout',action='store_true')
    p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.action=='self-test': return self_test()
    need(a.confirm_local_noncommercial_research,'Local noncommercial research confirmation required')
    if a.action=='export':
        out=root/OUT;m=(out/'manifest.json').read_bytes();need(sha(m)==a.source_scout_manifest,'Source scout manifest pin mismatch')
        manifest=jload(m);need(set(manifest)=={'protocol.json','summary.json','source_license.txt'},'Manifest members mismatch')
        members={k:(out/k).read_bytes() for k in manifest};need(all(sha(v)==manifest[k] for k,v in members.items()),'Member digest mismatch')
        need(jload(members['summary.json'])['script_sha256']==own() and members['protocol.json']==enc(protocol()),'Script/protocol mismatch')
        members['manifest.json']=m;target=root/(str(OUT)+'_aggregate.zip');need(not target.exists() and not target.is_symlink(),'Refuse overwrite')
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for k,v in sorted(members.items()): z.writestr(k,v)
        with zipfile.ZipFile(target) as z: need(z.testzip() is None and set(z.namelist())==set(members) and all(z.read(k)==v for k,v in members.items()),'Export verification failed')
        print(json.dumps(dict(status='step52b0a_ai2d_metadata_aggregate_export_complete',path=str(target.relative_to(root)),archive_sha256=sha(target.read_bytes()),source_scout_manifest_sha256=sha(m),model_calls=0),indent=2));return
    need(a.confirm_metadata_only_source_scout and a.cascade_audit_manifest==PARENT_PIN,'Explicit metadata-only scout and Step52B.-1 manifest required')
    parent_check(root);need(not (root/OUT).exists(),'Existing scout output; refuse overwrite')
    rr,identity=open_remote();res,l=analyze(rr)
    report=dict(status='step52b0a_ai2d_metadata_scout_complete_source_selection_pending',script_sha256=own(),protocol_sha256=sha(enc(protocol())),
                parent_manifest_sha256=PARENT_PIN,source_identity=identity,**res,source_license_certified=False,
                prospective_evidence=False,independent_human_gold=False,historical_independence_certified=False,
                pretrained_model_exposure_certified=False,source_data_selected=False,samples_locked=0,
                samples_assigned_to_splits=0,large_sample_collection_authorized=False,
                endpoint_inference_authorized=False,evaluation_authorized=False,calibration_authorized=False)
    pin=seal(root/OUT,{'protocol.json':enc(protocol()),'summary.json':enc(report),'source_license.txt':l})
    print(json.dumps({**report,'source_scout_manifest_sha256':pin},indent=2,ensure_ascii=False))

if __name__=='__main__':
    os.umask(0o077)
    try: main()
    except (ScoutError, OSError, zipfile.BadZipFile, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        # Do not surface question text or source values in tracebacks/output.
        if isinstance(e,ScoutError): print(f'SCOUT STOPPED: {e}',file=sys.stderr)
        else: print(f'SCOUT STOPPED: {type(e).__name__}; no automatic fallback',file=sys.stderr)
        sys.exit(2)
