#!/usr/bin/env python3
"""Step31A.4b: bounded historical coverage extension, offline, no QA/reward.
Use pinned earlier pools, prepared train/validation observations, and recognized
image metadata receipts from early development. Record gaps, do not claim
complete exposure or training-data independence. No cohort lock or model calls.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, os, re, sys, tempfile
from pathlib import Path, PurePosixPath

PRIOR_SCRIPT='525a5a2f03498680a0d14a4682ed9d161ac25e1223702c67eca0a37939fcae04'
PRIOR_PIN='5290f8370e99578169c2d173654c7367abf1bcdb7e3b91da41e6bd37a9279ca9'
PRIOR=Path('results/step31/worldmemarena_prior_scope_v1')
OUT=Path('results/step31/worldmemarena_prior_coverage_v1')
HEX=re.compile(r'[a-f0-9]{64}\Z')
IMAGE={'.jpg','.jpeg','.png','.webp','.bmp','.gif','.tif','.tiff'}
POOLS=('h9_quality_pool_v1','h10b_quality_pool_v1','h11d_real_scale_pilot_v1','h12_decision_calibration_pool_v1')
OBS=(('MMDU_observations','data/mmdu/audit/observations.json','mmdu'),
     ('MemGallery_train','results/memgallery/prepared/train/observations.json','memgallery'),
     ('MemGallery_validation','results/memgallery/prepared/validation/observations.json','memgallery'),
     ('MemGallery_val','results/memgallery/prepared/val/observations.json','memgallery'))
RECEIPTS=('results/mmdu_reward','results/nlvr2_counterfactual','results/real_counterfactual','results/real_fidelity','results/real_utility')
DATA_ROOTS=('data/mmdu','data/nlvr2','data/memgallery')
ZERO=dict(model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0)


def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def emit(v): print(json.dumps(v,indent=2,ensure_ascii=False),flush=True)
def canon(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()

def relsafe(s):
    require(isinstance(s,str) and s and '\\' not in s and '\0' not in s,'Bad path')
    p=PurePosixPath(s)
    require(not p.is_absolute() and '..' not in p.parts and str(p)==s and p.parts,'Bad relative path: '+s)
    # Hex digests are content identifiers, not stage names.
    guarded=p.parts[:-1] if HEX.fullmatch(p.stem) and p.suffix.lower() in IMAGE else p.parts
    require(all('26d' not in x.lower() for x in guarded),'Prohibited stage path: '+s)
    return p

def local(root,rel):
    p=root/relsafe(str(rel)); root=root.resolve()
    require(p.resolve().is_relative_to(root),'Escaped root')
    # Reject symlinks, including symlinked ancestors under project root.
    q=root
    for part in relsafe(str(rel)).parts:
        q=q/part;require(not q.is_symlink(),'Symlink rejected: '+str(rel))
    return p

def scan(root,rel,names=None,images=False):
    base=local(root,rel)
    if not base.is_dir():return []
    result=[]
    for here,dirs,files in os.walk(base,followlinks=False):
        h=Path(here)
        dirs[:]=sorted(x for x in dirs if not x.startswith('.') and '26d' not in x.lower() and not (h/x).is_symlink())
        for name in sorted(files):
            p=h/name
            if p.is_symlink() or name.startswith('.'):continue
            if (names is not None and name in names) or (images and p.suffix.lower() in IMAGE):
                rp=p.relative_to(root).as_posix()
                try: local(root,rp)
                except ValueError: continue
                result.append(rp)
    return result

def load_module(name,p,pin):
    require(digest(p)==pin,'Script pin mismatch: '+str(p))
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def text_pairs(rounds,keys):
    # These are historical input rounds, never future-query or QA ledgers.
    require(isinstance(rounds,list) and rounds,'Invalid/empty historical rounds')
    flat=[]
    for r in rounds:
        require(isinstance(r,dict),'Invalid historical round')
        for k in keys:
            v=r[k];require(isinstance(v,str),'Nonstring historical turn');flat.append(v)
    return sha(b'SessionTextv1\0'+canon([flat]))

def metadata_entries(doc,name):
    """Only known image metadata shapes. Never recursively inspect arbitrary keys."""
    entries=[];extra=[];recognized=False
    if name=='config.json' and isinstance(doc,dict):
        if isinstance(doc.get('manifest'),list):
            recognized=True;groups=doc['manifest']
        else:groups=[]
        if isinstance(doc.get('source_image_sha256'),list):
            recognized=True
            for row in doc['source_image_sha256']:
                if isinstance(row,list): extra.extend(x for x in row if isinstance(x,str) and HEX.fullmatch(x))
                elif isinstance(row,str) and HEX.fullmatch(row):extra.append(row)
    elif name=='memory_manifest.json' and isinstance(doc,list):
        recognized=True;groups=doc
    else:groups=[]
    malformed=0
    for g in groups:
        if not isinstance(g,dict) or not isinstance(g.get('images'),list):malformed+=1;continue
        for im in g['images']:
            if not isinstance(im,dict) or not isinstance(im.get('sha256'),str) or not HEX.fullmatch(im['sha256']):malformed+=1;continue
            paths=[im[k] for k in ('resolved_path','path','source_path') if isinstance(im.get(k),str)]
            entries.append((im['sha256'],paths))
    return recognized,entries,extra,malformed

class Coverage:
    def __init__(self,root,media):
        self.root=root;self.media=media;self.raw=collections.defaultdict(set);self.rgb=collections.defaultdict(set);self.text=collections.defaultdict(set)
        self.source={};self.receipts={};self.assets={};self.gaps=[];self.cache={};self.index={};self.parse_errors=[]
    def row(self,s):
        return self.source.setdefault(s,dict(receipts=0,histories=0,raw=set(),rgb=set(),text=set(),expected_raw=set(),verified_expected_raw=set(),missing_image_references=0,unreadable_histories=0,malformed_metadata_rows=0,unrecognized_receipts=0,unparseable_receipts=0,absent=False))
    def add(self,k,h,s):
        require(HEX.fullmatch(h) is not None,'Bad fingerprint');getattr(self,k)[h].add(s);self.row(s)[k].add(h)
    def receipt(self,rel,s,pin=None):
        p=local(self.root,rel);b=p.read_bytes();h=sha(b);require(pin is None or h==pin,'Historical receipt mismatch: '+rel)
        self.receipts[rel]=h;self.row(s)['receipts']+=1;return json.loads(b)
    def gap(self,s,reason,rel=None):
        row=dict(source=s,reason=reason)
        if rel is not None:row['relative_path']=rel
        self.gaps.append(row)
    def expected(self,h,s):
        self.add('raw',h,s);self.row(s)['expected_raw'].add(h)
    def file(self,rel,s,expected=None,pin=None):
        p=local(self.root,rel)
        if not p.is_file():return False
        if rel not in self.cache:
            b=p.read_bytes();h=sha(b)
            if (expected is not None and h!=expected) or (pin is not None and h!=pin):return False
            try:f=self.media.fingerprint(b)
            except (ValueError,OSError,Warning):
                self.gap(s,'cannot_decode_image',rel);f={'raw_sha256':h,'rgb_sha256':None}
            self.cache[rel]=f
        f=self.cache[rel];h=f['raw_sha256']
        if (expected is not None and h!=expected) or (pin is not None and h!=pin):return False
        self.add('raw',h,s)
        if f['rgb_sha256'] is not None:self.add('rgb',f['rgb_sha256'],s)
        if expected is not None:self.row(s)['verified_expected_raw'].add(h)
        self.assets[rel]=f
        return True
    def candidates(self,paths,domain):
        # Only project-local source roots; no lookup of arbitrary absolute paths.
        roots={'mmdu':['data/mmdu'],'nlvr2':['data/nlvr2'],'memgallery':['data/memgallery'],'unknown':['data/mmdu','data/nlvr2']}[domain]
        seen=set()
        for x in paths:
            x=x.replace('\\','/');p=PurePosixPath(x)
            if '..' in p.parts or p.suffix.lower() not in IMAGE:continue
            for base in roots:
                # Preserve full source-relative path, or recover old project absolute path.
                if x.startswith(base+'/'): opts=[x]
                elif '/'+base+'/' in x:opts=[base+'/'+x.split('/'+base+'/',1)[1]]
                elif not p.is_absolute():opts=[base+'/'+x]
                else:opts=[]
                for rel in opts:
                    if rel in seen:continue
                    try: q=local(self.root,rel)
                    except ValueError:continue
                    if q.is_file():seen.add(rel);yield rel
                # MMDU/NLVR2 historical code resolved by basename. Require unique
                # candidate for unpinned references, or verify expected hash below.
                # Never globally search MemGallery: avoid held-out stage sources.
                if base=='data/memgallery':continue
                if base not in self.index:
                    idx=collections.defaultdict(list)
                    for rel in scan(self.root,base,images=True):idx[PurePosixPath(rel).name].append(rel)
                    self.index[base]=idx
                for rel in self.index[base].get(p.name,[]):
                    if rel not in seen:seen.add(rel);yield rel
    def reference(self,paths,s,domain,expected=None):
        cand=list(self.candidates(paths,domain))
        if expected is None:
            if len(cand)==1 and self.file(cand[0],s):return True
        else:
            for rel in cand:
                if self.file(rel,s,expected=expected):return True
        self.row(s)['missing_image_references']+=1;return False
    def counts(self):
        out={}
        all_rgb_raw={f['raw_sha256'] for f in self.assets.values() if f['rgb_sha256'] is not None}
        for s,r in sorted(self.source.items()):
            out[s]={k:len(v) if isinstance(v,set) else v for k,v in r.items()}
            out[s]['expected_raw_with_local_rgb']=len(r['expected_raw']&all_rgb_raw)
            out[s]['expected_raw_without_local_rgb']=len(r['expected_raw']-all_rgb_raw)
        return out

def collect_pools(c,pins,base_raw):
    for name in POOLS:
        s='Pinned_'+name;rel='results/memgallery/'+name;d=local(c.root,rel)
        m=c.receipt(rel+'/manifest.json',s,pins[name]);require(isinstance(m,dict),'Pool manifest format')
        hs=[k for k in m if k.endswith('/history.json') or k=='history.json']
        if not hs:c.gap(s,'no_history_manifest_members')
        for k in sorted(hs):
            h=c.receipt(rel+'/'+k,s,m[k]);r=c.row(s)
            try:t=text_pairs(h['rounds'],('user','assistant'))
            except (ValueError,TypeError,KeyError):r['unreadable_histories']+=1;c.gap(s,'unrecognized_history_round_schema',rel+'/'+k)
            else:c.add('text',t,s);r['histories']+=1
            for im in h.get('images',[]):
                v=im.get('sha256');require(isinstance(v,str) and HEX.fullmatch(v),'Bad pool original hash')
                require(v in base_raw,'Pinned history contains unaccounted original hash');c.expected(v,s)
                a=im.get('asset')
                if not isinstance(a,str):r['missing_image_references']+=1;continue
                try: ap=(PurePosixPath(k).parent/relsafe(a)).as_posix(); local(c.root,rel+'/'+ap)
                except ValueError:r['missing_image_references']+=1;continue
                if ap not in m or m[ap]!=v or not c.file(rel+'/'+ap,s,expected=v,pin=v):r['missing_image_references']+=1;c.gap(s,'original_asset_not_verified',rel+'/'+ap)
    verified={h for h in base_raw if any(s.startswith('Pinned_') for s in c.raw[h])}
    return len(verified),len(base_raw-verified)

def collect_observations(c):
    for s,rel,domain in OBS:
        if not local(c.root,rel).is_file():c.row(s)['absent']=True;continue
        doc=c.receipt(rel,s);require(isinstance(doc,list),'Observation format mismatch '+rel)
        keys=('question','answer') if domain=='mmdu' else ('user','assistant')
        for o in doc:
            r=c.row(s)
            try:t=text_pairs(o['history'],keys)
            except (ValueError,TypeError,KeyError):r['unreadable_histories']+=1;c.gap(s,'unrecognized_observation_history_schema',rel)
            else:c.add('text',t,s);r['histories']+=1
            if not isinstance(o.get('memories'),list):
                r['malformed_metadata_rows']+=1;c.gap(s,'missing_memory_list',rel);continue
            for im in o['memories']:
                p=im.get('path') if isinstance(im,dict) else None
                if isinstance(p,str):c.reference([p],s,domain)
                else:r['missing_image_references']+=1

def collect_metadata(c):
    for base in RECEIPTS:
        s=base.replace('/','_')+'_image_metadata';domain='mmdu' if 'mmdu' in base else 'nlvr2' if 'nlvr2' in base else 'unknown'
        paths=scan(c.root,base,names={'config.json','memory_manifest.json'})
        if not paths:c.row(s)['absent']=True
        for rel in paths:
            # Only unpinned supplementary metadata is recoverable. Pinned
            # manifests and observation inputs retain the original strict reader.
            r=c.row(s)
            try:
                doc=c.receipt(rel,s)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                r['unparseable_receipts']+=1
                row=dict(source=s,reason='unparseable_supplementary_json',relative_path=rel,
                         sha256=c.receipts[rel],error_type=type(exc).__name__)
                if isinstance(exc,json.JSONDecodeError):
                    row.update(line=exc.lineno,column=exc.colno,character_offset=exc.pos)
                else:
                    row.update(byte_start=exc.start,byte_end=exc.end)
                # Never export malformed text or exception excerpts.
                c.gaps.append(row);c.parse_errors.append(row)
                print(json.dumps({'coverage_gap':row},ensure_ascii=False),flush=True)
                continue
            recognized,entries,extra,malformed=metadata_entries(doc,PurePosixPath(rel).name)
            r['malformed_metadata_rows']+=malformed
            if not recognized:r['unrecognized_receipts']+=1;continue
            for v in extra:c.expected(v,s)
            for v,paths in entries:
                c.expected(v,s);c.reference(paths,s,domain,expected=v)

def alias_filter(rows,flagged,components):
    aliases={(r['sample_id'],r['checkpoint_id']) for r in flagged}
    require(len(aliases)==len(flagged),'Duplicate alias checkpoint')
    good={p:c['component_id'] for c in components if not c['excluded_by_known_overlap'] for p in c['eligible_parent_ids']}
    kept=[]
    for r in rows:
        if r['eligible'] and r['sample_id'] in good and (r['sample_id'],r['checkpoint_id']) not in aliases:
            kept.append(dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],component_id=good[r['sample_id']]))
    return kept

def audit(root):
    require(not (root/OUT).exists(),'Preserve existing coverage directory')
    p=load_module('prior_scope_v2_pinned',local(root,'experiments/step31/audit_step31_worldmemarena_prior_scope_v2.py'),PRIOR_SCRIPT)
    media=p.load_module('wma_media_pinned',root/'experiments/step31/audit_step31_worldmemarena_media.py',p.MEDIA_SCRIPT)
    old,parents,rows,comps,refs,prefix=media.inputs(root)
    old.verify_dir(root/PRIOR,PRIOR_PIN);old.verify_dir(root/media.OUT,p.MEDIA_PIN);old.verify_dir(root/media.PLAN,p.PLAN_PIN)
    prior=old.read(root/PRIOR/'summary.json')
    for k,v in dict(status='worldmemarena_prior_scope_ready_coverage_review_pending',known_overlap_parents=0,remaining_eligible_components_known_scope_only=54,remaining_eligible_components_if_alias_mismatch_excluded=52,gate_locked=False,prior_exposure_audited=False,**ZERO).items():require(prior.get(k)==v,'Prior receipt mismatch: '+k)
    hashes=old.read(root/media.OUT/'media_hashes_private.json');merged=old.read(root/media.OUT/'components_private.json')
    recomputed,counts=media.merge(parents,comps,refs,hashes);require(recomputed==merged,'Media components mismatch')
    pre=p.load_module('pre28_pinned',root/'experiments/step28/prepare_step28_history_preflight.py',p.PRE28_SCRIPT)
    earlier,pins,counts=pre.prior_hashes(root);require(len(earlier)==107 and pins==prior['prior_earlier_manifest_pins'],'Earlier prior mismatch')
    raw28,rgb28,text28,c28=p.prior28(root,media);require(c28==prior['prior_step28_preflight'],'Step28 receipt mismatch')
    c=Coverage(root,media)
    for h in earlier:c.add('raw',h,'H9_H10b_H11d_H12_verified_raw_union')
    for k,hs in [('raw',raw28),('rgb',rgb28),('text',text28)]:
        for h in hs:c.add(k,h,'Step28_preflight_67')
    world=p.world_text_hashes(root,media,old,rows,parents)
    fps=p.fingerprints_for_parent(parents,hashes)
    _,_,baseflag,base=p.classify(merged,rows,fps,c.raw,c.rgb,c.text,world,hashes)
    require(base['known_overlap_parents']==0 and base['remaining_eligible_components_known_scope_only']==54 and base['remaining_eligible_components_if_alias_mismatch_excluded']==52,'Base audit reproduction mismatch')
    require(baseflag==old.read(root/PRIOR/'rgb_alias_diagnostic_private.json'),'Alias receipt mismatch')
    covered,uncovered=collect_pools(c,pins,earlier)
    collect_observations(c);collect_metadata(c)
    components,matches,flag,stats=p.classify(merged,rows,fps,c.raw,c.rgb,c.text,world,hashes)
    require(flag==baseflag,'Alias diagnostics changed')
    kept=alias_filter(rows,flag,components);n=len({x['component_id'] for x in kept})
    require(n==stats['remaining_eligible_components_if_alias_mismatch_excluded'] and n<=52,'Alias exclusion mismatch')
    status='worldmemarena_prior_coverage_ready_gate_review_pending' if n>=30 else 'insufficient_components_after_extended_prior_scope_and_alias_filter'
    prior_decoded={f['raw_sha256'] for f in c.assets.values() if f['rgb_sha256'] is not None}
    summary=dict(status=status,prior_scope_manifest_sha256=PRIOR_PIN,media_manifest_sha256=p.MEDIA_PIN,script_sha256=digest(__file__),prior_total_raw_union=len(c.raw),prior_total_rgb_union=len(c.rgb),prior_total_text_union=len(c.text),earlier_107_raw_with_pool_history_metadata=covered,earlier_107_raw_without_pool_history_metadata=uncovered,earlier_107_raw_with_verified_local_rgb=len(set(earlier)&prior_decoded),receipt_files_read=len(c.receipts),local_image_files_hashed=len(c.assets),coverage_by_source=c.counts(),coverage_gap_records=len(c.gaps),unparseable_metadata_receipts=len(c.parse_errors),unparseable_metadata_receipts_detail=c.parse_errors,**stats,proposed_alias_policy='Exclude checkpoint when distinct source paths differ from distinct RGB content. Preserve repeated occurrences of same path. Do not remove whole component solely for alias mismatch. No eligibility change in original inventory.',candidate_checkpoints_after_proposed_alias_policy=len(kept),candidate_components_after_proposed_alias_policy=n,prior_exposure_audited=False,gate_locked=False,context_fit_audited=False,coverage_limitations=['Earlier observed history pairs represented as one session; exact sequence comparisons only, not semantic or arbitrary substring matching.','Pinned pool original bytes checked when a manifest-linked asset is available. Earlier recorded raw hashes retained even if original image no longer exists.','Prepared observation candidates are conservative supersets of possible exposures, not proof every candidate was used.','Early image metadata receipts are hashed at this audit, not independently authenticated against historical locks; recognized original-hash fields only. Unparseable supplementary JSON receipts are recorded as coverage gaps; no hashes extracted from them.','No traversal of MemGallery test/Step26D results or QA/reward journals. Unrecognized or missing sources and deleted originals remain limitations. No claim of complete historical, semantic or training-set independence.'],**ZERO)
    mh=old.write_dir(root/OUT,{'summary.json':summary,'coverage_receipts_private.json':c.receipts,'local_image_fingerprints_private.json':c.assets,'prior_hash_index_private.json':{k:{h:sorted(ss) for h,ss in getattr(c,k).items()} for k in ('raw','rgb','text')},'coverage_gaps_private.json':c.gaps,'known_overlap_parents_private.json':matches,'components_private.json':components,'candidate_checkpoints_private.json':kept,'rgb_alias_diagnostic_private.json':flag})
    return dict(summary,coverage_manifest_sha256=mh)

def self_test():
    h='a'*64;doc={'manifest':[{'images':[{'sha256':h,'path':'x.jpg','question':'PRIVATE'}]}],'source_image_sha256':[[h]],'predictions':['PRIVATE']}
    recognized,entries,extra,bad=metadata_entries(doc,'config.json')
    require(recognized and entries==[(h,['x.jpg'])] and extra==[h] and bad==0,'Metadata extraction')
    require('PRIVATE' not in json.dumps([entries,extra]),'Private data exported')
    a=text_pairs([{'user':'first','assistant':'second'}],('user','assistant'));b=text_pairs([{'question':'first','answer':'second'}],('question','answer'));require(a==b,'Cross-schema historical text mismatch')
    require(a!=text_pairs([{'user':'second','assistant':'first'}],('user','assistant')),'Order lost')
    rows=[dict(sample_id='A',checkpoint_id='1',eligible=True),dict(sample_id='A',checkpoint_id='2',eligible=True),dict(sample_id='B',checkpoint_id='1',eligible=True)]
    cc=[dict(component_id='X',eligible_parent_ids=['A'],excluded_by_known_overlap=False),dict(component_id='Y',eligible_parent_ids=['B'],excluded_by_known_overlap=True)]
    require(alias_filter(rows,[dict(sample_id='A',checkpoint_id='1')],cc)==[dict(sample_id='A',checkpoint_id='2',component_id='X')],'Alias or component filtering')
    relsafe('assets/'+'a'*29+'26d'+'b'*32+'.jpg')
    for badpath in ('../bad','results/step26D/x','/etc/passwd','assets/step26D.jpg'):
        try:relsafe(badpath)
        except ValueError:pass
        else:raise AssertionError('Unsafe path accepted')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'data/mmdu').mkdir(parents=True);(root/'data/mmdu/step26D').mkdir();(root/'data/mmdu/step26D/x.jpg').write_bytes(b'x');(root/'data/mmdu/a.jpg').write_bytes(b'x');(root/'data/mmdu/link.jpg').symlink_to(root/'data/mmdu/a.jpg');require(scan(root,'data/mmdu',images=True)==['data/mmdu/a.jpg'],'Discovery guard')
        try:local(root,'data/mmdu/link.jpg')
        except ValueError:pass
        else:raise AssertionError('Symlink accepted')
        # Exercise actual image receipt resolution with synthetic original bytes.
        from PIL import Image, ImageOps
        import struct, io
        class FixtureMedia:
            @staticmethod
            def fingerprint(b):
                with Image.open(io.BytesIO(b)) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
                    return {'raw_sha256':sha(b),'rgb_sha256':sha(b'RGBv1\0'+struct.pack('>QQ',w,h)+im.tobytes()),'width':w,'height':h}
        Image.new('RGB',(3,2),(1,2,3)).save(root/'data/mmdu/fixture.png')
        real=digest(root/'data/mmdu/fixture.png');c=Coverage(root,FixtureMedia)
        c.expected(real,'fixture');require(c.reference(['/old/project/data/mmdu/fixture.png'],'fixture','mmdu',real),'Relocated original resolution')
        require(c.counts()['fixture']['expected_raw_with_local_rgb']==1,'Local RGB coverage accounting')
        c.expected('f'*64,'fixture');require(not c.reference(['fixture.png'],'fixture','mmdu','f'*64),'Incorrect original accepted')
        require(c.counts()['fixture']['expected_raw_without_local_rgb']==1,'Missing original accounting')
        # Verify a pinned pool history and its original asset, without QA files.
        import shutil
        for name in POOLS:
            base=root/'results/memgallery'/name;ep=base/'E01';ep.mkdir(parents=True)
            shutil.copyfile(root/'data/mmdu/fixture.png',ep/'fixture.png')
            (ep/'history.json').write_bytes(canon({'rounds':[{'user':'first','assistant':'second'}],'images':[{'asset':'fixture.png','sha256':real}]}))
            (base/'manifest.json').write_bytes(canon({'E01/fixture.png':real,'E01/history.json':digest(ep/'history.json')}))
        pins={name:digest(root/'results/memgallery'/name/'manifest.json') for name in POOLS}
        require(collect_pools(c,pins,{real})==(1,0),'Pinned pool coverage')
        require(all(c.counts()['Pinned_'+name]['expected_raw_with_local_rgb']==1 for name in POOLS),'Pinned pool original fingerprint')
        # Regression: bad optional receipts must not prevent good siblings from
        # contributing. Pinned JSON remains fail-closed, even if its digest matches.
        base=root/'results/mmdu_reward'
        fixtures={'a_bad/config.json':b'{"PRIVATE":}',
                  'b_bad_encoding/config.json':b'\xff',
                  'c_good/config.json':canon({'source_image_sha256':[['e'*64]]})}
        for name,raw in fixtures.items():
            target=base/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        c2=Coverage(root,FixtureMedia)
        import contextlib
        log=io.StringIO()
        with contextlib.redirect_stdout(log):collect_metadata(c2)
        require(len(c2.parse_errors)==2 and len(c2.gaps)==2,'Bad supplementary receipt accounting')
        require(c2.row('results_mmdu_reward_image_metadata')['unparseable_receipts']==2,'Parse error count')
        require(set(c2.raw)=={'e'*64},'Valid sibling not preserved or bad receipt contributed hashes')
        for row in c2.parse_errors:
            require(row['sha256']==digest(root/row['relative_path']),'Malformed receipt digest lost')
        require('PRIVATE' not in log.getvalue() and 'PRIVATE' not in json.dumps(c2.gaps),'Malformed content leaked')
        badrel='results/mmdu_reward/a_bad/config.json'
        try:c2.receipt(badrel,'pinned_fixture',digest(root/badrel))
        except json.JSONDecodeError:pass
        else:raise AssertionError('Malformed pinned JSON accepted')
        try:c2.receipt(badrel,'pinned_fixture','0'*64)
        except ValueError as exc:require('Historical receipt mismatch' in str(exc),'Pin guard changed')
        else:raise AssertionError('Incorrect pin accepted')
    return dict(status='worldmemarena_prior_coverage_self_test_passed',recognized_metadata_only=True,cross_schema_history_hash=True,alias_checkpoint_exclusion=True,whole_component_overlap_exclusion=True,path_and_symlink_guard=True,local_original_rgb_verification=True,missing_original_accounting=True,pinned_pool_history_and_asset=True,malformed_supplementary_json_recorded=True,invalid_encoding_recorded=True,valid_sibling_preserved=True,pinned_json_fail_closed=True,**ZERO)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','audit']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();t=self_test();emit(t if a.action=='self-test' else audit(a.root.resolve()))
if __name__=='__main__':main()
