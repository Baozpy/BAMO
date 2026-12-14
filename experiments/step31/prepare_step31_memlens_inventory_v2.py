#!/usr/bin/env python3
"""MemLens 32K metadata inventory with an explicit role-alias amendment.
Read-only cached source. No official QA fields accessed, image downloads, cohort selection or inference.
Keep original protocol and scripts unchanged. Output to a new versioned directory.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, tempfile
from pathlib import Path

ORIGINAL_SHA='93f847f13265032fa347f76d1d28c6c3afa2cea3792d51c655728466a338e74e'
DIAG_SHA='19998133be64efd7de9eed91faabb34b8ce95354c29f0a05397ab70d056d78f9'
LOCK_SHA='1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'
PROTOCOL_SHA='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
REVISION='afa101a1907cc37db40b50d649547964387b96b7'
SOURCE_SHA='4c75acc3e0a7e1cc71bc962bff3d2a0f1f35e268bc28254ca85f1d9867b03eb9'
ROLE_MAP={'user':'user','assistant':'assistant','User':'user','AI Assistant':'assistant'}
EXPECTED={'user':49229,'assistant':43288,'User':2707,'AI Assistant':2222}
ALIAS_HASHES={'User':'b512d97e7cbf97c273e4db073bbb547aa65a84589227f8f3d9e4a72b9372a24d','AI Assistant':'0ad1b06f64f2d3ba35c04017a7f57f7fb63bdb3f355cd98c0862af015a62a94f'}
OUT=Path('results/step31/memlens_inventory_v2')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def load(p, name, pin):
    require(sha(p)==pin,'Pinned script mismatch: '+str(p))
    spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def analyze(records,old):
    require(isinstance(records,list),'Source must be array')
    normalized=[];raw_hashes={};counts=collections.Counter();changed=0;sessions=turns=occurrences=0
    for ri,r in enumerate(records):
        qid=r['question_id'];typ=r['question_type'];ss=r['haystack_sessions'];ids=r['haystack_session_ids'];dates=r['haystack_dates']
        require(isinstance(qid,str) and qid and isinstance(typ,str),'Invalid metadata')
        require(isinstance(ss,list) and isinstance(ids,list) and isinstance(dates,list) and len(ss)==len(ids)==len(dates),'Invalid sessions')
        require(all(isinstance(x,str) and x for x in ids) and all(isinstance(x,str) for x in dates),'Invalid session IDs/dates')
        require(qid not in raw_hashes,'Duplicate question ID')
        ns=[];raw=[];changed_record=False
        for si,(sid,date,session) in enumerate(zip(ids,dates,ss)):
            require(isinstance(session,list),'Unexpected session schema');sessions+=1;st=[];rt=[]
            for ti,t in enumerate(session):
                require(isinstance(t,dict),'Invalid turn');role=t['role'];content=t['content'];imgs=t['images']
                loc=f'record={ri} session={si} turn={ti}'
                require(isinstance(role,str) and role in ROLE_MAP,'Unrecognized role at '+loc)
                require(isinstance(content,str) and isinstance(imgs,list),'Unexpected turn schema at '+loc)
                refs=[];ni=[]
                for img in imgs:
                    require(isinstance(img,dict),'Unexpected image reference at '+loc)
                    file=img['file'];refs.append(old.image_path(file));ni.append({'file':file});occurrences+=1
                counts[role]+=1;turns+=1;std=ROLE_MAP[role];changed_record |= std!=role
                st.append({'role':std,'content':content,'images':ni});rt.append([role,content,refs])
            ns.append(st);raw.append([sid,date,rt])
        changed+=changed_record
        raw_hashes[qid]=old.sha(old.canonical(raw))
        # Explicit field allowlist, never copy question, answer, captions, evidence flags or URLs.
        normalized.append(dict(question_id=qid,question_type=typ,haystack_sessions=ns,haystack_session_ids=ids,haystack_dates=dates))
    rows,groups,s=old.analyze(normalized)
    for r in rows:r['original_role_history_sha256']=raw_hashes[r['question_id']]
    require(sum(r['turns'] for r in rows)==turns and sum(r['image_occurrences'] for r in rows)==occurrences,'Count conservation failed')
    # Normalized history equality implies raw-identical histories stay connected; grouping uses all rows.
    s.update(role_counts_original=dict(sorted(counts.items())),role_counts_normalized={'user':counts['user']+counts['User'],'assistant':counts['assistant']+counts['AI Assistant']},records_with_normalized_roles=changed,sessions=sessions,turns=turns,image_occurrences=occurrences,role_amendment='exact_aliases_only',history_hash_semantics='history_sha256 uses canonical role names; original_role_history_sha256 retains original role strings, same canonical image paths and content',history_text_exported=False)
    return rows,groups,s

def selftest(old):
    old.selftest()
    class Guard(dict):
        def __getitem__(self,k):
            require(k not in {'question','answer','reference_answer','answer_session_ids','has_answer','blip_caption','image_url'},'Prohibited field');return super().__getitem__(k)
        def get(self,k,*args):
            require(k not in {'question','answer','reference_answer','answer_session_ids','has_answer','blip_caption','image_url'},'Prohibited field');return super().get(k,*args)
    def make(q,ids,paths,alias=False):
        a,b=('User','AI Assistant') if alias else ('user','assistant')
        return Guard(question_id=q,question_type='test',question='PRIVATE',answer='PRIVATE',haystack_session_ids=ids,haystack_dates=['date']*2,haystack_sessions=[[Guard(role=a,content='SECRET',images=[Guard(file=p,blip_caption='PRIVATE') for p in paths])]+[Guard(role=b,content='SECRET',images=[]) for _ in range(5)],[Guard(role=b,content='SECRET',images=[]) for _ in range(6)]])
    a=make('a',['s1','s2'],['haystack_images/a.jpg','needle_images/b.jpg'],True)
    b=make('b',['s2','s3'],['haystack_images/c.jpg'],True)
    c=make('c',['s4','s5'],['haystack_images/c.jpg','needle_images/d.jpg'])
    d=make('d',['s1','s2'],['haystack_images/a.jpg','needle_images/b.jpg'])
    rows,g,s=analyze([a,b,c,d],old)
    require(s['structural_eligible']==3 and s['metadata_components']==1 and s['records_with_normalized_roles']==2,'Bridge or normalization failure')
    require(rows[0]['history_sha256']==rows[3]['history_sha256'] and rows[0]['original_role_history_sha256']!=rows[3]['original_role_history_sha256'],'Hash semantics failed')
    require(b'PRIVATE' not in old.canonical(rows) and b'SECRET' not in old.canonical(rows),'Text leak')
    b['haystack_sessions'][0][0]['role']='unknown'
    try: analyze([b],old)
    except ValueError as e: require('Unrecognized role' in str(e),'Unexpected error')
    else: raise AssertionError('Unknown role accepted')
    for role,h in ALIAS_HASHES.items():require(hashlib.sha256(role.encode()).hexdigest()==h,'Alias hash mismatch')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'out';h=old.write_dir(p,{'summary.json':s,'records_private.json':rows,'components_private.json':g});require(old.verify_dir(p)==h,'Manifest failure')
    return dict(status='step31_memlens_role_inventory_self_test_passed',synthetic_records=4,alias_hashes_verified=2,unknown_role_rejected=True,normalized_hash_verified=True,transitive_bridge_verified=True,qa_guard=True,manifest_verified=True,model_calls=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','inventory']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();root=a.root.resolve()
    old=load(root/'experiments/step30/prepare_step30b2_prospective_protocol.py','step30b2_locked',ORIGINAL_SHA)
    if a.action=='self-test':old.emit(selftest(old));return
    old.verify_pins(root);lock=root/old.LOCK;require(old.verify_dir(lock)==LOCK_SHA and sha(lock/'protocol.json')==PROTOCOL_SHA,'Design lock mismatch');require(old.read(lock/'protocol.json')['script_sha256']==ORIGINAL_SHA,'Design source pin mismatch')
    require(sha(root/'experiments/step31/diagnose_step31_memlens_schema.py')==DIAG_SHA,'Diagnostic source pin mismatch')
    require(not (root/OUT).exists(),'Preserve existing v2 output');selftest(old)
    from huggingface_hub.constants import HF_HUB_CACHE
    source=Path(HF_HUB_CACHE)/'datasets--xiyuRenBill--MEMLENS'/'snapshots'/REVISION/old.FILE
    require(source.is_file(),'Pinned cached snapshot unavailable; no download attempted');require(sha(source)==SOURCE_SHA,'Source digest mismatch')
    records=old.read(source);rows,g,s=analyze(records,old)
    require(len(rows)==789 and s['sessions']==10616 and s['turns']==97446 and s['image_occurrences']==10035 and s['role_counts_original']==EXPECTED and s['records_with_normalized_roles']==90,'Real source diagnostic totals differ')
    require(sha(source)==SOURCE_SHA,'Source changed during inventory')
    amendment=dict(protocol='bamo-step31-role-schema-amendment-v1',design_manifest_sha256=LOCK_SHA,protocol_sha256=PROTOCOL_SHA,original_script_sha256=ORIGINAL_SHA,diagnostic_script_sha256=DIAG_SHA,adapter_sha256=sha(__file__),revision=REVISION,source_sha256=SOURCE_SHA,role_map=ROLE_MAP,alias_sha256=ALIAS_HASHES,reason='Two confirmed source role aliases; canonicalize only role labels before original structural rules and overlap grouping. Retain all records, turns, image occurrences and both history hashes. No changes to selection gates, budgets, models, reward or primary endpoint.',model_calls=0,reward_calls_authorized=0)
    s.update(repo=old.REPO,revision=REVISION,source_file=old.FILE,source_sha256=SOURCE_SHA,design_manifest_sha256=LOCK_SHA,protocol_sha256=PROTOCOL_SHA,adapter_sha256=sha(__file__),role_amendment_sha256=old.sha(old.canonical(amendment)))
    h=old.write_dir(root/OUT,{'summary.json':s,'records_private.json':rows,'components_private.json':g,'schema_amendment.json':amendment});require(old.verify_dir(root/OUT)==h,'Output verify failed');s['inventory_manifest_sha256']=h;old.emit(s)
if __name__=='__main__':main()
