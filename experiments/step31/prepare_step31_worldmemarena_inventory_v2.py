#!/usr/bin/env python3
"""Step31A.2 schema compatibility amendment and offline metadata inventory.
Only the nullable timestamp predicate is changed in the pinned original analyzer.
No network, media reads, QA text access, reward calls, or cohort selection.
"""
from __future__ import annotations
import argparse
import collections
import importlib.util
import json
from pathlib import Path, PurePosixPath
import types

REV = 'e2148757921fc7e2d66d8ed899823b763227c341'
ORIG = '0d96ef9ddb5b055bec7f54de862041b8fcb820e7f88170f6b20bef1f37a70d72'
DIAG = 'bbd28cbb440d3dac50ce868ea396b7d156b78488df3208fc2529adeb307a1e6d'
SOURCE_AMEND = '3487a950c73922fa12d1d8739e1d08ad5b5d8d204a330768f80de47f3297c18c'
DIAG_MANIFEST = 'd0747bff1f8de546c336cb69752af4d8e6fae3f20db525699a70a0df2822ffc9'
DIAG_DIR = Path('results/step31/worldmemarena_schema_diagnostic_v1')
AMEND = Path('results/step31/worldmemarena_schema_compatibility_v1')
OUT = Path('results/step31/worldmemarena_inventory_v2')
SCRIPTS = Path('experiments/step31')
BEFORE = 'and isinstance(stamp,str) and isinstance(atts,list)'
AFTER = 'and (isinstance(stamp,str) or (stamp is None and path.startswith("agent/"))) and isinstance(atts,list)'
EXPECTED = {'agent/embodied': (220,3275,12872,1100), 'agent/gui': (203,4074,16114,995), 'lifelong/personal': (20,600,16294,100), 'lifelong/project': (18,540,14578,90)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_modules(root):
    import hashlib
    op = root / SCRIPTS / 'prepare_step31_worldmemarena_inventory.py'
    dp = root / SCRIPTS / 'diagnose_step31_worldmemarena_schema.py'
    require(hashlib.sha256(op.read_bytes()).hexdigest() == ORIG, 'Original script pin mismatch')
    require(hashlib.sha256(dp.read_bytes()).hexdigest() == DIAG, 'Diagnostic script pin mismatch')
    old = import_file('worldmem_original', op)
    diag = import_file('worldmem_diagnostic', dp)
    source = op.read_text(encoding='utf-8')
    require(source.count(BEFORE) == 1, 'Expected exactly one schema predicate')
    revised = source.replace(BEFORE, AFTER, 1)
    require(revised.replace(AFTER, BEFORE, 1) == source, 'Unexpected source difference')
    compat = types.ModuleType('worldmem_compat')
    compat.__file__ = str(op)
    exec(compile(revised, str(op), 'exec'), compat.__dict__)
    return old, diag, compat, old.sha(revised.encode())


def prefix_kind(ids, covered):
    if not covered:
        return 'empty'
    if len(set(covered)) != len(covered):
        return 'duplicate_session_id'
    if any(x not in ids for x in covered):
        return 'unknown_session_id'
    if covered == ids[:len(covered)]:
        return 'exact_prefix'
    positions = [ids.index(x) for x in covered]
    if positions != sorted(positions):
        return 'out_of_order'
    if positions == list(range(positions[0], positions[-1]+1)):
        return 'nonprefix_contiguous_window'
    return 'nonprefix_gapped'


def audit(records):
    domains = collections.defaultdict(collections.Counter)
    prefixes = collections.defaultdict(collections.Counter)
    for path, r in records:
        domain = '/'.join(PurePosixPath(path).parts[:2])
        require(domain in EXPECTED, 'Unexpected source domain')
        d = domains[domain]
        d['records'] += 1
        ids = []
        for s in r['sessions']:
            sid = s['_v2_session_id']
            require(isinstance(sid,str) and sid and sid not in ids, 'Invalid session IDs')
            ids.append(sid)
            d['sessions'] += 1
            for t in s['dialogue']:
                require('timestamp' in t, 'Missing timestamp key not authorized')
                stamp = t['timestamp']
                require(stamp is None or isinstance(stamp,str), 'Unexpected timestamp type')
                d['turns'] += 1
                d['null_timestamps' if stamp is None else 'string_timestamps'] += 1
        for c in r['qa_checkpoints']:
            covered = c['covered_sessions']
            require(isinstance(covered,list) and all(isinstance(x,str) for x in covered), 'Invalid covered_sessions')
            d['checkpoints'] += 1
            prefixes[domain][prefix_kind(ids,covered)] += 1
    return ({k:dict(sorted(v.items())) for k,v in sorted(domains.items())},
            {k:dict(sorted(v.items())) for k,v in sorted(prefixes.items())})


def validate_audit(domains):
    require(set(domains) == set(EXPECTED), 'Domain coverage mismatch')
    for domain, expected in EXPECTED.items():
        d = domains[domain]
        require(tuple(d.get(k,0) for k in ('records','sessions','turns','checkpoints')) == expected, 'Domain counts drift: '+domain)
        n = expected[2]
        require(d.get('null_timestamps',0) == (n if domain.startswith('agent/') else 0), 'Null timestamp hypothesis failed: '+domain)
        require(d.get('string_timestamps',0) == (0 if domain.startswith('agent/') else n), 'String timestamp hypothesis failed: '+domain)


def load_verified(root, cache, old, diag):
    old.verify_previous(root)
    old.verify_dir(root/old.AMEND, SOURCE_AMEND)
    require(old.read(root/old.AMEND/'amendment.json') == old.amendment(), 'Source amendment mismatch')
    old.verify_dir(root/DIAG_DIR, DIAG_MANIFEST)
    s = old.read(root/DIAG_DIR/'summary.json')
    for k,v in {'status':'worldmemarena_schema_diagnostic_complete','revision':REV,'source_samples':461,'source_json_bytes':83660156,'records_with_schema_violations':423,'violations':{'turn.timestamp:NoneType':28986},'original_script_sha256':ORIG,'diagnostic_script_sha256':DIAG,'source_amendment_manifest_sha256':SOURCE_AMEND,'design_manifest_sha256':old.DESIGN_MANIFEST,'model_calls':0,'qa_text_fields_accessed':0,'reward_calls_authorized':0,'cohort_selected':0,'history_text_exported':False}.items():
        require(s.get(k) == v, 'Diagnostic receipt mismatch: '+k)
    if cache is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache = Path(HF_HUB_CACHE)
    snapshot, paths = diag.select_snapshot(cache.expanduser(),REV)
    source = old.read(root/DIAG_DIR/'source_files.json')
    require([x['path'] for x in source] == paths, 'Cached source file list differs from diagnostic')
    records = []
    for entry in source:
        raw = (snapshot/entry['path']).read_bytes()
        require(len(raw) == entry['bytes'] and old.sha(raw) == entry['sha256'], 'Cached source changed: '+entry['path'])
        records.append((entry['path'],json.loads(raw)))
    require(sum(x['bytes'] for x in source)==83660156, 'Source byte count drift')
    return records, source


def receipt(old, patched_hash, domains, prefixes):
    return dict(status='worldmemarena_schema_compatibility_locked_inventory_pending', revision=REV,
        source_amendment_manifest_sha256=SOURCE_AMEND, diagnostic_manifest_sha256=DIAG_MANIFEST,
        design_manifest_sha256=old.DESIGN_MANIFEST, original_script_sha256=ORIG,
        diagnostic_script_sha256=DIAG, compatibility_script_sha256=old.digest(__file__),
        in_memory_analyzer_sha256=patched_hash, domain_timestamp_counts=domains,
        checkpoint_prefix_counts=prefixes,
        before=BEFORE, after=AFTER,
        ordering_evidence_url='https://huggingface.co/datasets/LCZZZZ/WorldMemArena',
        ordering_evidence_scope='Public dataset card documents ordered sessions and dialogue turns, and covered-session checkpoint ranges. Card at pinned revision not independently retrieved; actual pinned sample prefix membership verified locally. No claim about elapsed time.',
        policy='Native null only in agent domains; preserve null in historical hashes. No invented timestamps, reordering, trimming, or nonprefix checkpoints. All other analyzer logic unchanged. No cohort selection or media audit.',
        model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0)


def self_test(old, compat):
    # Run the exact previous regression suite against the in-memory analyzer.
    require(compat.selftest()['status']=='worldmemarena_inventory_self_test_passed','Regression suite failed')
    class Guard(dict):
        def __getitem__(self,k):
            require(k not in {'question','answer','evidence','memory_points','caption'},'QA field accessed')
            return super().__getitem__(k)
        def get(self,k,*args):
            require(k not in {'question','answer','evidence','memory_points','caption'},'QA field accessed')
            return super().get(k,*args)
    def make(stamp):
        ss=[]
        for i in range(3):
            ts=[Guard(role='user' if j%2==0 else 'assistant',content=f'private-{i}-{j}',timestamp=stamp,attachments=[Guard(file_path='images/a.png',caption='SECRET'),Guard(file_path='images/b.png',caption='SECRET')] if i==0 and j==0 else []) for j in range(6)]
            ss.append(Guard(_v2_session_id=f'S{i}',dialogue=ts))
        return Guard(sample_id='test',sessions=ss,qa_checkpoints=[Guard(checkpoint_id='Q0',covered_sessions=['S0','S1'],questions=[Guard(question='SECRET',answer='SECRET',evidence='SECRET',question_type_abbrev='VFR')]),Guard(checkpoint_id='Q1',covered_sessions=['S1','S2'],questions=[])])
    path='agent/gui/test/test.json'
    require(old.inspect(path,make('time'))==compat.inspect(path,make('time')), 'String timestamp regression')
    p,rows=compat.inspect(path,make(None))
    require(rows[0]['eligible'] and rows[0]['turns']==12 and not rows[1]['eligible'], 'Null or prefix regression')
    require(p['history_sha256'] != compat.inspect(path,make(''))[0]['history_sha256'],'Null collapsed into empty string')
    require(b'SECRET' not in old.canon([p,rows]) and b'private-' not in old.canon([p,rows]), 'Raw text leak')
    for bad_path,bad_stamp in [('lifelong/personal/test.json',None),(path,7),(path,False)]:
        try: compat.inspect(bad_path,make(bad_stamp))
        except ValueError: pass
        else: raise AssertionError('Invalid timestamp accepted')
    for covered,kind in [(['S0','S1'],'exact_prefix'),(['S1','S2'],'nonprefix_contiguous_window'),(['S0','S2'],'nonprefix_gapped'),(['S1','S0'],'out_of_order'),(['S0','S0'],'duplicate_session_id'),(['S3'],'unknown_session_id'),([],'empty')]:
        require(prefix_kind(['S0','S1','S2'],covered)==kind,'Prefix classification failed')
    d,pf=audit([(path,make(None))]);require(d['agent/gui']['null_timestamps']==18 and pf['agent/gui']=={'exact_prefix':1,'nonprefix_contiguous_window':1},'Audit count mismatch')
    return dict(status='worldmemarena_schema_compatibility_self_test_passed',original_regression=True,string_timestamp_equivalence=True,null_agent_accepted=True,null_lifelong_rejected=True,nonstring_rejected=True,null_hash_preserved=True,prefix_cases=7,qa_guard=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','lock','inventory'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--cache-dir',type=Path)
    a=p.parse_args();root=a.root.resolve()
    old,diag,compat,patched_hash=load_modules(root)
    test=self_test(old,compat)
    if a.action=='self-test': old.emit(test);return
    records,source=load_verified(root,a.cache_dir,old,diag)
    domains,prefixes=audit(records);validate_audit(domains)
    r=receipt(old,patched_hash,domains,prefixes)
    if a.action=='lock':
        h=old.write_dir(root/AMEND,{'amendment.json':r,'self_test.json':test});old.emit(dict(r,compatibility_manifest_sha256=h));return
    h=old.verify_dir(root/AMEND)
    require(old.read(root/AMEND/'amendment.json')==r and old.read(root/AMEND/'self_test.json')==test,'Compatibility lock mismatch')
    require(not (root/OUT).exists(),'Preserve existing inventory v2')
    parents,rows,comps,s=compat.analyze(records)
    require(s['exact_prefix_checkpoints']==sum(x.get('exact_prefix',0) for x in prefixes.values()), 'Independent prefix count mismatch')
    require(s['source_samples']==461 and s['checkpoints']==2285,'Inventory count mismatch')
    s.update(repo=old.REPO,revision=REV,source_json_files=len(source),source_json_bytes=sum(x['bytes'] for x in source),design_manifest_sha256=old.DESIGN_MANIFEST,source_amendment_manifest_sha256=SOURCE_AMEND,diagnostic_manifest_sha256=DIAG_MANIFEST,compatibility_manifest_sha256=h,script_sha256=old.digest(__file__),in_memory_analyzer_sha256=patched_hash,domain_timestamp_counts=domains,checkpoint_prefix_counts=prefixes)
    mh=old.write_dir(root/OUT,{'summary.json':s,'source_files.json':source,'parents_private.json':parents,'checkpoints_private.json':rows,'components_private.json':comps})
    old.emit(dict(s,inventory_manifest_sha256=mh))

if __name__=='__main__':main()
