#!/usr/bin/env python3
"""H7b: export locked histories, plan, and run unchanged V2/V3 generators.
No target QA, reward inference, model download, retry, or episode replacement.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

LOCK_SHA = '7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
EXPORT_SHA = '4fc7c90c7b461343e5ccd8e286bef9dc616c420ecda967659330cc35a3ec0190'
PROTOCOL = 'bamo-h7-history-probe-generation-v1'
HERE = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+'\n', encoding='utf-8')


def inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def validate_lock(cohort):
    f = cohort/'summary.json'
    require(sha(f)==LOCK_SHA, 'Cohort summary SHA256 differs from uploaded H7a V2 lock')
    s = load(f)
    require(s['protocol']=='bamo-h7-cohort-lock-v2' and s['status']=='locked', 'Invalid cohort lock')
    for name, digest in s['output_hashes'].items():
        require(sha(cohort/name)==digest, f'Cohort file changed: {name}')
    for name, digest in s['frozen_script_hashes'].items():
        require(sha(HERE/name)==digest, f'Frozen script changed: {name}')
    require(sha(HERE/'lock_history_evaluation_cohort_v2.py')==s['selection_script_sha256'], 'Selection script changed')
    require(sha(HERE/'export_history_only_inputs.py')==EXPORT_SHA, 'History exporter differs from reviewed copy')
    selected=s['selected_episodes']; obs=load(cohort/'observations.json')
    require(selected==load(cohort/'selected_episodes.json') and len(selected)==len(obs)==6, 'Cohort inventory mismatch')
    require(len({x['scenario'] for x in selected})==5, 'Expected five scenarios')
    require([x['episode_id'] for x in selected]==[x['episode_id'] for x in obs], 'Episode order mismatch')
    for i,(r,o) in enumerate(zip(selected,obs),1):
        require(r['episode_alias']==f'ep{i:02d}' and r['eligible'] and r['scenario'] not in s['excluded_scenarios'], 'Invalid selected episode')
        require(set(o)=={'episode_id','scenario','session_id','history','memories'}, 'Unexpected observation fields')
        require(o['scenario']==r['scenario'] and o['session_id']==r['session_id'], 'Episode metadata differs')
        require(len(o['history'])==r['rounds'] and len(o['memories'])==r['images'], 'Round/image count differs')
        require(all(set(x)=={'round','user','assistant','image_ids'} for x in o['history']), 'Unexpected history fields')
        require(all(set(x)=={'image_id','path','first_round','rounds'} for x in o['memories']), 'Unexpected memory fields')
    return s


def prepare(a,s):
    import export_history_only_inputs as exporter
    require(not a.output.exists(), 'Output exists; no overwrite')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage=Path(tmp)/'h7'; stage.mkdir()
        bundle=stage/'input'
        exporter.export(a.cohort/'observations.json',a.data,bundle,episodes=tuple(r['episode_id'] for r in s['selected_episodes']))
        missing=load(bundle/'missing_images.json')
        require(not missing, f'Missing original images; repair assets before generation: {missing}')
        cfg=load(bundle/'config.json'); cfg['cohort']='H7a V2 locked train exploratory cross-scenario cohort'; dump(bundle/'config.json',cfg)
        dump(stage/'input_lock.json',dict(protocol=PROTOCOL,cohort_sha256=LOCK_SHA,exporter_sha256=EXPORT_SHA,wrapper_sha256=sha(Path(__file__)),files=inventory(bundle)))
        stage.rename(a.output)
    print('Prepared all six histories and original images; no model calls.')


def inputs(a):
    lock=load(a.output/'input_lock.json')
    require(lock['protocol']==PROTOCOL and lock['cohort_sha256']==LOCK_SHA and lock['wrapper_sha256']==sha(Path(__file__)), 'Input lock mismatch')
    require(inventory(a.output/'input')==lock['files'], 'Input bundle changed')
    return a.output/'input'


def options(a,s,version,plan):
    p=s['policy']['probe_generation']
    return SimpleNamespace(input=a.output/'input',output=a.output/version,model=p['model'],url='http://127.0.0.1:11434',limit=6,context=p['context'],max_tokens=p['max_tokens'],timeout=600,probes=p['v2_slots_per_method'],methods=p['v2_methods'],plan=plan)


def model_check(v2,s):
    p=s['policy']['probe_generation']
    matches=[m for m in v2.request('http://127.0.0.1:11434','/api/tags',timeout=30)['models'] if p['model'] in (m.get('name'),m.get('model'))]
    require(len(matches)==1 and matches[0].get('digest')==p['model_digest'], 'Installed Ollama model digest differs from locked model; do not pull/replace automatically')


def report(a,s):
    rows=[]; aliases=[r['episode_alias'] for r in s['selected_episodes']]
    for version,methods in [('v2',s['policy']['probe_generation']['v2_methods']),('v3',['structure_first_evidence'])]:
        root=a.output/version; cfg=load(root/'config.json'); ledger=load(root/'call_ledger.json'); probes=load(root/'probes.json')
        p=s['policy']['probe_generation']
        require(cfg['model_digest']==p['model_digest'] and cfg['model']==p['model'] and cfg['episode_aliases']==aliases and cfg['context']==p['context'] and cfg['max_tokens']==p['max_tokens'] and cfg['seed']==p['seed'] and cfg['temperature']==p['temperature'] and cfg['think']==p['think'], f'{version}: config mismatch')
        require(cfg['script_sha256']==s['frozen_script_hashes'][f'generate_history_probes_{version}.py'], 'Generator hash mismatch')
        expected={(alias,m) for alias in aliases for m in methods}
        require(len(ledger)==len(expected) and {(r['episode_alias'],r['method']) for r in ledger}==expected, f'{version}: incomplete ledger; no automatic retry')
        require(len({r['probe_id'] for r in probes})==len(probes), 'Duplicate probe IDs')
        for r in ledger:
            require(r['requested']==6 and r['accepted']==sum(q['episode_alias']==r['episode_alias'] and q['method']==r['method'] for q in probes), 'Accepted count mismatch')
            rows.append(dict(version=version,**r))
    by_ep={alias:dict(requested_slots=24,structurally_accepted=sum(r['accepted'] for r in rows if r['episode_alias']==alias),call_status_counts=dict(Counter(r['status'] for r in rows if r['episode_alias']==alias))) for alias in aliases}
    out=dict(protocol=PROTOCOL,status='generation_finished_semantic_audit_pending',cohort_sha256=LOCK_SHA,wrapper_sha256=sha(Path(__file__)),generator_calls=len(rows),requested_slots=sum(r['requested'] for r in rows),structurally_accepted=sum(r['accepted'] for r in rows),call_status_counts=dict(Counter(r['status'] for r in rows)),by_episode=by_ep,reward_calls=0,semantic_audit_complete=False,files={v:inventory(a.output/v) for v in ('v2','v3')})
    dump(a.output/'summary.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='files'},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','plan','generate'])
    p.add_argument('--cohort',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2'))
    p.add_argument('--data',type=Path,default=Path('data/memgallery'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/history_evaluation_probes_v1'))
    a=p.parse_args(); s=validate_lock(a.cohort)
    if a.action=='prepare': prepare(a,s); return
    inputs(a)
    import generate_history_probes_v2 as v2
    import generate_history_probes_v3 as v3
    # Original CLI caps limit at 5. Underlying unchanged run functions support 6.
    # Preflight all prompts/images before any inference.
    for version,mod in [('v2',v2),('v3',v3)]: mod.run(options(a,s,version,True))
    if a.action=='plan': return
    require(not any((a.output/v).exists() for v in ('v2','v3','summary.json')), 'Generation already started; preserve outputs, do not retry automatically')
    for version,mod in [('v2',v2),('v3',v3)]:
        model_check(v2,s)
        try: mod.run(options(a,s,version,False))
        except SystemExit as exc:
            if exc.code!=2: raise
            print(f'{version}: incomplete generation batches retained; proceeding without retry',flush=True)
        require(load(a.output/version/'config.json')['model_digest']==s['policy']['probe_generation']['model_digest'], 'Model digest changed during generation setup')
    report(a,s)


if __name__=='__main__': main()
