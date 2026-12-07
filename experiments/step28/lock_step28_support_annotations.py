#!/usr/bin/env python3
"""Audit and lock the five fixed Step 28 support annotation batches.
No inference, official QA reads, or reward authorization.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, json, sys, tempfile, zipfile
from pathlib import Path
from PIL import Image, ImageOps

PROTOCOL = 'bamo-step28-support-lock-v1'
COHORT_PROTOCOL = 'bamo-step28-cohort-v1'
COHORT_SCRIPT = '95dfc5b5ed8b42778c36e3395130092a2a98f7795f8bceee41b30a34f3426727'
SUMMARY_PIN = '38879eef1845abf06518f01e0610e0b4ec854ca8e0312e6996bf286337d81221'
ANNOTATION_PINS = [
    '93d790b05bc7c3e15677a0985ed8e760d00d185b5b917fdab3b35f788ea262cd',
    'faeb38a833589112ab2ec7b10f7c552868a224b6f5aeaf57c0146d0643b591f0',
    'c6d75f4c6eda4013f09b35fe50b021c1060389165029ca974c85b9f4dd30e05f',
    '7fad5b14dc361f8bd5b8fd8849f7fc75f510b00bc8975ee64037541b18e9569f',
    'e4954524a0823cf67c483c23996fcebaff0e68ee21afecab2651f620f49baef6',
]
SIZES = [22, 21, 22, 19, 4]
FLAGS = ('directly_visible', 'atomic', 'answer_supported', 'location_supported', 'unambiguous', 'no_answer_leakage')
COHORT = Path('results/step28/cohort_v1')
OUT = Path('results/step28/support_annotation_lock_v1')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(Path(p).read_bytes())


def load(p):
    return json.loads(Path(p).read_bytes())


def save(p, data):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def pinned_read(path, pin):
    b = Path(path).read_bytes()
    require(sha(b) == pin, 'Hash mismatch: ' + str(path))
    return b


def audit_packets(packet_dir, summary_path, annotations):
    summary = json.loads(pinned_read(summary_path, SUMMARY_PIN))
    require(summary['status'] == 'cohort_selected_annotation_pending' and summary['episodes'] == 29 and summary['support_slots'] == 88, 'Unexpected cohort summary')
    require([v['slots'] for v in summary['annotation_packets']] == SIZES, 'Unexpected packet sizes')
    require(summary['reward_calls_authorized'] == summary['official_qa_fields_used'] == summary['model_calls'] == 0, 'Scope mismatch')
    ids, hashes, rows, batches = set(), set(), [], []
    checks = 0
    scoring_rule = None
    for i, (entry, pin, size) in enumerate(zip(summary['annotation_packets'], ANNOTATION_PINS, SIZES)):
        name = f'annotation_packet_{i:02d}.zip'
        require(entry['file'] == name, 'Unexpected packet filename')
        raw = pinned_read(packet_dir / name, entry['sha256'])
        anno_name = f'step28_support_annotations_{i:02d}.json'
        a = json.loads(pinned_read(annotations / anno_name, pin))
        require(a['protocol'] == COHORT_PROTOCOL and a['annotation_batch'] == i and a['packet_sha256'] == entry['sha256'] and a['cohort_summary_sha256'] == SUMMARY_PIN, 'Annotation binding mismatch')
        require(a['independent_review'] is False and a['annotation_review_labor_seconds'] is None, 'Review provenance mismatch')
        require(a['annotator'] and a['reviewer'] and a['labor_note'], 'Missing review provenance')
        if scoring_rule is None:
            scoring_rule = a['scoring_rule']
        require(a['scoring_rule'] == scoring_rule, 'Scoring rules differ')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = z.namelist()
            require(z.testzip() is None and len(names) == len(set(names)), 'ZIP corrupt/duplicate member')
            man = json.loads(z.read('manifest.json'))
            slots = json.loads(z.read('annotation_slots.json'))
            require(slots['protocol'] == COHORT_PROTOCOL, 'Slot protocol mismatch')
            require(len(slots['slots']) == len(a['rows']) == size, 'Slot count mismatch')
            require(set(names) == set(man) | {'manifest.json'} and set(man) == {'annotation_slots.json'} | {s['image_file'] for s in slots['slots']}, 'Manifest coverage mismatch')
            for k, h in man.items():
                require(sha(z.read(k)) == h, 'Packet member hash mismatch: ' + k)
                checks += 1
            by = {r['slot_id']: r for r in a['rows']}
            require(len(by) == size and set(by) == {s['slot_id'] for s in slots['slots']}, 'Annotation slot coverage mismatch')
            for s in slots['slots']:
                r = by[s['slot_id']]
                require(s['slot_id'] == s['episode'] + '__' + s['image_id'], 'Slot identity mismatch')
                require(s['slot_id'] not in ids and s['sha256'] not in hashes, 'Duplicate slot or raw image hash')
                b = z.read(s['image_file'])
                require(r['image_sha256'] == s['sha256'] == sha(b), 'Original image hash mismatch')
                with Image.open(io.BytesIO(b)) as im:
                    require(list(ImageOps.exif_transpose(im).size) == s['dimensions'], 'Original image dimension mismatch')
                require(r['episode'] == s['episode'] and r['image_id'] == s['image_id'], 'Annotation image identity mismatch')
                require(r['status'] == 'OK' and r['review']['verdict'] == 'pass' and all(r['review'][k] is True for k in FLAGS), 'All-slot gate failed; no replacement')
                require(r['question'].startswith('For historical image ' + s['image_id'] + ',') and r['question'].endswith('?'), 'Question must refer to the correct historical image')
                for k in ('reference_answer', 'visible_fact', 'evidence_location'):
                    require(isinstance(r[k], str) and r[k].strip(), 'Missing annotation field: ' + k)
                require(isinstance(r['scoring_key'], list) and r['scoring_key'] and all(isinstance(k, str) and k.strip() for k in r['scoring_key']), 'Invalid semantic scoring keys')
                require(r['review']['notes'].strip(), 'Missing review notes')
                ids.add(s['slot_id']); hashes.add(s['sha256']); rows.append(r)
        batches.append(dict(batch=i, slots=size, packet_sha256=entry['sha256'], annotation_sha256=pin, annotator=a['annotator'], reviewer=a['reviewer'], independent_review=False, annotation_review_labor_seconds=None))
    require(len(rows) == len(ids) == len(hashes) == 88 and len({r['episode'] for r in rows}) == 29 and checks == 93, 'Aggregate mismatch')
    return summary, sorted(rows, key=lambda r:r['slot_id']), batches, scoring_rule, checks


def local_check(root, rows, summary):
    d = root / COHORT
    manifest = load(d/'manifest.json')
    expected = {'cohort.json','protocol.json','summary.json'} | {x['file'] for x in summary['annotation_packets']}
    require(set(manifest) == expected, 'Cohort manifest coverage mismatch')
    for k,h in manifest.items():
        pinned_read(d/k, h)
    script = root/'experiments/step28/lock_step28_cohort.py'
    pinned_read(script, COHORT_SCRIPT)
    spec = importlib.util.spec_from_file_location('step28_cohort_locked', script)
    c = importlib.util.module_from_spec(spec); sys.modules[spec.name] = c; spec.loader.exec_module(c)
    _, selection = c.audit(root/'results/step28/history_preflight_report_v1.zip')
    pre = c.pre_module(root/'experiments/step28/prepare_step28_history_preflight.py')
    pre.inputs(root)
    media = root/pre.OUT
    pre.verify(media,c.MEDIA_PIN)
    require(not (root/pre.MEAS/'execution.lock').exists(), 'Diagnostic execution still active')
    cohort = load(d/'cohort.json'); protocol = load(d/'protocol.json')
    require(len(cohort) == len(selection) == 29 and [r['alias'] for r in cohort] == [r['alias'] for r in selection], 'Cohort selection mismatch')
    require(protocol['protocol'] == COHORT_PROTOCOL and protocol['script_sha256'] == COHORT_SCRIPT and protocol['media_manifest_sha256'] == c.MEDIA_PIN and protocol['report_manifest_sha256'] == c.REPORT_PIN, 'Cohort protocol pins mismatch')
    require(protocol['algorithm_lock_sha256'] == digest(root/pre.INV/'algorithm_lock.json'), 'Algorithm lock mismatch')
    require(protocol['model'] == pre.MODEL and protocol['model_digest'] == pre.DIGEST and protocol['num_ctx'] == 32768 and protocol['num_predict'] == 512 and protocol['temperature'] == 0 and protocol['seed'] == 2026 and protocol['think'] is False and protocol['rho'] == .5 and protocol['reference_margin'] == 1e-8 and protocol['methods'] == c.METHODS, 'Model/method protocol mismatch')
    require(protocol['reward_calls_authorized'] == protocol['official_qa_fields_used'] == 0 and not protocol['context_certified'], 'Protocol scope mismatch')
    by = collections.defaultdict(list)
    for r in rows: by[r['episode']].append(r)
    require(set(by) == {r['alias'] for r in cohort}, 'Annotation cohort mismatch')
    for r,s in zip(cohort,selection):
        require(all(r[k] == v for k,v in s.items()), 'Selection metadata mismatch: '+r['alias'])
        a=r['alias']; h=load(media/'histories'/f'{a}.json'); arms=load(media/'histories'/f'{a}_allocations.json')
        n=r['unique_images']; B,k,eligible=c.budgets_for(arms,n)
        require(r['budgets']==B and r['budget_weights']==[1/3]*3 and r['adaptive_calls']==k and r['eligible_adaptive_cells']==eligible and r['anchor_calls']==3*n and r['logical_calls_per_method']==3*n+k and r['support_slots']==n, 'Budget mismatch: '+a)
        require(len(arms)==r['allocations'] and len(h['images'])==len(by[a])==n, 'History inventory mismatch: '+a)
        require({(im['image_id'],im['sha256']) for im in h['images']}=={(q['image_id'],q['image_sha256']) for q in by[a]}, 'History annotation mismatch: '+a)
    anchors=sum(r['anchor_calls'] for r in cohort); extra=sum(r['adaptive_calls'] for r in cohort)
    require(anchors==summary['common_anchor_calls']==264 and extra==summary['adaptive_calls_per_method']==224 and anchors+len(c.METHODS)*extra==summary['max_physical_support_calls_with_shared_anchors']==1384 and len(c.METHODS)*(anchors+extra)==summary['total_logical_support_calls_all_methods']==2440, 'Call accounting mismatch')
    require(sum(r['allocations'] for r in cohort)==1377 and sum(len(r['budgets']) for r in cohort)==87,'Budget count mismatch')
    return cohort, protocol, manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','lock'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--annotations',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--packet-dir',type=Path)
    p.add_argument('--summary',type=Path)
    a=p.parse_args(); root=a.root.resolve(); d=root/COHORT
    require(a.action!='lock' or (a.packet_dir is None and a.summary is None),'Lock must use the original local cohort')
    summary,rows,batches,rule,checks=audit_packets(a.packet_dir or d,a.summary or d/'summary.json',a.annotations)
    result=dict(status='self_test_passed',packets=5,packet_manifest_entries=checks,support_slots=len(rows),semantic_self_review_pass=len(rows),episodes=29,distinct_original_hashes=len({r['image_sha256'] for r in rows}),independent_review=False,model_calls=0,official_qa_fields_used=0,reward_calls_authorized=0)
    if a.action=='self-test':
        # Explicitly test the byte-level rejection path, without changing source files.
        with tempfile.TemporaryDirectory() as t:
            bad=Path(t)/'altered.json';bad.write_bytes((a.annotations/'step28_support_annotations_00.json').read_bytes()+b' ')
            try: pinned_read(bad,ANNOTATION_PINS[0])
            except ValueError: result['tamper_rejected']=True
            else: raise AssertionError('Modified annotation accepted')
        print(json.dumps(result,indent=2));return
    cohort,protocol,manifest=local_check(root,rows,summary)
    result.update(status='support_annotations_locked_protocol_pending',cohort_manifest_sha256=digest(d/'manifest.json'),cohort_summary_sha256=SUMMARY_PIN,context_certified=False,common_anchor_calls=264,adaptive_calls_per_method=224,max_physical_support_calls=1384,total_logical_support_calls=2440)
    out=root/OUT;require(not out.exists(),'Output already exists; preserve lock')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        temp=Path(t)/'locked';temp.mkdir()
        save(temp/'support_annotations.json',dict(protocol=PROTOCOL,cohort_manifest_sha256=result['cohort_manifest_sha256'],batches=batches,scoring_rule=rule,rows=rows,independent_review=False,annotation_review_labor_seconds=None,scope='Original image-only annotation, same-model self-review; text-only answerability not validated. No replacements.'))
        for f in ('cohort.json','protocol.json','summary.json','manifest.json'):
            name={'summary.json':'cohort_summary.json','manifest.json':'cohort_manifest.json','protocol.json':'cohort_protocol.json'}.get(f,f)
            (temp/name).write_bytes((d/f).read_bytes())
        save(temp/'summary.json',result)
        save(temp/'lock_provenance.json',dict(protocol=PROTOCOL,script_sha256=digest(__file__),cohort_manifest_sha256=result['cohort_manifest_sha256'],cohort_script_sha256=COHORT_SCRIPT,annotation_sha256=ANNOTATION_PINS,media_manifest_sha256=protocol['media_manifest_sha256'],algorithm_lock_sha256=protocol['algorithm_lock_sha256'],reward_calls_authorized=0))
        save(temp/'manifest.json',{f.name:digest(f) for f in sorted(temp.iterdir())})
        temp.rename(out)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
