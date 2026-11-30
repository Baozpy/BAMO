#!/usr/bin/env python3
"""Summarize a V3 SFEP audit without changing V2 or dropping failed slots."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import audit_history_probes as audit
import generate_history_probes_v3 as sfep


def summarize(packet, run, decisions, out):
    check = audit.require
    check(not out.exists(), 'Refusing to overwrite audit results')
    manifest = audit.load(packet / 'manifest.json')
    records = audit.load(packet / 'blinded_probes.json')
    mapping = audit.load(packet / 'private_mapping.json')
    check(manifest['protocol'] == audit.PROTOCOL and manifest['criteria'] == audit.CRITERIA, 'Wrong audit protocol')
    for fn, key in [('blinded_probes.json', 'blinded_sha256'), ('private_mapping.json', 'mapping_sha256'), ('review.html', 'html_sha256')]:
        check(audit.sha((packet / fn).read_bytes()) == manifest[key], 'Packet changed: ' + fn)
    sources = manifest['sources']
    check(len(sources) == 1, 'Expected one SFEP run')
    for fn, key in [('config.json', 'config_sha256'), ('probes.json', 'probes_sha256'), ('slot_attempts.json', 'attempts_sha256')]:
        check(audit.sha((run / fn).read_bytes()) == sources[0][key], 'Run changed: ' + fn)
    cfg = audit.load(run / 'config.json')
    check(cfg['protocol'] == sfep.PROTOCOL and cfg['method'] == sfep.METHOD and cfg['slot_types'] == sfep.SLOTS, 'Wrong SFEP run')
    check(cfg['input_histories_sha256'] == manifest['history_sha256'], 'History mismatch')
    probes = audit.load(run / 'probes.json')
    check((records, mapping) == audit.blind(probes), 'Blinded records do not reconstruct')
    pid = audit.sha(audit.canonical(dict(records=records, mapping=mapping, criteria=audit.CRITERIA, history=manifest['history_sha256'], sources=sources)))
    d = audit.load(decisions)
    check(d['protocol'] == audit.PROTOCOL and d['packet_id'] == pid == manifest['packet_id'], 'Wrong decision packet')
    check(d['completed'] is True and isinstance(d['reviewer'], str) and d['reviewer'].strip(), 'Incomplete review')
    byid = {r['review_id']: r for r in d['rows']}
    check(len(byid) == len(d['rows']) == len(mapping) and set(byid) == {m['review_id'] for m in mapping}, 'Review inventory differs')
    rows = []
    for m in mapping:
        r = byid[m['review_id']]; j = r['judgments']; note = r['notes']
        check(m['method'] == sfep.METHOD, 'Wrong method')
        check(set(j) == set(audit.CRITERIA) and all(x in audit.CHOICES for x in j.values()), 'Invalid judgments')
        check(isinstance(note, str) and (all(x == 'yes' for x in j.values()) or note.strip()), 'Missing notes')
        status = 'fail' if 'no' in j.values() else 'uncertain' if 'uncertain' in j.values() else 'pass'
        rows.append(dict(**m, **j, semantic_status=status, notes=note))
    attempts = audit.load(run / 'slot_attempts.json')
    keys = {(r['episode_alias'], r['slot']) for r in attempts}
    expected = {(e, s) for e in cfg['episode_aliases'] for s in sfep.SLOTS}
    check(len(keys) == len(attempts) and keys == expected, 'Slot inventory differs')
    requested = len(attempts)
    check(requested > 0 and requested == manifest['requested_slots'], 'Requested slots differ')
    counts = Counter(r['status'] for r in attempts)
    check(set(counts) <= {'structural_and_lexical_pass', 'abstained', 'rejected'}, 'Unknown attempt status')
    check(dict(counts) == manifest['attempt_status_counts'], 'Attempt counts differ')
    accepted = counts['structural_and_lexical_pass']
    check(accepted == len(rows) == manifest['probe_count'], 'Accepted count differs')
    def probeid(r):
        return f"{r['episode_alias']}:{sfep.METHOD}:{r['slot'][1:]}"
    reviewed = {r['probe_id']: r for r in rows}
    check(set(reviewed) == {probeid(r) for r in attempts if r['status'] == 'structural_and_lexical_pass'}, 'Accepted slot IDs differ')
    status = Counter(r['semantic_status'] for r in rows)
    slot_rows = []
    for a in attempts:
        check(a['requested_type'] == sfep.SLOTS[a['slot']], 'Slot type differs')
        dep = 'AND' if a['requested_type'].endswith('_and') else 'OR' if a['requested_type'].endswith('_or') else 'SINGLETON'
        r = reviewed.get(probeid(a))
        check(r is None or r['dependency'] == dep, 'Dependency differs')
        slot_rows.append(dict(episode_alias=a['episode_alias'], slot=a['slot'], requested_type=a['requested_type'], dependency=dep, generation_status=a['status'], review_id=r['review_id'] if r else '', semantic_status=r['semantic_status'] if r else 'not_reviewed'))
    summary = dict(method=sfep.METHOD, requested=requested, accepted=accepted, passed=status['pass'], failed=status['fail'], uncertain=status['uncertain'], abstained=counts['abstained'], rejected=counts['rejected'], effective_yield=status['pass']/requested, accepted_semantic_pass_fraction=status['pass']/accepted if accepted else None, criterion_no={k:sum(r[k]=='no' for r in rows) for k in audit.CRITERIA}, criterion_uncertain={k:sum(r[k]=='uncertain' for r in rows) for k in audit.CRITERIA}, requested_dependency_counts=dict(Counter(r['dependency'] for r in slot_rows)), accepted_dependency_counts=dict(Counter(r['dependency'] for r in rows)), passed_dependency_counts=dict(Counter(r['dependency'] for r in rows if r['semantic_status']=='pass')), all_slots_pass=status['pass']==requested)
    out.mkdir(parents=True)
    for name, data in [('review_results.csv', rows), ('slot_results.csv', slot_rows)]:
        if data:
            with (out / name).open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    audit.dump(out / 'summary.json', [summary])
    audit.dump(out / 'config.json', dict(protocol='bamo-sfep-semantic-summary-v1', packet_id=pid, reviewer=d['reviewer'], decisions_sha256=audit.sha(decisions.read_bytes()), scope='development audit; no causal dependency or independent human-review claim'))
    print(f"SFEP semantic pass: {status['pass']}/{requested}; accepted={accepted}; failed={status['fail']}; uncertain={status['uncertain']}; abstained={counts['abstained']}; rejected={counts['rejected']}")
    print('Passed dependencies:', summary['passed_dependency_counts'])
    print('All-slot gate:', 'PASS' if summary['all_slots_pass'] else 'NOT PASSED')
    print('Saved:', out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('packet', 'run', 'decisions', 'output'):
        p.add_argument('--' + flag, type=Path, required=True)
    a = p.parse_args()
    summarize(a.packet, a.run, a.decisions, a.output)


if __name__ == '__main__':
    main()
