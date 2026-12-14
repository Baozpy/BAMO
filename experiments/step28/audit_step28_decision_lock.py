#!/usr/bin/env python3
"""Read-only Step28C.3 audit of the corrected support-only decision lock.
No model API, no QA reader, no edits to either canonical experiment branch.
Recompute selections using the pinned selectors; this is a replay audit, not
an independent mathematical implementation or independent semantic review.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
DECISION_PIN = '3522213d350f64f8a47bc7f115027ee12e784c87eb8279ee8b8a8a3d45630068'
PLAN_PIN = '28566205b03f41767aa082321ffa6260acbb553d60af936c3af88de86fa66d17'
WRAPPER_PIN = 'd55d6a5985736631f946cd0f320a0a9ef3712a4850323b79506ce9eab634244c'
BASE = Path('results/step28')
RECOVERED = BASE / 'support_acquisition_recovery_v1'
ORIGINAL = BASE / 'support_acquisition_v1'
EXPECTED_STATUS = {'scored': 759, 'uncertain': 6, 'failed': 2, 'context_flagged': 2}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def canonical_json(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def load_wrapper(path):
    spec = importlib.util.spec_from_file_location('step28_readonly_audit_recovery', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def without(rows, field):
    return [{k: v for k, v in row.items() if k != field} for row in rows]


def deny_api(*args, **kwargs):
    raise RuntimeError('Model calls prohibited during this audit')


def verify_replay(r, episodes, mods, plan, state):
    """Reveal only a matched stage's observations; reconstruct all choices."""
    prefix = r.fresh(plan)
    counts = []
    for i, stage in enumerate(state['stages']):
        start = time.perf_counter()
        require(r.queue_stage(episodes, mods, prefix), f'Stage {i}: premature termination')
        chosen = prefix['stages'][-1]
        require(chosen['round'] == stage['round'], f'Stage {i}: round mismatch')
        require(without(chosen['requests'], 'selection_seconds') == without(stage['requests'], 'selection_seconds'),
                f'Stage {i}: selector replay mismatch; stop before QA')
        if i:
            actual = prefix['checkpoints'][-1]
            expected = state['checkpoints'][i-1]
            require(actual['round'] == expected['round'] and
                    without(actual['rows'], 'policy_view_seconds') == without(expected['rows'], 'policy_view_seconds'),
                    f'Checkpoint {i-1}: decision replay mismatch')
        newly = [k for k, x in prefix['cells'].items() if x['status'] == 'queued']
        for k in newly:
            x = state['cells'][k]
            require(x['first_stage'] == i and x['status'] in r.FINAL, f'Invalid first reveal: {k}')
            prefix['cells'][k] = copy.deepcopy(x)
        nlogical = len(stage['requests']) * (1 if i else len(r.METHODS))
        row = dict(stage=i, reservation_rows=len(stage['requests']), logical_requests=nlogical,
                   new_unique_cells=len(newly), shared_or_cached=nlogical-len(newly),
                   replay_seconds=time.perf_counter()-start)
        counts.append(row)
        print(json.dumps({'audit_stage_replayed': row}), flush=True)
    require(not r.queue_stage(episodes, mods, prefix) and prefix['complete'], 'Terminal replay mismatch')
    require(set(prefix['cells']) == set(state['cells']), 'Replay cell coverage mismatch')
    require(len(prefix['checkpoints']) == len(state['checkpoints']) == 9, 'Checkpoint count mismatch')
    for i, (a, b) in enumerate(zip(prefix['checkpoints'], state['checkpoints'])):
        require(a['round'] == b['round'] == i and without(a['rows'], 'policy_view_seconds') == without(b['rows'], 'policy_view_seconds'),
                f'Checkpoint {i}: replay mismatch')
    require(sum(x['logical_requests'] for x in counts) == 2440 and sum(x['new_unique_cells'] for x in counts) == 769,
            'Replay request totals mismatch')
    return prefix, counts


def verify_final(r, episodes, mods, prefix, final):
    recomputed = list(prefix['checkpoints'][-1]['rows'])
    for alias, e in episodes.items():
        al = r.allocator(e, mods)
        for b, w, ix in zip(al.budgets, al.weights, al.references):
            recomputed.append(dict(episode=alias, method='fixed_reference', policy='fixed_reference',
                                   budget=b, weight=float(w), selected=al.arms[ix], memory_bytes=int(al.costs[ix])))
    require(len(final) == len(recomputed) == 957, 'Final decision count mismatch')
    require(without(final, 'policy_view_seconds') == without(recomputed, 'policy_view_seconds'), 'Final decisions differ from full selector replay')
    groups = collections.defaultdict(list)
    expected = collections.Counter()
    for alias, e in episodes.items():
        for budget in e['meta']['budgets']:
            for method in r.METHODS:
                for policy in ('certified', 'ungated'):
                    expected[(alias, method, policy, budget)] += 1
            expected[(alias, 'fixed_reference', 'fixed_reference', budget)] += 1
    observed = collections.Counter((x['episode'], x['method'], x['policy'], x['budget']) for x in final)
    require(observed == expected, 'Final coverage mismatch')
    for row in final:
        e = episodes[row['episode']]
        arm_cost = dict(zip(e['arms'], e['costs']))
        require(row['selected'] in arm_cost and row['memory_bytes'] == arm_cost[row['selected']] <= row['budget'], 'Final budget violation')
        require(math.isclose(row['weight'], 1/3, rel_tol=0, abs_tol=1e-12), 'Unexpected budget weight')
        if row['policy'] != 'fixed_reference':
            require(row['logical_calls'] == e['meta']['logical_calls_per_method'], 'Per-method logical cap mismatch')
            is_ref = row['selected'] == row['reference']
            require(row['fallback'] == is_ref, 'Fallback flag mismatch')
            require(math.isfinite(row['signed_bound']), 'Nonfinite certificate')
            require(row['certified'] == (not is_ref and row['signed_bound'] <= -1e-8), 'Certificate flag mismatch')
            if row['policy'] == 'certified':
                require(is_ref or row['certified'], 'Unsafe certified deployment')
        groups[(row['method'], row['policy'])].append(row)
    aggregates = []
    for (m, policy), rows in sorted(groups.items()):
        n = len(rows)
        require(n == 87, 'Policy group size mismatch')
        rec = dict(method=m, policy=policy, decisions=n,
                   mean_memory_bytes=sum(x['memory_bytes'] for x in rows)/n)
        if policy != 'fixed_reference':
            rec.update(certified_count=sum(x['certified'] for x in rows), fallback_count=sum(x['fallback'] for x in rows),
                       mean_signed_bound=sum(x['signed_bound'] for x in rows)/n,
                       mean_certified_improvement_lower=sum(-x['signed_bound'] if x['certified'] else 0 for x in rows)/n)
        aggregates.append(rec)
    return aggregates, len({(x['episode'], x['selected']) for x in final})


def archive(root, out, orig, episodes, plan, report, dest):
    """Archive support-only evidence, selected L/M payloads and pinned source.
    Full media tree is verified locally by setup, not exported wholesale.
    """
    paths = set()
    def add(p):
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root), f'Missing or unsafe member: {p}')
        paths.add(p)
    def locked_tree(p):
        add(p/'manifest.json')
        for name, h in read(p/'manifest.json').items():
            f = p/name
            add(f)
            require(digest(f) == h, f'Locked member mismatch: {f}')
    for branch in (out, orig):
        for n in ('plan.json', 'state.json'):
            add(branch/n)
        ledger = read(branch/'state.json')
        for x in ledger['cells'].values():
            if 'raw_file' in x and (branch/x['raw_file']).exists():
                add(branch/x['raw_file'])
                if 'raw_sha256' in x:
                    require(digest(branch/x['raw_file']) == x['raw_sha256'], 'Raw digest changed during archive')
        for b in ledger['batches']:
            for sub, name, field in (('packets', 'packet', 'packet_sha256'), ('scores', 'scores', 'score_sha256')):
                f = branch/sub/f'{name}_{b["batch"]:03d}.json'
                add(f)
                require(digest(f) == b[field], 'Batch digest changed during archive')
    for n in ('recovery_provenance.json','recovery_costs.json','recovery_wrapper.py',
              'step28_semantic_review_v1.json','step28_recovery_replay_audit_v1.json'):
        add(out/n)
    locked_tree(out/'decision_lock')
    locked_tree(root/BASE/'support_annotation_lock_v1')
    media = root/BASE/'history_preflight_v1'
    add(media/'manifest.json')
    add(root/BASE/'source_inventory_v1'/'algorithm_lock.json')
    add(root/'experiments/step28/run_step28_support_acquisition.py')
    for name in plan['implementation_pins']:
        add(root/name)
    for alias, e in episodes.items():
        add(media/'histories'/f'{alias}.json')
        add(media/'histories'/f'{alias}_allocations.json')
        for im in e['h']['images']:
            for quality in ('L', 'M'):
                add(media/im['levels'][quality]['asset'])
    manifest = {}
    def write_member(z, name, data):
        require(name not in manifest, f'Duplicate archive name {name}')
        manifest[name] = sha(data)
        z.writestr(name, data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='.step28-audit-', suffix='.zip', dir=dest.parent, delete=False) as t:
        tmp = Path(t.name)
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(paths):
                write_member(z, p.relative_to(root).as_posix(), p.read_bytes())
            write_member(z, 'audit/audit_report.json', canonical_json(report))
            write_member(z, 'audit/audit_step28_decision_lock.py', Path(__file__).read_bytes())
            z.writestr('audit/archive_manifest.json', canonical_json(manifest))
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None, 'Archive CRC mismatch')
            require(set(z.namelist()) == set(manifest) | {'audit/archive_manifest.json'}, 'Archive inventory mismatch')
            require(all(sha(z.read(n)) == h for n,h in manifest.items()), 'Archive digest mismatch')
        for p in (out, orig):
            require(not (p/'execution.lock').exists(), 'Execution became active; audit snapshot rejected')
        require(digest(out/'state.json') == report['state_file_sha256'] and digest(orig/'state.json') == report['original_state_file_sha256'] and digest(out/'decision_lock'/'manifest.json') == DECISION_PIN,
                'Canonical snapshot changed during audit')
        require(all(digest(root/n) == h for n,h in manifest.items() if not n.startswith('audit/')), 'Source changed during archiving')
        os.link(tmp, dest)  # same directory, atomic no-overwrite publication
    finally:
        tmp.unlink(missing_ok=True)
    return dict(archive=str(dest), archive_sha256=digest(dest), archive_manifest_entries=len(manifest), archive_bytes=dest.stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    root = a.root.resolve()
    out, orig = root/RECOVERED, root/ORIGINAL
    dest = a.output.expanduser().resolve()
    require(not dest.exists() and dest.suffix == '.zip', 'Use a new ZIP output path')
    require(not dest.is_relative_to(root), 'Export outside the repository')
    require(not any((p/'execution.lock').exists() for p in (out, orig)), 'Experiment active; do not audit concurrently')
    start = time.perf_counter()
    state_pin, original_pin = digest(out/'state.json'), digest(orig/'state.json')
    lock = out/'decision_lock'
    require(digest(lock/'manifest.json') == DECISION_PIN, 'Decision manifest pin mismatch')
    require(digest(out/'recovery_wrapper.py') == WRAPPER_PIN, 'Recovery wrapper pin mismatch')
    wrapper = load_wrapper(out/'recovery_wrapper.py')
    r = wrapper.load_runner(root)
    prov = read(out/'recovery_provenance.json')
    require(digest(out/'recovery_wrapper.py') == prov['recovery_wrapper_sha256'], 'Recovery wrapper provenance mismatch')
    episodes, mods, plan = r.setup(root)
    mods['pre'].api = deny_api
    require(read(out/'plan.json') == plan and r.sha(r.canon(plan)) == PLAN_PIN, 'Plan pin mismatch')
    rev, rep = wrapper.review_inputs(r, out)
    cache = wrapper.source_cache(r, root, episodes, mods, plan, rev, verify_all_bodies=True)
    state = read(out/'state.json')
    r.validate_state(state, plan, out)
    require(wrapper.selection_hash(r, state) == rep['corrected_selection_digest'] == prov['initial_corrected_selection_sha256'], 'Recovery selection provenance mismatch')
    require(state['complete'] and state['active_batch'] is None, 'Acquisition is not complete')
    summary = r.summary(state)
    require(summary['statuses'] == EXPECTED_STATUS and summary['stages'] == 9 and summary['batches'] == 37 and summary['logical_reserved'] == 2440 and summary['unique_reserved'] == summary['physical_attempts'] == 769 and summary['cache_savings_reserved'] == 1671 and summary['current_stage_queued'] == 0, 'Final ledger mismatch')
    require(summary['prompt_tokens_known'] == 7729319 and summary['generated_tokens_known'] == 81924 and math.isclose(summary['inference_seconds_known'], 75816.14860185457, rel_tol=0, abs_tol=1e-7), 'Recorded costs differ from terminal ledger')
    require(summary['official_qa_fields_used'] == summary['official_reward_calls_authorized'] == 0 and not summary['context_certified'], 'Scope mismatch')
    costs = wrapper.costs(r, state, cache)
    require(costs == read(out/'recovery_costs.json'), 'Recovery cost receipt mismatch')
    require(costs['original_physical_attempts'] == costs['reused_in_corrected_trajectory'] == 336 and costs['new_physical_attempts_after_recovery'] == 433 and costs['original_attempts_not_selected_yet'] == 0 and costs['actual_total_physical_attempts_including_quarantined'] == 769, 'Recovery physical accounting mismatch')
    manifest = r.verify(lock, DECISION_PIN)
    require(set(manifest) == {'final_decisions.json','support_checkpoints.json','summary.json','provenance.json'}, 'Decision manifest member mismatch')
    require(read(lock/'provenance.json') == dict(plan_sha256=digest(out/'plan.json'), state_sha256=state_pin, official_qa_fields_used=0, official_reward_calls_authorized=0), 'Decision lock provenance mismatch')
    require(read(lock/'summary.json') == summary and read(lock/'support_checkpoints.json') == state['checkpoints'], 'Decision lock/ledger mismatch')
    seen = set(); duplicates = {}; verdicts = collections.Counter(); flags = []
    for b in state['batches']:
        bn = b['batch']; packet = read(out/'packets'/f'packet_{bn:03d}.json'); scores = read(out/'scores'/f'scores_{bn:03d}.json')
        require(packet['protocol'] == scores['protocol'] == r.P and packet['rubric'] == r.RUBRIC and scores['independent_review'] is False, 'Scoring protocol mismatch')
        keymap = {r.sha((state['plan_sha256']+'|'+k).encode()):k for k in b['keys']}
        require(not seen.intersection(b['keys']), 'Duplicate batch key')
        seen.update(b['keys'])
        for k in b['keys']:
            require(state['cells'][k]['batch'] == bn, 'Cell/batch binding mismatch')
        for item in packet['items']:
            k = keymap[item['item_id']]; alias, _, task = k.split('|'); x = state['cells'][k]
            q = episodes[alias]['q'][int(task)]
            require(all(item[f] == q[f] for f in ('question','reference_answer','scoring_key')), 'Support annotation binding mismatch')
            require(item['answer'] == read(out/x['raw_file'])['message']['content'], 'Raw/packet answer mismatch')
            tag = (alias, task, x['answer_sha256']); v = x['verdict']; require(duplicates.get(tag, v) == v, 'Repeated answer label conflict')
            duplicates[tag] = v; verdicts[v] += 1
    require(seen == set(state['cells']) and sum(verdicts.values()) == 765, 'Batch/semantic coverage mismatch')
    raw_classifications = 0
    for k, x in sorted(state['cells'].items()):
        require(r.sha(r.canon(r.prepare_body(k, episodes, mods, plan))) == x['request_sha256'], f'Request body digest mismatch: {k}')
        if x['status'] in ('scored','uncertain','context_flagged'):
            c = r.classify(read(out/x['raw_file']))
            require(c['status'] == ('context_flagged' if x['status']=='context_flagged' else 'awaiting_score'), 'Raw classification mismatch')
            require(all(c[f] == x[f] for f in ('prompt_tokens','generated_tokens','done_reason','answer_sha256')), 'Raw metadata mismatch')
            raw_classifications += 1
        if x['status'] in ('failed','context_flagged','uncertain'):
            flags.append({f:x[f] for f in ('status','batch','done_reason','prompt_tokens','generated_tokens','error_type','interval') if f in x} | {'cell':k})
        if k in cache['attempted']:
            old = cache['state']['cells'][k]
            require(all(x.get(f) == old.get(f) for f in ('request_sha256','raw_sha256','prompt_tokens','generated_tokens','seconds','answer_sha256')), 'Recovered raw or cost mismatch')
            if k in cache['labels']:
                require(x['verdict'] == cache['labels'][k]['verdict'] and x['score_reason'] == cache['labels'][k]['reason'], 'Recovered semantic correction mismatch')
    require(raw_classifications == 767 and len(flags) == 10, 'Raw classification counts mismatch')
    print(json.dumps(dict(audit_phase='ledger_and_request_binding_passed', request_hashes=769, raw_classifications=raw_classifications)), flush=True)
    prefix, stages = verify_replay(r, episodes, mods, plan, state)
    final = read(lock/'final_decisions.json')
    aggregates, unique = verify_final(r, episodes, mods, prefix, final)
    report = dict(status='support_decision_replay_audit_passed', decision_manifest_sha256=DECISION_PIN,
                  plan_canonical_sha256=PLAN_PIN, state_file_sha256=state_pin, original_state_file_sha256=original_pin,
                  audit_script_sha256=digest(Path(__file__)), summary=summary, recovery_costs=costs,
                  request_body_hashes_verified=769, original_request_hashes_verified=336,
                  raw_responses_reclassified=raw_classifications, semantic_verdict_counts=dict(verdicts), nonexact_cells=flags,
                  stage_replay=stages, checkpoints_recomputed=9, checkpoint_rows_recomputed=9*870,
                  final_decisions_recomputed=957, budget_violations=0, unsafe_certified_deployments=0,
                  policy_aggregates=aggregates, distinct_episode_allocation_pairs=unique,
                  model_calls=0, official_qa_fields_used=0, official_reward_calls_authorized=0,
                  context_certified=False, independent_semantic_review=False, independent_algorithm_implementation=False,
                  protocol_deviation=prov['protocol_deviation'], audit_seconds=time.perf_counter()-start,
                  scope='Read-only exact replay with pinned selectors on stage-limited method evidence, raw and request hash verification, final budget and gate checks. No independent correctness adjudication, context-fit proof or downstream performance claim. Full media manifest verified locally; archive includes selected history metadata and L/M payloads, not entire preflight tree.')
    receipt = archive(root, out, orig, episodes, plan, report, dest)
    print(json.dumps({k:v for k,v in report.items() if k not in ('nonexact_cells','stage_replay','policy_aggregates')} | receipt, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
