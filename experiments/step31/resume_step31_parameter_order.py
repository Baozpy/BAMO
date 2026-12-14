#!/usr/bin/env python3
"""Step31 identity recovery: prove exact locked parameter text modulo key ordering.

This wrapper does not edit a pinned source, change a request, or authorize a
retry. It runs the original support runner, replacing only the live generator
identity comparison with a strictly evidenced equivalence comparison. Every
other original guard (including both judge identities) remains in force.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

RUNNER = 'experiments/step31/run_step31_support_acquisition.py'
RUNNER_SHA = '40bb66d11b22be0fdebbe86127fea44dfc783b33c72edda0d55a27e106938786'
IDENTITY_MANIFEST = 'af247c0c6c3e800fb15937e841de5b9dd1c36adc49e00697b43528439d02e5c0'
VERSION = '0.40.18'
TAGS = ('qwen3.5:27b', 'gemma4:12b')
CAP = 2529
# At most 10! permutations. Larger nonmatching inputs fail closed.
MAX_KEYS = 10
SOURCE_URL = 'https://raw.githubusercontent.com/ollama/ollama/v0.40.18/server/routes.go'
KEY_PATTERN = re.compile(r'^([A-Za-z0-9_.-]+)[ \t]+(.+)$')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def read_json(path):
    return json.loads(Path(path).read_bytes())


def require_hash(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value),
            'Expected complete SHA256')


def parameter_groups(text):
    """Partition exact lines into contiguous parameter-key blocks.

    Never sort individual lines within a repeated key (e.g. stop sequences),
    normalize whitespace, normalize numeric values, or parse away any text.
    v0.40.18 iterates m.Options map keys and emits a key's array values in order.
    """
    require(isinstance(text, str), 'Parameter response must be a string')
    if text == '':
        return {}
    require('\r' not in text, 'Unexpected CR in parameter response')
    groups = {}
    prior = None
    for line in text.split('\n'):
        match = KEY_PATTERN.fullmatch(line)
        require(match is not None, 'Unexpected parameter line; no normalization permitted')
        key = match.group(1)
        require(key == prior or key not in groups,
                'Non-contiguous repeated parameter key; cannot prove ordering only')
        groups.setdefault(key, []).append(line)
        prior = key
    return {key: '\n'.join(lines) for key, lines in groups.items()}


def recover_locked_text(current, locked_hash):
    """Find an exact SHA256 preimage by moving whole, unchanged key blocks."""
    require_hash(locked_hash)
    groups = parameter_groups(current)
    current_hash = sha_text(current)
    if current_hash == locked_hash:
        matched = current
        order = tuple(groups)
        attempts = 1
    else:
        require(0 < len(groups) <= MAX_KEYS,
                f'Parameter-order proof blocked: {len(groups)} keys (limit {MAX_KEYS})')
        keys = tuple(groups)
        # Prefer the two common deterministic orders, then search all key orders.
        first = (tuple(sorted(keys)), tuple(reversed(keys)))
        tested = set()
        matched = None
        attempts = 0
        for order in itertools.chain(first, itertools.permutations(keys)):
            if order == keys or order in tested:
                continue
            # Only remember the two initial candidates, not millions of orders.
            if attempts < 2:
                tested.add(order)
            candidate = '\n'.join(groups[key] for key in order)
            attempts += 1
            if sha_text(candidate) == locked_hash:
                matched = candidate
                break
        require(matched is not None,
                'Cannot reconstruct exact locked parameter SHA256 from current key blocks; '
                'resume BLOCKED. Values/format may differ. Do not override the lock.')
    require(sha_text(matched) == locked_hash, 'Internal locked hash mismatch')
    require(parameter_groups(matched) == groups, 'Parameter block content changed')
    return dict(
        proof='exact_sha256_match_after_whole_key_block_permutation',
        original_order_already_matches=current_hash == locked_hash,
        locked_parameters_sha256=locked_hash,
        current_parameters_sha256=current_hash,
        reconstructed_parameters_sha256=sha_text(matched),
        current_key_order=list(groups),
        reconstructed_key_order=list(order),
        parameter_key_count=len(groups),
        permutations_examined=attempts,
        within_key_order_preserved=True,
        exact_lines_preserved=True,
        parameter_blocks_sha256=hashlib.sha256(canonical(groups)).hexdigest(),
        current_parameters=current,
        reconstructed_locked_parameters=matched,
    )


def compare_identity(old, live, parameter_text):
    require(old.get('tag') == live.get('tag'), 'Generator tag differs')
    tag = old['tag']
    excluded = {'metadata_response_sha256', 'parameters_sha256'}
    a = {k: v for k, v in old.items() if k not in excluded}
    b = {k: v for k, v in live.items() if k not in excluded}
    differences = sorted(k for k in set(a) | set(b)
                         if k not in a or k not in b or a[k] != b[k])
    require(a == b, f'{tag}: non-parameter identity differs: {differences}')
    require_hash(old.get('digest'))
    require(isinstance(parameter_text, str) and
            sha_text(parameter_text) == live.get('parameters_sha256'),
            f'{tag}: live parameter text/hash mismatch')
    evidence = recover_locked_text(parameter_text, old.get('parameters_sha256'))
    return dict(tag=tag, digest=old['digest'],
                all_other_original_identity_fields_match=True,
                identity_fields_compared=sorted(a),
                # Already excluded by the original generator guard, not a new relaxation.
                metadata_response_sha256_originally_excluded=True,
                locked_metadata_response_sha256=old.get('metadata_response_sha256'),
                live_metadata_response_sha256=live.get('metadata_response_sha256'),
                **evidence)


def prove_live(identity, ident):
    require(ident.get('ollama_version') == VERSION, 'Locked version differs')
    require(identity.api('/api/version').get('version') == VERSION,
            'Ollama version changed')
    seen = {}

    def fetch(path, body=None):
        response = identity.api(path, body)
        if path == '/api/show':
            tag = body['model']
            require(tag in TAGS and tag not in seen, 'Unexpected metadata query')
            seen[tag] = response.get('parameters')
        return response

    live = identity.get_models(fetch)
    old = ident['models']
    require(tuple(x['tag'] for x in old) == TAGS and
            tuple(x['tag'] for x in live) == TAGS and set(seen) == set(TAGS),
            'Generator coverage/order differs')
    proofs = [compare_identity(a, b, seen[b['tag']]) for a, b in zip(old, live)]
    require(identity.api('/api/version').get('version') == VERSION,
            'Ollama changed during identity inspection')
    return live, proofs


def self_test():
    # Use the same exact line/block form as the v0.40.18 response.
    blocks = ['temperature                    0.6',
              'stop                           "a"\nstop                           "b"',
              'top_k                          20']
    original = '\n'.join(blocks)
    current = '\n'.join([blocks[2], blocks[1], blocks[0]])
    locked_hash = sha_text(original)
    def reject(f):
        try:
            f()
        except ValueError:
            return
        raise AssertionError('A negative test was accepted')
    p = recover_locked_text(current, locked_hash)
    require(p['reconstructed_locked_parameters'] == original, 'Reorder proof failed')
    require(recover_locked_text(original, locked_hash)['original_order_already_matches'],
            'Exact hash path failed')
    reject(lambda: recover_locked_text(current.replace('0.6', '0.7'), locked_hash))
    reject(lambda: recover_locked_text(current.replace('"a"\nstop', '"b"\nstop').replace('"b"\ntemperature', '"a"\ntemperature'), locked_hash))
    reject(lambda: recover_locked_text(current.replace('0.6', '0.60'), locked_hash))
    reject(lambda: recover_locked_text(current + '\nnew_key 1', locked_hash))
    reject(lambda: recover_locked_text('\n'.join(blocks[::2]), locked_hash))
    reject(lambda: parameter_groups('stop "a"\ntop_k 20\nstop "b"'))
    reject(lambda: recover_locked_text('\n'.join(f'k{i} {i}' for i in range(11)), locked_hash))
    old = dict(tag=TAGS[0], digest='a'*64, template_sha256='b'*64,
               parameters_sha256=locked_hash, metadata_response_sha256='c'*64)
    live = dict(old, parameters_sha256=sha_text(current), metadata_response_sha256='d'*64)
    require(compare_identity(old, live, current)['all_other_original_identity_fields_match'],
            'Identity equivalence failed')
    reject(lambda: compare_identity(old, dict(live, digest='f'*64), current))
    reject(lambda: compare_identity(old, dict(live, template_sha256='f'*64), current))
    reject(lambda: compare_identity(old, live, original))
    return dict(status='step31_parameter_order_self_test_passed',
                exact_locked_hash_reconstructed=True,
                repeated_key_order_preserved=True,
                changed_value_rejected=True, changed_format_rejected=True,
                changed_key_set_rejected=True, changed_digest_rejected=True,
                changed_template_rejected=True, mismatched_live_hash_rejected=True,
                noncontiguous_key_rejected=True, bounded_search=True, model_calls=0)


def load_runner(root):
    path = root / RUNNER
    require(path.is_file() and sha_file(path) == RUNNER_SHA,
            'Original acquisition runner differs; do not overwrite its lock')
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('step31_original_acq_resume', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def validate_resume(root, runner, judge, pin, support, judgment):
    require_hash(pin)
    require(support == judgment == CAP, 'Original explicit call ceilings required')
    require(os.environ.get('HF_HUB_OFFLINE') == '1', 'Set HF_HUB_OFFLINE=1')
    judge.verify(root / runner.IDENT, IDENTITY_MANIFEST)
    judge.verify(root / runner.LOCK, pin)
    out = root / runner.RUN
    expected = dict(acquisition_lock_manifest_sha256=pin,
                    script_sha256=RUNNER_SHA, support_calls_authorized=support,
                    primary_judge_calls_authorized=judgment, **runner.ZERO)
    require(out.is_dir() and not (out / 'manifest.json').exists() and
            read_json(out / 'authorization.json') == expected,
            'No matching incomplete acquisition run')
    return out


def print_json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['self-test', 'audit', 'resume'])
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--acquisition-manifest')
    parser.add_argument('--authorize-support-calls', type=int, default=0)
    parser.add_argument('--authorize-primary-judge-calls', type=int, default=0)
    args = parser.parse_args()
    tests = self_test()
    if args.action == 'self-test':
        print_json(tests)
        return
    root = args.root.resolve()
    runner = load_runner(root)
    if args.action == 'audit':
        # Only pinned metadata modules, no source histories or inference.
        ipath = 'experiments/step31/prepare_step31_model_identity_v2.py'
        jpath = 'experiments/step31/lock_step31_judge_protocol.py'
        identity = runner.module(root, ipath, runner.EXTRA[ipath])
        judge = runner.module(root, jpath, runner.EXTRA[jpath])
        judge.verify(root / runner.IDENT, IDENTITY_MANIFEST)
        judge.verify(root / runner.JLOCK, runner.PINS[runner.JLOCK])
        _, proofs = prove_live(identity, read_json(root / runner.IDENT / 'summary.json'))
        require(judge.inspect() == read_json(root / runner.JLOCK / 'summary.json')['judges'],
                'Judge identity changed; original strict comparison not relaxed')
        print_json(dict(status='step31_parameter_order_equivalence_proved',
                        ollama_version=VERSION, proofs=proofs, judges_match=True,
                        model_calls=0, experiment_files_modified=False))
        return

    mods = runner.algorithms(root)
    out = validate_resume(root, runner, mods['judge'], args.acquisition_manifest,
                          args.authorize_support_calls, args.authorize_primary_judge_calls)

    def check_live_with_proof(identity, ident):
        # Called at exactly the original live identity gate, after request plan
        # reconstruction and before any new generation/judgment attempts.
        live, proofs = prove_live(identity, ident)
        # Take the original run guard briefly to ensure evidence is not added to
        # an already active or finalized run. The runner reacquires it itself.
        with (out / '.run_guard').open('a+b') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            validate_resume(root, runner, mods['judge'], args.acquisition_manifest,
                            args.authorize_support_calls, args.authorize_primary_judge_calls)
            stats = {}
            for phase in ('generation', 'judge'):
                intents = {p.stem for p in (out / phase / 'intents').glob('*.json')}
                receipts = {p.stem for p in (out / phase / 'receipts').glob('*.json')}
                require(receipts <= intents, 'Orphan receipt detected')
                stats[phase] = dict(attempts=len(intents), receipts=len(receipts),
                                    pending=len(intents-receipts))
            evidence = dict(
                status='step31_parameter_order_equivalence_proved_before_resume',
                protocol='bamo-step31-parameter-order-identity-recovery-v1',
                original_runner_sha256=RUNNER_SHA,
                wrapper_sha256=sha_file(__file__),
                original_identity_manifest_sha256=IDENTITY_MANIFEST,
                acquisition_lock_manifest_sha256=args.acquisition_manifest,
                original_authorization_sha256=sha_file(out / 'authorization.json'),
                ollama_version=VERSION, source_reference=SOURCE_URL,
                source_rule='v0.40.18 /api/show traverses m.Options map keys; '
                            'each array value is emitted in original within-key order',
                proofs=proofs, prior_attempt_counts=stats,
                original_judge_guard_unchanged=True,
                original_requests_and_retry_policy_unchanged=True,
                original_files_and_lock_manifests_unchanged=True,
                original_authorizations_unchanged=True,
                model_calls_by_identity_proof=0,
                self_test=tests,
            )
            path = out / 'identity_resume_proofs' / f'{time.time_ns()}.json'
            runner.journal(path, evidence)
        print_json(dict(status=evidence['status'],
                        models=[dict(tag=p['tag'],
                                     locked_hash=p['locked_parameters_sha256'],
                                     reconstructed_hash=p['reconstructed_parameters_sha256'],
                                     parameters_unchanged_modulo_key_order=True,
                                     permutations_examined=p['permutations_examined']) for p in proofs],
                        proof_receipt=str(path.relative_to(root)),
                        proof_receipt_sha256=sha_file(path),
                        prior_attempt_counts=stats, model_calls_by_identity_proof=0))
        return live

    # Scope the one compatibility amendment to this process. No on-disk source
    # modification, no mutation of the model identity receipt or request plan.
    original = mods['diag'].check_live
    mods['diag'].check_live = check_live_with_proof
    try:
        result = runner.run(root, mods, args.acquisition_manifest,
                            args.authorize_support_calls,
                            args.authorize_primary_judge_calls, True)
    finally:
        mods['diag'].check_live = original
    print_json(result)


if __name__ == '__main__':
    main()
