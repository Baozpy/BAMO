"""Resume BAMO semantic coverage v1 with conservative ellipsis recovery.

The original script and immutable configuration remain unchanged. Only unique,
ordered, within-record omissions are expanded; the original validator still
checks every judgment. Raw responses and canonical quotations are preserved.
"""
import hashlib
import re
from pathlib import Path

import build_mmdu_semantic_coverage as original

EXPECTED_ORIGINAL_SHA256 = '0e4f31f553150589597eb3c334e8f34df72065bb2fb62bdd3a7b345ea8d92569'
PATCH_VERSION = 'exact-ellipsis-recovery-v1'
ORIGINAL_PARSE = original.parse_coverage
ORIGINAL_RUN = original.run
ORIGINAL_SELF_TEST = original.self_test


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recover_quote(quote, source):
    quote = original.norm(quote)
    source = original.norm(source)
    if not quote or quote in source:
        return quote
    if not re.search(r'\.{3,}|…', quote):
        return quote
    parts = [p.strip() for p in re.split(r'\.{3,}|…', quote)]
    # Reject short, missing, repeated, reversed, or ambiguous anchors.
    if len(parts) < 2 or any(len(p) < 12 for p in parts):
        return quote
    spans = []
    for part in parts:
        starts = [m.start() for m in re.finditer(r'(?=' + re.escape(part) + r')', source)]
        if len(starts) != 1:
            return quote
        start = starts[0]
        spans.append((start, start + len(part)))
    if any(b[0] < a[1] for a, b in zip(spans, spans[1:])):
        return quote
    if any(b[0] - a[1] > 1000 for a, b in zip(spans, spans[1:])):
        return quote
    return source[spans[0][0]:spans[-1][1]]


def patched_parse(data, facts, obs, condition):
    # First preserve exact behavior for all valid responses and old caches.
    try:
        return ORIGINAL_PARSE(data, facts, obs, condition)
    except ValueError:
        pass
    source = original.evidence_source(obs, condition)
    rows = data['judgments']
    if not isinstance(rows, list):
        return ORIGINAL_PARSE(data, facts, obs, condition)
    repaired = []
    changed = []
    for row in rows:
        r = dict(row)
        t, role, q = r.get('turn'), r.get('role'), r.get('quote')
        if (r.get('label') in ('supported', 'partial', 'contradicted')
                and type(t) is int and isinstance(role, str)
                and (t, role) in source and isinstance(q, str)):
            expanded = recover_quote(q, source[(t, role)])
            if expanded != original.norm(q):
                r['quote'] = expanded
                changed.append(r.get('fact_id'))
        repaired.append(r)
    # Never skip the original ID, label, role, turn, or exact-quote checks.
    parsed = ORIGINAL_PARSE(dict(data, judgments=repaired), facts, obs, condition)
    if changed:
        print(f'  Verified ellipsis expansion: {condition}, fact_ids={changed}', flush=True)
    return parsed


def patched_run(args):
    if args.plan:
        return ORIGINAL_RUN(args)
    config_path = args.output / 'config.json'
    if not config_path.is_file():
        raise ValueError('Resume requires the existing pilot config.json')
    config = original.base.load(config_path)
    if config.get('code_sha256') != EXPECTED_ORIGINAL_SHA256 or config.get('protocol') != original.PROTOCOL:
        raise ValueError('Unexpected original pilot configuration; do not overwrite the cache')
    manifest = dict(patch_version=PATCH_VERSION, original_sha256=EXPECTED_ORIGINAL_SHA256,
                    wrapper_sha256=sha(__file__), original_config_sha256=sha(config_path),
                    policy='Unique ordered literal anchors in the same turn and role; expand to contiguous source span; strict validation retained',
                    prompts_changed=False, labels_changed=False)
    path = args.output / 'resume_patch_provenance.json'
    if path.exists():
        if original.base.load(path) != manifest:
            raise ValueError('Resume patch provenance mismatch')
    else:
        original.base.write_json(path, manifest)
    return ORIGINAL_RUN(args)


def self_test():
    ORIGINAL_SELF_TEST()
    a = 'The carpet has a red central medallion'
    b = 'The border contains green floral patterns.'
    source = a + ', with several decorative details. ' + b
    quote = a + '... ' + b
    assert recover_quote(quote, source) == source
    assert recover_quote(a + '… ' + b, source) == source
    assert recover_quote(quote, source + ' ' + a) == quote
    assert recover_quote(b + '... ' + a, source) == b + '... ' + a
    assert recover_quote(a + '... hallucinated flower', source) == a + '... hallucinated flower'
    facts = [{'fact_id':'f1', 'fact':'The rug has a red medallion.', 'category':'attribute'}]
    obs = {'history':[{'turn':4,'question':'What is visible?', 'answer':source}]}
    data = {'judgments':[{'fact_id':'f1','label':'partial','turn':4,'role':'assistant','quote':quote}]}
    result = patched_parse(data, facts, obs, 'full')
    assert result[0]['quote'] == source and result[0]['label'] == 'partial'
    assert data['judgments'][0]['quote'] == quote
    for bad, condition in [(data,'question_only'), ({'judgments':[dict(data['judgments'][0], quote='fake evidence')]},'full')]:
        try:
            patched_parse(bad, facts, obs, condition)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid evidence accepted')
    print('Resume patch self-test passed: unique expansion, ambiguity rejection, strict validation, unchanged raw output.')


def main():
    if sha(original.__file__) != EXPECTED_ORIGINAL_SHA256:
        raise ValueError('Original script hash mismatch; retain the original BAMO pilot script')
    original.parse_coverage = patched_parse
    original.run = patched_run
    original.self_test = self_test
    original.main()


if __name__ == '__main__':
    main()
