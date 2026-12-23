#!/usr/bin/env python3
"""Step48C.3: freeze a CaptionQA paired 2/4-option mechanism panel.

Local noncommercial academic research only. Reads only pinned structural
metadata, not parquet data pages, images, note values, questions or keys.
Later stages must honor the immutable selection and protocol. Never replace
an excluded item, inspect endpoint outcomes before locking the routes/null,
or export source or derived QA/media. This script authorizes no inference.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

BASE = Path('results/step33')
SCRIPTS = Path('experiments/step33')
C2 = SCRIPTS / 'prepare_step48c2_captionqa_intake.py'
C2_SHA = 'f39d696435b22a4d46e816f101f3c2796c092ada5a2a4a137c433f393e922e5d'
AUDIT_PIN = '5a23673a25eaaafb749f857089f19d90bd5ec6b432bbeba72e300c3262e44316'
INTAKE_PIN = '3af7606a5f8f46cc93e6f03d66715cb21c7a217d91ce7ec41bdd01a82fa96864'
B_REPORT_SHA = 'ceac54639ad63dbb529bd7d72a618113e00e826fa86ca47c0088ccd9f88d9f25'
OUT = BASE / 'captionqa_step48c3_panel_lock_v1'
N = 100
MIN = 80
SEED = 2026122003
DISTRACTOR_SEED = 2026122004
POSITION_SEED = 2026122005
NULL_SEEDS = {'2': 2026122006, '4': 2026122007}
BOOTSTRAP_SEED = 2026122008
NULL_DRAWS = 100000
MIN_ACCEPTED = 10000
BOOTSTRAP_DRAWS = 20000
MC_ALPHA = 0.01
DOMAINS = {'natural': 158, 'document': 178, 'ecommerce': 121, 'embodiedai': 200}
ELIGIBLE = {'natural': 113, 'document': 177, 'ecommerce': 121, 'embodiedai': 162}
EXPECTED = {'eligible_structural_component': 573, 'decode_or_render_failed': 46, 'not_single_image': 38}
FP = ('raw_sha256', 'rgb_sha256', 'M_sha256')
FP_NUM = ('bytes', 'width', 'height', 'M_bytes')
AUDIT_MEMBERS = {'summary.json', 'structural_rows_private.json', 'image_components_private.json'}
INTAKE_MEMBERS = {'summary.json', 'cached_payloads_private.json'}
PINS = {
 'intake': INTAKE_PIN, 'structural_audit': AUDIT_PIN,
 'source': '8d0fee92f98b02cb7002496501fa98299b4e32f948b9a0857fbbf7510c6eb59f',
 'documentation': 'cbc6f8422347d96c514d63f7fa5e68a0f4f148b9314de8e6340b1a0e53c48073',
}
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0, network_downloads=0,
    parquet_data_pages_decoded=False, image_pixels_decoded=0, question_text_values_decoded=0,
    option_text_values_decoded=0, answer_key_values_decoded=0, sketch_values_decoded=0,
    prior_endpoint_values_read=0, test_qa_read=0, original_results_changed=False,
    original_labels_changed=False, source_dataset_modified=False, raw_or_derived_qa_exported=False,
    raw_or_rendered_images_exported=False, author_export_authorized=False,
    native_semantic_validity_verified=False, native_answer_keys_verified=False,
    complete_prior_exposure_certified=False, independent_human_gold=False,
    independent_replication=False, inference_authorized=False, write_authorized=False,
    evaluation_authorized=False, prospective_evidence=False, primary_evaluated=False,
    primary_positive_evidence=False, calibration_authorized=False, risk_guarantee_claimed=False,
    official_evaluator_reproduced=False, context_truncation_certified=False, runtime_fit_verified=False)


def need(x, msg):
    if not x:
        raise ValueError(msg)


def enc(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def own():
    return sha(Path(__file__).read_bytes())


def hexhash(v):
    return isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) is not None


def posint(v):
    return type(v) is int and v > 0


def read_checked(p, pin):
    need(p.is_file() and not p.is_symlink(), 'Missing or unsafe pinned file: '+str(p))
    b = p.read_bytes()
    need(sha(b) == pin, 'File digest mismatch: '+str(p))
    return b


def module(p, pin, name):
    read_checked(p, pin)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def uniform_index(n, seed, purpose, ident):
    """Version-independent SHA256 rejection sampler, with disjoint purposes."""
    need(posint(n) and n <= (1 << 256), 'Invalid uniform range')
    lim = (1 << 256) - ((1 << 256) % n)
    ctr = 0
    while True:
        a = int(sha(enc(['captionqa-step48c3-v1', seed, purpose, ident, ctr])), 16)
        if a < lim:
            return a % n
        ctr += 1


def permutation(xs, seed, purpose, ident):
    a = list(xs)
    for j in range(len(a)-1, 0, -1):
        k = uniform_index(j+1, seed, purpose, [ident, j])
        a[j], a[k] = a[k], a[j]
    return a


def option_indices(component_id, question_index, correct_index):
    """Private pre-outcome adapter ONLY. Router never receives this join or key.
    Inputs are original native indices; displayed strings remain unmodified.
    """
    need(hexhash(component_id) and type(question_index) is int and question_index >= 0
         and type(correct_index) is int and 0 <= correct_index < 4, 'Invalid private join')
    ident = [component_id, question_index]
    wrong = [i for i in range(4) if i != correct_index]
    distractor = wrong[uniform_index(3, DISTRACTOR_SEED, 'one-native-distractor', ident)]
    p2 = permutation([correct_index, distractor], POSITION_SEED, 'position-k2', ident)
    p4 = permutation(range(4), POSITION_SEED, 'position-k4', ident)
    return {'2': p2, '4': p4, 'distractor_native_index': distractor}


def normalized_option(s):
    # Used only to reject duplicate/empty candidate texts; never rewrite display.
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def native_key(question, choices, answer):
    """Exact text adapter, no letter/int inference or fuzzy/semantic key repair."""
    need(isinstance(question, str) and question.strip(), 'blank_question')
    need(isinstance(choices, list) and len(choices) == 4 and
         all(isinstance(c, str) and c.strip() for c in choices), 'malformed_four_choices')
    need(len(set(normalized_option(c) for c in choices)) == 4, 'duplicate_normalized_choices')
    need(isinstance(answer, str) and answer.strip(), 'blank_or_nontext_key')
    hits = [i for i, c in enumerate(choices) if c.strip() == answer.strip()]
    need(len(hits) == 1, 'native_answer_not_unique_exact_text_match')
    return hits[0]


def quotas(counts, n):
    total = sum(counts.values())
    need(total >= n > 0 and all(posint(v) for v in counts.values()), 'Inadequate capacity')
    q = {k: (v*n)//total for k,v in counts.items()}
    ties = sorted(counts, key=lambda k: (-(counts[k]*n % total), k))
    for k in ties[:n-sum(q.values())]:
        q[k] += 1
    need(sum(q.values()) == n and all(0 < q[k] <= counts[k] for k in q), 'Quota invariant')
    return q


def validate(rows, components, summary):
    need(isinstance(rows, list) and isinstance(components, list) and len(rows) == 657, 'Source coverage')
    need(Counter(x['domain'] for x in rows) == DOMAINS, 'Domain rows')
    by_id = {}
    fingerprints = {k:set() for k in FP}
    observed_rows = set()
    status = Counter()
    option_slots = 0
    for r in rows:
        dom, idx = r['domain'], r['row_index_zero_based']
        need(type(idx) is int and 0 <= idx < DOMAINS[dom] and (dom,idx) not in observed_rows, 'Row index coverage')
        observed_rows.add((dom,idx)); status[r['status']] += 1
        ns = r['native_question_count']; qs = r['structurally_four_choice_indices']
        need(type(ns) is int and ns >= 0 and isinstance(qs,list) and
             all(type(i) is int and 0 <= i < ns for i in qs) and qs == sorted(set(qs)), 'Invalid structural question indices')
        slots = r['option_string_slots_materialized']
        need(type(slots) is int and slots >= 4*len(qs), 'Choice slot count')
        option_slots += slots
        if r['status'] != 'eligible_structural_component':
            need(not any(k in r for k in FP) and 'component_sha256' not in r, 'Excluded fingerprint inconsistency')
            continue
        need(r['image_count'] == 1 and bool(qs) and r['prior_overlap_keys'] == [], 'Ineligible image')
        cid = r['component_sha256']
        need(cid == sha(enc([[dom,idx]])) and cid not in by_id, 'Singleton component ID mismatch')
        for k in FP:
            h = r[k]
            need(hexhash(h) and h not in fingerprints[k], 'Fingerprint collision or bad hash: '+k)
            fingerprints[k].add(h)
        need(all(posint(r[k]) for k in FP_NUM), 'Invalid image dimensions/bytes')
        by_id[cid] = r
    need(status == EXPECTED and len(by_id) == 573 and option_slots == 31303, 'Pinned audit counts mismatch')
    need(Counter(r['domain'] for r in by_id.values()) == ELIGIBLE, 'Eligible domain counts')
    need(sum(len(r['structurally_four_choice_indices']) for r in by_id.values()) == 6013, 'Eligible question count')
    need(len(components) == len(by_id), 'Image component count')
    used = set()
    for g in components:
        cid = g['component_sha256']
        need(cid in by_id and cid not in used and g['row_count'] == 1 and
             g['status'] == 'eligible_structural_component' and g['domains'] == [by_id[cid]['domain']], 'Image component join')
        used.add(cid)
    need(used == set(by_id), 'Incomplete image components')
    for k,v in {'source_rows':657, 'eligible_structural_image_components':573,
                'within_source_exact_image_components':573, 'eligible_structural_questions':6013,
                'duplicate_candidate_components':0, 'prior_overlap_components':0, 'cross_domain_components':0,
                'logical_option_slots_materialized':31303, 'row_dispositions':EXPECTED,
                'structural_capacity_verified':True, 'prior_hash_component_overlap_checked':True,
                'no_row_or_question_selected_yet':True, 'exact_nested_projection_verified':True,
                'question_and_answer_columns_projected':False, 'question_text_values_decoded':0,
                'answer_key_values_decoded':0, 'option_text_semantically_examined':False,
                'model_calls':0, 'new_sketch_writes':0}.items():
        need(summary.get(k) == v, 'Audit summary mismatch: '+k)
    for dom, count in DOMAINS.items():
        subset = [r for r in rows if r['domain'] == dom]
        ds = summary['by_domain'][dom]
        need(ds['rows'] == count and ds['row_dispositions'] == dict(Counter(r['status'] for r in subset))
             and ds['question_slots'] == sum(r['native_question_count'] for r in subset)
             and ds['structurally_four_choice_questions'] == sum(len(r['structurally_four_choice_indices']) for r in subset)
             and ds['option_slots_materialized'] == sum(r['option_string_slots_materialized'] for r in subset), 'Domain audit mismatch: '+dom)
    return by_id


def select(by_id):
    q = quotas(Counter(r['domain'] for r in by_id.values()), N)
    chosen = []
    for dom in sorted(q):
        pool = [r for r in by_id.values() if r['domain'] == dom]
        pool.sort(key=lambda r: (sha(enc(['captionqa-step48c3-v1', SEED, 'component-rank', dom, r['component_sha256']])), r['component_sha256']))
        for r in pool[:q[dom]]:
            cid = r['component_sha256']
            indices = r['structurally_four_choice_indices']
            i = indices[uniform_index(len(indices), SEED, 'native-question-index', cid)]
            chosen.append(dict(domain=dom, component_sha256=cid, row_index_zero_based=r['row_index_zero_based'],
                question_index_zero_based=i, native_question_count=r['native_question_count'],
                structural_four_choice_count=len(indices), image_count=1,
                **{k:r[k] for k in FP+FP_NUM}))
    chosen.sort(key=lambda r: (r['domain'],r['component_sha256']))
    for i,x in enumerate(chosen,1):
        x['panel_id'] = f'P{i:03d}'
    need(len(chosen) == N and len({x['M_sha256'] for x in chosen}) == N, 'Selection count/collision')
    return chosen, q


def protocol(d):
    return dict(
      status='method_and_selection_frozen_before_native_QA_and_writes',
      scope='CaptionQA native single-image known-target option-set intervention; not long-term dialogue, retrieval, official CaptionQA evaluation or clean training-exposure certification.',
      local_noncommercial_only=True, no_payload_or_derived_QA_export=True,
      selection=dict(locked_components=N, minimum_complete_semantically_verified_pairs=MIN, component_seed=SEED,
        allocation='Hamilton proportional quotas by domain; SHA256 seeded rank without replacement, deterministic tie by component hash.',
        question='Exactly one uniformly selected structural 4-choice index per locked singleton image using SHA256 rejection sampling. No semantic, note, key, route or outcome selection.',
        attrition='No replacement, no second question per rejected image, no sample extension, exclude whole image pair with frozen reason. Preserve all 100 dispositions.'),
      writer=dict(model=d.MODEL, prompt=d.WRITER_PROMPT, utf8_note_cap=512, header=d.NOTE_HEADER,
        input='One exact pinned M JPEG only. No QA text, choices, key or other image. All 100 writer targets fixed before any selected QA semantic binding. One attempt per target; no retry or repair. Missing notes retained with fixed fallback.',
        completion_required_before_semantic_binding=True),
      question_adapter=dict(native_binding='Use the exact selected native question, choices and answer. native_key() requires nonempty question, four distinct nonblank option strings under NFKC/casefold/whitespace normalization, and unique exact stripped answer-text match. No guesses from answer letters or fuzzy matching.',
        distractor_seed=DISTRACTOR_SEED, position_seed=POSITION_SEED,
        distractor='Choose one of the three native incorrect indices uniformly by option_indices(); never select by lexical support, model performance or difficulty.',
        position='Independent seeded uniform permutations of each version, not forced exact position balance. Keep paired correct text fixed and preserve all native option text verbatim. Report realized position counts.',
        verification='Before endpoint inference, locally verify original image, question and four options for visual answerability, unique semantic key, substantive incorrect distractors (no abstention/cannot-answer option) and retained 2-choice pair. Reviewer first independently identifies answer from image without note, author key, routes or endpoints; compare native key after verdict sealed. Unverifiable/ambiguous/neither/key conflict exclude whole pair. No rewrite, replacement or export. Separate authorization for any local model-assisted verifier; not human gold. If semantic review cannot be completed or fewer than minimum complete pairs, stop before endpoint inference.'),
      model=d.MODEL,
      support=dict(code='Exact pinned Step47D support with pinned Step44B tokens. Same rule for k=2,4. All distinctive sets nonempty; exactly one fully supported; all other distinctive sets zero hits. Return only route flag, no supported answer identity. No key or question-dependent feature.',
        parent_binary_equivalence=True, permutation_invariance=True),
      endpoints=dict(fixed_background='The question refers to one specified historical image I0. No other history is supplied.',
        task='Answer the visual multiple-choice question using only the available evidence. Return exactly one displayed option letter, or UNKNOWN if the available evidence is insufficient. Do not include an explanation.',
        D='Background and exact native question with displayed options only.', S='D plus one frozen stored note for I0.', M='D plus exact target M JPEG for I0; no note.',
        renderer='Same format and renderer across arms within k. Fixed label scheme A/B for 2, A/B/C/D for 4. No change other than displayed option set/order across formats and specified image/note representation across arms.',
        cap_bytes=d.MEMORY_CAP, cap_scope='256 KiB logical evidence bytes (canonical fixed background plus exact serialized note block or decoded M JPEG). Charge full canonical UTF8 serialized request body separately.',
        fallback='D must fit. BASE=S if note exists and fits else D. Direct=M if fits else BASE. If both S and M feasible: candidate uses S iff exclusive support else M. Otherwise candidate equals direct and comparator holds route fixed. Missing S aliases D. M infeasible has no M endpoint. Same media/note feasibility across both formats by construction. Report fixed-query counts; never choose based on observed scores.',
        scoring='Exact stripped displayed single letter vs isolated key; exact UNKNOWN incorrect; malformed or operational missing [0,1]. Identical physical request within image/format cancels unknown in contrasts; no retry or judge calls for endpoint scoring.',
        private_isolation='Private source key and option join sealed apart from display request and gate. Any changes to renderer, option labels or answer parser before actual lock require documenting and checking consistency with this protocol, not changing hypothesis.'),
      analysis=dict(primary='H = G_2 - G_4, where G_k = mean[(r_i-p_i)*(s_i-m_i)] for movable images and zero for fixed routes; equal weight per complete verified image, each image supplies 2 and 4 format paired endpoints.',
        null='For each k, draw independent uniform S subsets among movable images separately per domain, exact candidate S count, fixed routes unchanged. Accept only if total logical serialized query-body bytes <= corresponding candidate. p_i = accepted S frequency. Freeze draw seeds, route decisions, exact bodies, accept masks or sufficient deterministic replay data and p_i before endpoint outcomes. Require a nondegenerate conditional assignment distribution in both formats (some movable image has different route across accepted draws).',
        null_seeds=NULL_SEEDS, null_draws_per_format=NULL_DRAWS, min_accepted_per_format=MIN_ACCEPTED,
        rng='NumPy Generator(PCG64), pinned runtime version recorded; independently uniform within-domain subset draws, domains sorted lexicographically, images sorted panel_id. Draw exactly fixed number; no adaptive extension.',
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap='PCG64 resample complete verified images with replacement, same indices for both k. Hold pre-outcome conditional marginal p_i fixed (conditional-design estimand). Form image-level paired identification bounds over uncertain score variables, respecting shared endpoint cancellation; percentile 2.5% of lower and 97.5% of upper bootstrap means. Approximate outer interval for the selected panel, not a guaranteed finite-sample or population interval.',
        mc_alpha=MC_ALPHA, mc_allowance='For each k use e_k=sqrt(log(4*N/alpha)/(2*accepted_k)), N=100 locked images, alpha=0.01. Union bound over at most 2*N marginal conditional Bernoulli probabilities, two-sided Hoeffding for independent accepted draws. Subtract e_2+e_4 from primary lower endpoint (add to upper for reporting); covers probability approximation under specified sampling assumptions, not dataset/population uncertainty.',
        criterion='At least 80 complete verified pairs and 10000 accepted draws per k; both conditional distributions nondegenerate; lower outer paired component-bootstrap H endpoint minus frozen e_2+e_4 > 0. Otherwise no declared positive primary mechanism evidence. No substitute primary, no post-outcome method tuning or new sample.',
        missing='For all 100 locked images, absent/excluded image H contribution in [-2,2], and G_k in [-1,1]; report worst/best identification ranges, attrition counts/domain. No imputed cost. Complete-pair operational unknowns remain bounds.',
        mandatory_secondary=['Per-format S/M/D correctness and abstention; endpoint interaction mean(s2-m2)-mean(s4-m4) on images feasible in all four S/M endpoints, with feasibility denominator; D shortcut control (no filtering).',
          'Both direction route flips and no flip; joint table with paired change in endpoint utility sign, unknown separate. Separate fixed routes from voluntary selections.',
          'G_k, candidate vs direct M/BASE accuracy, conditional null expectation, candidate and comparator serialized request bytes, writer cost charged once per image, actual attempts, cold/warm reuse accounting, telemetry and missingness. No all-cost or noninferiority claim.'],
        interpretation='Changes involve option content, order, guessing probability and genuine S/M difficulty; not pure cardinality causation. Prior YANAMI and MemEye outcomes never enter primary. No broader claim of general routing novelty.'),
      verification_budget=dict(writer_attempts_upper=N, endpoint_attempts_upper=6*N,
        local_writer_plus_endpoint_attempts_upper=7*N,
        verifier_calls_excluded='No model verification authorized. If needed, independently authorize exact local verification cap before use and disclose separate cost.'),
      source_notes=dict(step48b_report_sha256=B_REPORT_SHA, prior_design_sha256='8e69dc0e7b50b16991d3196a88092135ca6906fc8ff6d2a8876ad0a9cff4b5f8'),
      **FLAGS)


def lock(root, pin, authorized, confirm):
    need(confirm and authorized == N, 'Authorize exactly 100 structural components and confirm local noncommercial research')
    need(pin == AUDIT_PIN and os.environ.get('HF_HUB_OFFLINE') == '1', 'Audit pin or offline guard not met')
    c2 = module(root/C2, C2_SHA, '_captionqa_c2_panel')
    m, files = c2.source(root)
    m.empty_out(root/OUT)
    raw = m.read_seal(root/c2.OUT, pin, AUDIT_MEMBERS)
    intake = m.read_seal(root/c2.FOOTER, INTAKE_PIN, INTAKE_MEMBERS)
    summary = json.loads(raw['summary.json'])
    si = json.loads(intake['summary.json'])
    cache = json.loads(intake['cached_payloads_private.json'])
    need(summary['status'] == 'step48c2_captionqa_structure_media_audit_complete_no_inference' and
         summary['script_sha256'] == si['script_sha256'] == C2_SHA and
         summary['source_revision'] == si['source_revision'] == c2.REV and
         summary['source_manifest_sha256'] == si['source_manifest_sha256'] == c2.SOURCE_PIN == PINS['source'] and
         summary['documentation_manifest_sha256'] == si['documentation_manifest_sha256'] == c2.DOC_PIN == PINS['documentation'] and
         summary['intake_manifest_sha256'] == INTAKE_PIN and si['source_rows'] == 657 and
         si['footer_schema_projection_compatible'] and si['noncommercial_local_research_confirmed'] and
         set(cache) == set(DOMAINS), 'Source/intake lineage mismatch')
    for k in DOMAINS:
        v = cache[k]
        need(v['source_path'] == files[k]['path'] and v['size_bytes'] == files[k]['size_bytes'] and
             v['sha256'] == files[k]['lfs_sha256'] and Path(v['cache_path']).is_absolute(), 'Cached payload metadata mismatch')
    # No cached payload opening or Arrow import in this stage.
    byid = validate(json.loads(raw['structural_rows_private.json']), json.loads(raw['image_components_private.json']), summary)
    selected, q = select(byid)
    d = module(root/c2.PREV,c2.PREV_SHA,'_captionqa_protocol_parent')
    for p,h in ((d.RULE,d.RULE_PIN),(d.RENDER,d.RENDER_PIN),(d.WRITER,d.WRITER_PIN)):
        read_checked(root/p,h)
    proto = protocol(d)
    s = dict(status='step48c3_captionqa_paired_panel_locked_writer_pending', script_sha256=own(),
        source_revision=c2.REV, manifest_pins=PINS, intake_script_sha256=C2_SHA,
        source_scripts={str(p):h for p,h in ((d.RULE,d.RULE_PIN),(d.RENDER,d.RENDER_PIN),(d.WRITER,d.WRITER_PIN),(c2.PREV,c2.PREV_SHA))},
        structural_components=573, eligible_structural_questions=6013, locked_components=N,
        selected_native_question_indices=N, remaining_unselected_components=573-N,
        available_by_domain=ELIGIBLE, selected_by_domain=q, minimum_complete_verified_pairs=MIN,
        selected_unique_M_hashes=N, selected_M_bytes=sum(x['M_bytes'] for x in selected),
        selected_M_over_memory_cap=sum(x['M_bytes']>d.MEMORY_CAP for x in selected),
        selection_sha256=sha(enc(selected)), protocol_sha256=sha(enc(proto)),
        model_identity=d.MODEL, maximum_future_sketch_write_attempts=N,
        maximum_future_endpoint_attempts=6*N, maximum_future_writer_plus_endpoint_attempts=7*N,
        selection_seed=SEED, distractor_seed=DISTRACTOR_SEED, position_seed=POSITION_SEED,
        conditional_draws_per_format=NULL_DRAWS, conditional_null_seeds=NULL_SEEDS,
        minimum_accepted_per_format=MIN_ACCEPTED, bootstrap_draws=BOOTSTRAP_DRAWS,
        primary='G2_minus_G4_positive_after_paired_outer_interval_and_MC_allowance',
        new_split_locked=True, method_frozen_for_new_test=True, semantic_capacity_verified=False,
        local_verification_required=True, writer_must_complete_before_QA_binding=True,
        no_replacement=True, declared_prior_overlap_scope=summary['exact_overlap_scope'],
        selected_payloads_reverified=False, eligible_pool_hashes_already_verified_by_parent=True,
        expected_pillow_version=summary['pillow_version'], expected_pyarrow_version=summary['pyarrow_version'],
        **FLAGS)
    h = m.seal(root/OUT, {'summary.json':enc(s),'selection_private.json':enc(selected),'protocol.json':enc(proto)})
    return dict(s, design_manifest_sha256=h)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected guard rejection')


def selftest():
    # Synthetic metadata structurally matching pinned aggregate counts; no real images or QA.
    rows=[]; components=[]
    remaining=6013-573*10
    per_domain={}
    for dom,num in DOMAINS.items():
        for idx in range(num):
            ok=idx<ELIGIBLE[dom]
            c=10+(1 if remaining>0 else 0) if ok else 0
            if ok and remaining>0: remaining-=1
            row=dict(domain=dom,row_index_zero_based=idx,native_question_count=c,
                structurally_four_choice_indices=list(range(c)),option_string_slots_materialized=4*c,
                image_count=1 if dom!='embodiedai' or ok else 2,
                status='eligible_structural_component' if ok else ('not_single_image' if dom=='embodiedai' else 'decode_or_render_failed'))
            if ok:
                cid=sha(enc([[dom,idx]]))
                row.update(component_sha256=cid,prior_overlap_keys=[],**{k:sha(enc([k,dom,idx])) for k in FP},
                    bytes=20000,width=400,height=300,M_bytes=10000)
                components.append(dict(component_sha256=cid,status=row['status'],row_count=1,domains=[dom]))
            rows.append(row)
    rows[0]['option_string_slots_materialized'] += 31303-sum(r['option_string_slots_materialized'] for r in rows)
    for dom in DOMAINS:
        sub=[r for r in rows if r['domain']==dom]
        per_domain[dom]=dict(rows=len(sub),row_dispositions=dict(Counter(r['status'] for r in sub)),
            question_slots=sum(r['native_question_count'] for r in sub),
            structurally_four_choice_questions=sum(len(r['structurally_four_choice_indices']) for r in sub),
            option_slots_materialized=sum(r['option_string_slots_materialized'] for r in sub))
    summary=dict(source_rows=657,eligible_structural_image_components=573,within_source_exact_image_components=573,
        eligible_structural_questions=6013,duplicate_candidate_components=0,prior_overlap_components=0,cross_domain_components=0,
        logical_option_slots_materialized=31303,row_dispositions=EXPECTED,structural_capacity_verified=True,
        prior_hash_component_overlap_checked=True,no_row_or_question_selected_yet=True,exact_nested_projection_verified=True,
        question_and_answer_columns_projected=False,question_text_values_decoded=0,answer_key_values_decoded=0,
        option_text_semantically_examined=False,model_calls=0,new_sketch_writes=0,by_domain=per_domain)
    by=validate(rows,components,summary); a,q=select(by)
    need(q=={'natural':20,'document':31,'ecommerce':21,'embodiedai':28},'Hamilton allocations')
    need(select(validate(list(reversed(rows)),list(reversed(components)),summary))[0]==a,'Order invariance')
    need(all(x['question_index_zero_based'] in by[x['component_sha256']]['structurally_four_choice_indices'] for x in a),'Question index selection')
    old=rows[1]['M_sha256']; rows[1]['M_sha256']=rows[0]['M_sha256']
    reject(lambda:validate(rows,components,summary)); rows[1]['M_sha256']=old
    rows[1]['prior_overlap_keys']=['raw'];reject(lambda:validate(rows,components,summary));rows[1]['prior_overlap_keys']=[]
    rows[1]['structurally_four_choice_indices'].append(1000);reject(lambda:validate(rows,components,summary));rows[1]['structurally_four_choice_indices'].pop()
    reject(lambda:validate(rows,components[:-1],summary))
    for x in a:
        for k in range(4):
            p=option_indices(x['component_sha256'],x['question_index_zero_based'],k)
            need(set(p['4'])==set(range(4)) and len(set(p['2']))==2 and k in p['2'] and p['distractor_native_index']!=k and p['distractor_native_index'] in p['2'],'Nested pair/distractor')
            need(option_indices(x['component_sha256'],x['question_index_zero_based'],k)==p,'Reproducibility')
    need(native_key('color?', ['Red','Green','Yellow','Blue'],' Red ')==0,'Exact key adapter')
    reject(lambda:native_key('color?',['Red',' red ','Yellow','Blue'],'Red'))
    reject(lambda:native_key('color?',['Red','Green','Yellow','Blue'],'A'))
    reject(lambda:native_key(' ',['Red','Green','Yellow','Blue'],'Red'))
    # Read actual pinned previous source scripts for helper/constant compatibility, using sibling files in distribution workspace or local repo.
    here=Path(__file__).resolve().parent
    c2=module(here/C2.name,C2_SHA,'_captionqa_c2_selftest')
    m=module(here/c2.SCOUT.name,c2.SCOUT_SHA,'_captionqa_c1_selftest')
    d=module(here/c2.PREV.name,c2.PREV_SHA,'_captionqa_d_selftest')
    pr=protocol(d)
    need(pr['writer']['prompt']==d.WRITER_PROMPT and pr['endpoints']['cap_bytes']==262144 and pr['analysis']['null_draws_per_format']==100000,'Frozen protocol constants')
    with TemporaryDirectory() as td:
        out=Path(td)/'test'
        members={'selection_private.json':enc(a),'protocol.json':enc(pr)}
        pin=m.seal(out,members)
        need(m.read_seal(out,pin,set(members))==members,'Seal/replay')
        reject(lambda:m.seal(out,members))
        (out/'protocol.json').write_bytes(b'tamper')
        reject(lambda:m.read_seal(out,pin,set(members)))
    return dict(status='step48c3_captionqa_panel_lock_self_test_passed',synthetic_source_rows=657,
        synthetic_eligible_components=573,synthetic_selected_components=N,selected_by_domain=q,
        deterministic_order_invariant=True,exact_singleton_component_join=True,collision_and_prior_overlap_guard=True,
        structural_question_index_guard=True,private_nested_option_construction=True,
        unique_exact_native_key_adapter=True,actual_pinned_dependencies=True,manifest_tamper_and_overwrite_guard=True,
        **FLAGS)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action', required=True)
    sub.add_parser('self-test')
    p=sub.add_parser('lock')
    p.add_argument('--audit-manifest',required=True)
    p.add_argument('--authorize-selection-components',type=int,required=True)
    p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=ap.parse_args()
    if a.action=='self-test': r=selftest()
    else: r=lock(Path.cwd(),a.audit_manifest,a.authorize_selection_components,a.confirm_local_noncommercial_research)
    print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
