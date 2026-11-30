"""BAMO 25C.3: controlled train-only semantic extraction and reliability pilot."""
import argparse
import csv
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import requests
import build_mmdu_semantic_coverage as old
from resume_mmdu_semantic_coverage import recover_quote

base = old.base
PROTOCOL = 'mmdu-reliable-semantics-v1'
CONDITIONS = ('question_only', 'full')
V_LABELS = ('supported', 'partial', 'uncertain', 'contradicted')
W = dict(supported=1., partial=.5, uncertain=0., contradicted=0.)
S = dict(supported=1., partial=.5, unknown=0., contradicted=0.)


def atomic_prompt():
    return ('Inspect only the attached low-resolution image. Extract zero to six distinct directly visible '
            'atomic propositions in English. Each proposition must make ONE independently checkable claim '
            'about an entity, attribute, relation, action, scene, or legible text. Use a referring noun phrase '
            'only to identify the subject; do not bundle separate attributes into one claim. '
            'For example, use "The roof is red." and "The house is beside the road." separately. '
            'Do not infer material, building function, species, exact identity, location, or precise counts '
            'unless unmistakably visible. Describe appearance rather than hidden properties. '
            'Do not repeat equivalent propositions or fill the quota with guesses. Prefer diverse salient claims. '
            'Return fewer or no propositions if uncertain. Each must be at most 22 words. '
            'Return only JSON: {"facts":[{"category":"attribute","fact":"The roof is red."}]}. '
            'Allowed categories: entity, attribute, relation, action, scene, text.')


def strict_prompt(obs, iid, facts, condition):
    return old.coverage_prompt(obs, iid, facts, condition) + (
        '\nApply these additional strict evidence rules: supported requires every asserted detail and the '
        'correct image referent; partial requires an explicitly supported, meaningful weaker proposition. '
        'Topic overlap alone is unknown. Missing attributes, additional colors and unspecified quantities '
        'are NOT contradictions. Contradicted requires explicit incompatible claims about the same object, '
        'attribute and context. Distinguish presupposed statements in questions from requested information; '
        'a question does not establish the requested answer. Do not assume that prior assistant text is '
        'visually correct; this task measures textual recoverability only. Copy a short contiguous verbatim '
        'quotation without ellipses or paraphrase; include enough context to ground the image referent. '
        'If no single passage provides adequate evidence, use a conservative label. Return exactly one '
        'judgment per fact and no extra keys.')


def verification_prompt(facts):
    return ('Inspect only the attached low-resolution image. The proposed facts below may be wrong. '
            'Independently judge each against visible pixels, not general knowledge or prior descriptions. '
            'supported: the entire claim is clearly visible; partial: a meaningful part is visible but '
            'not all details; uncertain: insufficient evidence to confirm or refute; contradicted: visible '
            'evidence clearly conflicts. Do not treat absence of visible detail as contradiction. '
            'For material, precise identity, function, exact counts and tiny patterns, use uncertain unless '
            'clear. Supply a brief English reason grounded in the visible image, at most 25 words. '
            'Return JSON only: {"judgments":[{"fact_id":"f1","label":"supported","reason":"Visible red roof."}]}. '
            'Exactly one judgment per fact. FACTS:\n' + json.dumps(facts, ensure_ascii=False))


def parse_visual(data, facts):
    expected = {f['fact_id'] for f in facts}
    rows = data['judgments']
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError('Wrong visual judgment count')
    out = {}
    for r in rows:
        fid, label, reason = r['fact_id'], r['label'], old.norm(r['reason'])
        if fid not in expected or fid in out or label not in V_LABELS or not reason or len(reason.split()) > 25:
            raise ValueError('Invalid visual judgment')
        out[fid] = dict(fact_id=fid, label=label, reason=reason)
    return [out[f['fact_id']] for f in facts]


def parse_text(data, facts, obs, condition):
    # Preserve strict original validation; repair only uniquely recoverable omissions.
    rows = data['judgments']
    src = old.evidence_source(obs, condition)
    repaired = []
    for row in rows:
        r = dict(row)
        t, role, q = r.get('turn'), r.get('role'), r.get('quote')
        if type(t) is int and isinstance(role, str) and (t, role) in src and isinstance(q, str):
            r['quote'] = recover_quote(q, src[(t, role)])
        repaired.append(r)
    return old.parse_coverage(dict(judgments=repaired), facts, obs, condition)


def weighted(judgments, weights):
    if len(judgments) != len(weights):
        raise ValueError('Weight count mismatch')
    den = sum(weights)
    return sum(w*S[r['label']] for w, r in zip(weights, judgments))/den if den else None


def cached_call(path, prompt, images, validator, session, plan, url):
    sig = dict(prompt_sha256=base.sha(prompt.encode()), image_sha256=[base.sha(x) for x in images])
    if path.exists():
        obj = base.load(path)
        if obj['signature'] != sig or validator(json.loads(obj['attempts'][-1]['raw'])) != obj['parsed']:
            raise ValueError(f'Cache mismatch: {path}')
        return obj, True
    fail = path.with_suffix('.failed.json')
    attempts = []
    for attempt in range(2):
        p = prompt if not attempt else prompt + '\nOutput valid JSON only. Follow all label and evidence constraints. Copy quotations verbatim.'
        cfg = SimpleNamespace(model=plan['model'], seed=plan['seed']+attempt,
                              context=plan['context'], max_tokens=old.MAX_OUTPUT)
        payload = base.request_payload(dict(prompt=p, images=images), cfg)
        payload['format'] = 'json'
        start = time.perf_counter()
        diag = dict(attempt=attempt, seed=cfg.seed, prompt_sha256=base.sha(p.encode()))
        try:
            response = session.post(url.rstrip('/')+'/api/chat', json=payload, timeout=(10,600))
            response.raise_for_status()
            r = response.json()
            diag.update(raw=r['message']['content'], done_reason=r.get('done_reason'),
                        input_tokens=r.get('prompt_eval_count'), output_tokens=r.get('eval_count'))
            if diag['done_reason'] != 'stop':
                raise ValueError('Incomplete structured output')
            a, b = diag['input_tokens'], diag['output_tokens']
            if type(a) is not int or type(b) is not int or a+b >= .9*plan['context']:
                raise ValueError('Missing token diagnostics or near-context limit')
            parsed = validator(json.loads(diag['raw']))
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            diag.update(error=str(exc), seconds=time.perf_counter()-start)
            attempts.append(diag)
            base.write_json(fail, dict(signature=sig, attempts=attempts))
            print(f'  attempt {attempt+1} rejected: {exc}', flush=True)
            continue
        diag['seconds'] = time.perf_counter()-start
        attempts.append(diag)
        obj = dict(signature=sig, parsed=parsed, attempts=attempts)
        base.write_json(path, obj)
        # Keep failed attempt files for traceability; successful cache contains current attempts.
        return obj, False
    raise ValueError(f'Structured output failed: {fail}; previous successful caches preserved')


def load_inputs(args):
    plan = base.load(args.split_plan)
    raw = args.observations.read_bytes()
    if base.sha(raw) != plan['source']['observations.json']:
        raise ValueError('Observation hash mismatch')
    return plan, old.select(plan, json.loads(raw)), base.sha(raw)


def run(args):
    plan, chosen, obs_hash = load_inputs(args)
    count = sum(m['n'] if args.stage == 'full' else 1 for m, _ in chosen)
    print(f'RELIABLE SEMANTICS | TRAIN ONLY | stage={args.stage}', flush=True)
    for m, _ in chosen:
        print(f"episode={m['episode_id']} images={m['n'] if args.stage=='full' else 1}/{m['n']}", flush=True)
    print(f'Images={count}; <= {6*count} logical requests; <= {12*count} attempts per invocation', flush=True)
    if args.plan:
        return
    index = base.index_images(args.images)
    work = []
    for m, obs in chosen:
        reps, meta = base.prepare_images(obs, index)
        if len(meta) != m['n'] or len(m['images']) != m['n']:
            raise ValueError('Image count mismatch')
        for actual, expected, rep in zip(meta, m['images'], reps):
            if actual['image_id'] != expected['image_id'] or actual['sha256'] != expected['sha256'] or actual['representations']['L'] != expected['representations']['L']:
                raise ValueError('Image or L representation mismatch')
            if args.stage == 'full' or actual['image_id'] == 1:
                work.append((m, obs, actual, rep['L']))
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(protocol=PROTOCOL, plan_sha256=base.sha(args.split_plan.read_bytes()), observations_sha256=obs_hash,
                  code_sha256=base.sha(Path(__file__).read_bytes()), dependencies={Path(p).name:base.sha(Path(p).read_bytes()) for p in (old.__file__,base.__file__,__import__('resume_mmdu_semantic_coverage').__file__)},
                  model=plan['model'], model_digest=plan['model_digest'], seed=plan['seed'], context=plan['context'],
                  max_output=old.MAX_OUTPUT, max_facts=old.MAX_FACTS, representation='L',
                  episode_ids=[m['episode_id'] for m,_ in chosen], visual_weights=W, text_weights=S)
    cp = args.output/'config.json'
    if cp.exists():
        if base.load(cp) != config:
            raise ValueError('Immutable configuration mismatch; use a new directory')
    else:
        if any(args.output.iterdir()):
            raise ValueError('Nonempty directory without configuration')
        base.write_json(cp, config)
    details, summaries, timings = [], [], []
    cache_dir = args.output/'cache'
    cache_dir.mkdir(exist_ok=True)
    with requests.Session() as session:
        if base.get_model(session, SimpleNamespace(url=args.url,model=plan['model'])) != plan['model_digest']:
            raise ValueError('Model digest mismatch')
        for j, (m, obs, meta, img) in enumerate(work, 1):
            eid, iid = m['episode_id'], meta['image_id']
            stem = f'episode_{eid}_image_{iid}'
            print(f'{j}/{count} {stem}', flush=True)
            costs = {}
            def call(name,p,imgs,v):
                obj, cached = cached_call(cache_dir/f'{stem}_{name}.json',p,imgs,v,session,plan,args.url)
                attempts = obj['attempts']
                costs[name] = dict(attempts=len(attempts), seconds=sum(a['seconds'] for a in attempts),
                                   input_tokens=sum(a.get('input_tokens') or 0 for a in attempts),
                                   output_tokens=sum(a.get('output_tokens') or 0 for a in attempts))
                timings.append(dict(episode_id=eid,image_id=iid,task=name,cache_reused=cached,**costs[name]))
                print(f'  {name}: cached={cached}, attempts={len(attempts)}', flush=True)
                return obj['parsed']
            facts = call('facts',atomic_prompt(),[img],old.parse_facts)
            visual = call('visual',verification_prompt(facts),[img],lambda d:parse_visual(d,facts)) if facts else []
            text = {}
            for version, builder in [('v2',old.coverage_prompt),('v3',strict_prompt)]:
                for c in CONDITIONS:
                    text[version,c] = call(f'{version}_{c}',builder(obs,iid,facts,c),[],lambda d,c=c:parse_text(d,facts,obs,c)) if facts else []
            weights = [W[r['label']] for r in visual]
            g = sum(weights)/len(facts) if facts else None
            counts = {k:sum(r['label']==k for r in visual) for k in V_LABELS}
            row = dict(episode_id=eid,image_id=iid,n=m['n'],low_bytes=len(img),low_sha256=base.sha(img),fact_count=len(facts),
                       answer_mentions=sum(len(re.findall(rf'(?i)\bimage\s*{iid}\b',r['answer'])) for r in obs['history']),
                       **{f'visual_{k}':v for k,v in counts.items()},visual_mean_weight=g,visual_weight_sum=sum(weights))
            for c in CONDITIONS:
                for version in ('v2','v3'):
                    row[f'{version}_{c}_coverage'] = weighted(text[version,c],[1.]*len(facts))
                cw = weighted(text['v3',c],weights)
                row[f'v4_{c}_coverage'] = cw
                row[f'v4_{c}_reliable_residual'] = g*(1-cw) if cw is not None else None
            for version,tasks in [('v2',['facts','v2_question_only','v2_full']),('v3',['facts','v3_question_only','v3_full']),('v4',['facts','visual','v3_question_only','v3_full'])]:
                for metric in ('attempts','seconds','input_tokens','output_tokens'):
                    row[f'{version}_{metric}'] = sum(costs[t][metric] for t in tasks if t in costs)
                row[f'{version}_logical_calls'] = sum(t in costs for t in tasks)
            summaries.append(row)
            for k,f in enumerate(facts):
                r = dict(episode_id=eid,image_id=iid,**f,visual_label=visual[k]['label'],visual_reason=visual[k]['reason'],visual_weight=weights[k])
                for version in ('v2','v3'):
                    for c in CONDITIONS:
                        r.update({f'{version}_{c}_{key}':value for key,value in text[version,c][k].items() if key!='fact_id'})
                r.update(audit_visual='',audit_v2_question_only='',audit_v2_full='',audit_v3_question_only='',audit_v3_full='',audit_notes='')
                details.append(r)
    # Stage-specific exports prevent a smoke rerun from overwriting full outputs.
    dest = args.output/args.stage
    dest.mkdir(exist_ok=True)
    base.write_csv(dest/'image_features.csv',summaries)
    base.write_csv(dest/'request_costs.csv',timings)
    rp = dest/'facts_review.csv'
    if details:
        if rp.exists():
            with rp.open(newline='',encoding='utf-8') as f:
                previous = list(csv.DictReader(f))
            keys = [k for k in details[0] if not k.startswith('audit_')]
            canon = lambda rows:[tuple('' if r[k] is None else str(r[k]) for k in keys) for r in rows]
            if canon(previous)!=canon(details):
                raise ValueError('Existing review content mismatch')
        else:
            base.write_csv(rp,details)
    else:
        if rp.exists():
            raise ValueError('Unexpected existing review for empty facts')
        rp.write_text('episode_id,image_id,fact_id,category,fact\n',encoding='utf-8')
    base.write_json(dest/'summary.json',dict(stage=args.stage,images=len(summaries),facts=len(details),
        zero_fact_images=sum(r['fact_count']==0 for r in summaries),zero_weight_images=sum(r['visual_weight_sum']==0 for r in summaries),
        logical_calls=len(timings),cached_calls=sum(r['cache_reused'] for r in timings),
        recorded_attempts=sum(r['attempts'] for r in timings),recorded_seconds=sum(r['seconds'] for r in timings),
        caveat='Development only. Same-model verification is not calibrated. Costs include attempts in successful caches, not failed invocations.'))
    print(f'Completed images={len(summaries)} facts={len(details)}; saved {dest}', flush=True)


def self_test():
    facts=old.parse_facts({'facts':[{'category':'attribute','fact':'The roof is red.'}]})
    obs={'history':[{'turn':1,'question':'Image1 has a red roof. Is it old?','answer':'The roof is red.'}]}
    d={'judgments':[{'fact_id':'f1','label':'supported','turn':1,'role':'assistant','quote':'The roof is red.'}]}
    assert weighted(parse_text(d,facts,obs,'full'),[1.])==1.
    assert weighted(parse_text(d,facts,obs,'full'),[0.]) is None
    assert weighted([],[]) is None
    assert 'The roof is red.' not in json.dumps(old.evidence_source(obs,'question_only').get((1,'user'),'')).replace('Image1 has a red roof.','')
    try: parse_text(d,facts,obs,'question_only')
    except ValueError: pass
    else: raise AssertionError('Assistant evidence leaked into question-only')
    v={'judgments':[{'fact_id':'f1','label':'partial','reason':'The roof is visible.'}]}
    assert parse_visual(v,facts)[0]['label']=='partial'
    try: parse_visual({'judgments':[dict(v['judgments'][0],label='unknown')]},facts)
    except ValueError: pass
    else: raise AssertionError('Invalid visual label accepted')
    assert 'The roof is red.' in verification_prompt(facts)
    assert 'Is it old?' not in verification_prompt(facts)
    print('Self-test passed: label validation, history isolation, weighted aggregation and zero-weight handling.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split-plan',type=Path,default=Path('results/mmdu_reward/contextual_bank/split_plan.json'))
    p.add_argument('--observations',type=Path,default=Path('data/mmdu/audit/observations.json'))
    p.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/reliable_semantics'))
    p.add_argument('--url',default='http://127.0.0.1:11434')
    p.add_argument('--stage',choices=('smoke','full'),default='smoke')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test()
    else: run(args)


if __name__=='__main__':
    main()
