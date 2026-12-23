#!/usr/bin/env python3
"""Read-only failure diagnosis of the sealed Step45D sample-count gate.
Replays author/verification identity, decisions, and distributions. Never changes
an item, performs semantic adjudication, or unlocks inference.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

D_REL = 'experiments/step33/review_step45d_onepass_visual.py'
D_SCRIPT = '39a0363a91a2e1b766b0c6d94541cc60bec52ba6f893b2d0a4a1bcd2416254dd'
REVIEW_PIN = 'ae8f2c0a4227f284f7f31dc1f4cbf2eccd9671bdc5eec2107a6b3facc548f08d'
DECISION_PIN = '5f8e92acbef05a4861103ae69b20230bc60de8983ccc383a66ac1f82f2c10e49'
OUT = Path('results/step33/yanami_step45d_attrition_audit_v1')
EXPECTED = {'pass':227,'unverifiable':55,'neither':16,'disagree':1,'author_abstain':1}
EXPECTED_BY_ROLE = {'A':{'pass':150},'B':{'pass':77,'unverifiable':55,'neither':16,'disagree':1,'author_abstain':1}}


def need(c, why):
    if not c: raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def own():
    return sha(Path(__file__).read_bytes())


def dependency(root):
    p=root/D_REL
    need(p.is_file() and not p.is_symlink(),'Missing pinned Step45D script')
    raw=p.read_bytes()
    need(sha(raw)==D_SCRIPT,'Step45D script differs from sealed source')
    ns=dict(__name__='pinned_attrition_step45d',__file__=str(p))
    exec(compile(raw,str(p),'exec'),ns)
    return SimpleNamespace(**ns)


def norm(s):
    return ' '.join(s.casefold().split())

# Lexical cues only. These can overlap, miss paraphrases and match negations.
# They are not semantic verdicts and cannot be used to alter eligibility.
PATTERNS = {
    'possible_attachment_access_problem': r'\b(?:cannot|can not|could not|unable to|don.t|do not|did not)\s+(?:access|open|load|view|inspect)\b|\b(?:image|attachment|file)\s+(?:is |was |could )?(?:missing|not (?:available|provided|accessible|loaded)|unavailable|failed)\b',
    'possible_content_mismatch': r'\b(?:not depicted|not present|not shown|not visible|not pictured|does not show|doesn.t show|shows no|different (?:scene|object|subject|image)|neither (?:option|choice)|no such)\b',
    'possible_detail_visibility_problem': r'\b(?:too small|blurred|blurry|illegible|unreadable|obscured|cropped|low resolution|not clear|unclear|not legible|cannot read|cannot tell)\b',
}


def cues(reason):
    return [k for k,p in PATTERNS.items() if re.search(p,reason,re.I)]


def analyze(rows,pairs,reviewers,author_families):
    counts=Counter();by_role=defaultdict(Counter);by_batch=defaultdict(Counter)
    role_family=defaultdict(Counter);batch_packet=defaultdict(Counter)
    by_scenario_role=defaultdict(Counter);by_position_role=defaultdict(Counter)
    lexical=defaultdict(Counter);reasons=defaultdict(Counter)
    repeat_questions=defaultdict(Counter);repeat_triplets=defaultdict(Counter)
    repeat_evidence=defaultdict(Counter);failed=defaultdict(list)
    n=sum(p['eligible'] for p in pairs.values())
    need(set(rows)=={(e,r) for e in pairs for r in ('A','B')},'Row coverage')
    for e,p in sorted(pairs.items()):
        need(set(p['items'])=={'A','B'},'Pair coverage')
        for role,item in sorted(p['items'].items()):
            row=rows[e,role];q=row['question'];b=row['binding'];rv=item['review']
            batch=row['author_batch'];family=author_families[batch]
            outcome=rv['outcome'];verifier=rv.get('verifier')
            vf=reviewers[verifier]['declared_family'] if verifier else 'not_reviewed'
            need(item['author_id']==row['author_id'] and item['M_sha256']==b['M_sha256'], 'Author pair binding')
            need(p['scenario']==b['scenario'],'Scenario binding')
            counts[outcome]+=1;by_role[role][outcome]+=1;by_batch[batch][outcome]+=1
            role_family[f'{role}/{family}->{vf}'][outcome]+=1
            batch_packet[f'{batch}/{verifier or "not_reviewed"}'][outcome]+=1
            by_scenario_role[f'{p["scenario"]}/{role}'][outcome]+=1
            by_position_role[f'{role}/{b["correct_position"]}'][outcome]+=1
            if q['status']=='ok':
                repeat_questions[batch][norm(q['question'])]+=1
                repeat_triplets[batch][tuple(norm(q[k]) for k in ('question','correct','foil'))]+=1
                repeat_evidence[batch][norm(q['evidence'])]+=1
            if outcome!='pass':
                reason=rv['reason'];flags=cues(reason) if verifier else []
                for k in flags:lexical[batch][k]+=1
                if not flags:lexical[batch]['no_keyword_hit']+=1
                reasons[batch][norm(reason)]+=1
                failed[batch].append(dict(episode=e,role=role,scenario=p['scenario'],author_batch=batch,
                    author_id=row['author_id'],author_family=family,verifier=verifier,verifier_family=vf,
                    verifier_id=rv.get('id'),M_sha256=b['M_sha256'],author_question=q['question'],
                    author_correct=q['correct'],author_foil=q['foil'],author_evidence=q['evidence'],
                    outcome=outcome,verifier_choice=rv.get('choice'),verifier_reason=reason,
                    lexical_cues=flags))
    def repeats(c):
        return {'distinct_values':len(c),'items_in_repeated_values':sum(v for v in c.values() if v>1),
                'maximum_occurrences':max(c.values(),default=0)}
    def flat(d):return {k:dict(v) for k,v in sorted(d.items())}
    # Deterministically sample two rejected items per author batch, independent
    # of the wording or outcome subtype. Reasons only, no answer keys exported.
    examples={batch:[dict(episode=x['episode'],outcome=x['outcome'],verifier=x['verifier'],
                            reason=x['verifier_reason']) for x in sorted(xs,key=lambda x:sha(x['author_id'].encode()))[:2]]
              for batch,xs in sorted(failed.items())}
    return dict(complete_pairs=n,excluded_pairs=len(pairs)-n,item_counts=dict(counts),
        by_role=flat(by_role),by_author_batch=flat(by_batch),by_role_author_verifier_family=flat(role_family),
        by_author_batch_verifier_packet=flat(batch_packet),by_scenario_role=flat(by_scenario_role),
        by_private_answer_position_role=flat(by_position_role),
        rejection_reason_keyword_cues_by_author_batch=flat(lexical),
        repeat_summary_by_author_batch={k:{'question':repeats(repeat_questions[k]),
            'question_correct_foil':repeats(repeat_triplets[k]),'evidence':repeats(repeat_evidence[k]),
            'failed_reason':repeats(reasons[k])} for k in sorted(by_batch)},
        deterministic_rejection_reason_examples=examples), [x for k in sorted(failed) for x in failed[k]]


def audit(root,decision_pin):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    need(decision_pin==DECISION_PIN,'Exact Step45D decision manifest required')
    d=dependency(root);a,rules=d.deps(root)
    saved=a.read_stage(root/d.DECISION,decision_pin)
    original_report=a.strict_json(saved['summary.json'])
    need(original_report['script_sha256']==D_SCRIPT and original_report['review_manifest_sha256']==REVIEW_PIN,
         'Exact locked source identities')
    need(original_report['primary_sample_count_gate_met'] is False and original_report['primary_minimum_complete_pairs']==135
         and original_report['complete_verified_pairs']==77 and original_report['item_counts']==EXPECTED,
         'Unexpected locked decision')
    rows=d.load_sources(root,a,d.SUBMISSION_PIN)
    review_files=a.read_stage(root/d.OUT,REVIEW_PIN)
    rebuilt,refs,_=d.assemble(a,rows,rules)
    need(rebuilt==review_files,'Original author/verifier bindings or packets differ')
    need(set(saved)=={d.vjson(v) for v in d.VS}|{'pairs_private.json','summary.json'},'Decision member coverage')
    pairs,report=d.decide(a,rows,refs,{v:saved[d.vjson(v)] for v in d.VS})
    report.update(author_manifest_sha256=d.AUTHOR_PIN,author_submission_manifest_sha256=d.SUBMISSION_PIN,
        review_manifest_sha256=REVIEW_PIN,design_manifest_sha256=a.DESIGN_PIN,
        write_run_manifest_sha256=a.WRITE_RUN_PIN,script_sha256=D_SCRIPT)
    need(saved['pairs_private.json']==d.enc(pairs) and saved['summary.json']==d.enc(report),'Decision byte replay')
    diag,private=analyze(rows,pairs,report['verifiers'],d.AUTHOR_FAMILY)
    need(diag['by_role']==EXPECTED_BY_ROLE and len(private)==73 and diag['item_counts']==EXPECTED,'Attrition replay')
    result=dict(status='step45d_attrition_audit_complete_primary_gate_failed',
        source_decision_manifest_sha256=decision_pin,source_review_manifest_sha256=REVIEW_PIN,
        source_author_submission_manifest_sha256=d.SUBMISSION_PIN,script_sha256=own(),
        original_packet_and_decision_byte_replay=True,original_M_binding_replayed=True,
        external_model_saw_correct_image_certified=False,semantic_cause_established=False,
        prospective_primary_blocked=True,primary_minimum_complete_pairs=135,
        primary_sample_count_gate_met=False,primary_positive_evidence=False,primary_evaluated=False,
        model_calls=0,network_downloads=0,judge_calls=0,new_sketch_writes=0,
        source_qa_values_read=0,test_qa_read=0,sketch_values_decoded=0,
        old_endpoint_outcomes_read=0,labels_changed=False,original_results_changed=False,
        inference_authorized=False,evaluation_authorized=False,independent_human_gold=False,
        limitations=['All B targets are Gemini authored; author family and role are confounded. No causal model-family comparison.',
            'Keyword cues and repeated phrasing are descriptive, not adjudication; actual visual access is not certified by hash replay.',
            'Failure examples are deterministic diagnostic examples, not a second review. No question or label is replaced.',
            'Private failure records contain author keys; never share with verifiers or route prompts.'],**diag)
    pin=a.seal(root/OUT,{'summary.json':a.enc(result),'failure_rows_private.json':a.enc(private)})
    return dict(result,audit_manifest_sha256=pin)


def self_test():
    rows={};pairs={};families={'A01':'claude','B01':'gemini'}
    for k in range(3):
        e=f'R{k+1:03d}';items={}
        for r in ('A','B'):
            rid=f'{e}-{r}';b=dict(M_sha256=sha(rid.encode()),scenario='fixture',correct_position='A')
            q=dict(status='ok',question='What color?',correct='red',foil='blue',evidence='red object')
            outcome='pass' if r=='A' or k==0 else 'unverifiable'
            rv=dict(outcome=outcome,reason='Cannot access the image.' if k==1 else 'The text is too small.',verifier='V01',id=rid,choice='A' if outcome=='pass' else 'unverifiable')
            rows[e,r]=dict(author_batch=r+'01',author_id=rid,question=q,binding=b)
            items[r]=dict(author_id=rid,M_sha256=b['M_sha256'],review=rv)
        pairs[e]=dict(eligible=k==0,scenario='fixture',items=items)
    diag,private=analyze(rows,pairs,{'V01':{'declared_family':'gpt'}},families)
    need(diag['by_role']=={'A':{'pass':3},'B':{'pass':1,'unverifiable':2}},'Role counts')
    need(diag['complete_pairs']==1 and len(private)==2,'Pair count')
    need(diag['rejection_reason_keyword_cues_by_author_batch']['B01']=={'possible_attachment_access_problem':1,'possible_detail_visibility_problem':1},'Keyword counts')
    need(diag['repeat_summary_by_author_batch']['B01']['question']['items_in_repeated_values']==3,'Repeat counts')
    need(all('author_correct' not in x for xs in diag['deterministic_rejection_reason_examples'].values() for x in xs),'Public key isolation')
    need(analyze(dict(reversed(list(rows.items()))),dict(reversed(list(pairs.items()))),{'V01':{'declared_family':'gpt'}},families)==(diag,private),'Determinism')
    return dict(status='step45d_attrition_audit_self_test_passed',synthetic_components=3,
                role_pair_replay=True,keyword_counts=True,public_answer_key_isolation=True,deterministic=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','audit'));p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--decision-manifest')
    x=p.parse_args();result=self_test() if x.action=='self-test' else audit(x.root.resolve(),x.decision_manifest)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
