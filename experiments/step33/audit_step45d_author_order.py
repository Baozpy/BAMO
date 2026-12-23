#!/usr/bin/env python3
"""Step45D.2 positional-misbinding diagnostic (post hoc; no repair).
Check one mechanistic hypothesis: positional consumption of ZIP images in
member order vs the packet's declared item order. No semantic review or remap.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

AUDIT_REL='experiments/step33/audit_step45d_verification_attrition.py'
AUDIT_SCRIPT='b0d925f325c5ea04e3cff6df4261f79e120a42c868a8abf243e1b63d7e08837e'
AUDIT_PIN='14900729a075726d322386be06dff6f1f759e3efb1b0f084f846041da92b1a0f'
OUT=Path('results/step33/yanami_step45d_author_order_audit_v1')
EXPECTED_PASS={'A01':25,'A02':25,'A03':25,'A04':25,'A05':25,'A06':25,
               'B01':1,'B02':25,'B03':24,'B04':1,'B05':1,'B06':25}


def need(c,why):
    if not c:raise ValueError(why)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def own():return sha(Path(__file__).read_bytes())


def load(root):
    p=root/AUDIT_REL
    need(p.is_file() and not p.is_symlink(),'Missing pinned attrition script')
    raw=p.read_bytes();need(sha(raw)==AUDIT_SCRIPT,'Attrition script SHA mismatch')
    ns=dict(__name__='pinned_attrition_order_dependency',__file__=str(p))
    exec(compile(raw,str(p),'exec'),ns)
    return SimpleNamespace(**ns)


def get_orders(a,archive,submitted,ref):
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        packet=a.strict_json(z.read('review_packet.json'))
        template=a.strict_json(z.read('submission_template.json'))
        po=[x['id'] for x in packet['items']]
        reverse={x['image']:x['id'] for x in packet['items']}
        zo=[reverse[n] for n in z.namelist() if n in reverse]
        image_names=[n for n in z.namelist() if n in reverse]
        need(z.testzip() is None and len(po)==len(zo)==len(reverse)==len(ref['bindings']), 'Packet coverage')
        need([x['id'] for x in template['items']]==po, 'Template order mismatch')
        need(sha(z.read('review_packet.json'))==ref['packet_sha256'], 'Packet hash')
        for name,rid in reverse.items():
            need(sha(z.read(name))==ref['bindings'][rid]['M_sha256'],'Exact image identity')
    so=[x['id'] for x in submitted['items']]
    need(len(so)==len(po)==len(set(po))==len(set(zo))==len(set(so)) and set(po)==set(zo)==set(so)==set(ref['bindings']), 'All orderings unique and complete')
    need(image_names==sorted(image_names),'Expected original ZIP member sort not reproduced')
    return po,zo,so


def compare(packet,zip_order,submission,outcomes):
    n=len(packet);need(n and all(len(x)==n and len(set(x))==n and set(x)==set(packet) for x in (packet,zip_order,submission)),'Distinct permutations required')
    need(set(outcomes)==set(packet),'Outcome coverage')
    pairs=dict(zip(packet,zip_order)) # Hypothesis fixed before calculation; no permutation search.
    # Identity-only structural prediction. A fixed point need not pass a review,
    # and a displaced question can coincidentally still be answerable.
    fixed={r for r,v in pairs.items() if r==v}
    passed={r for r,o in outcomes.items() if o=='pass'}
    reviewed={r for r,o in outcomes.items() if o!='author_abstain'}
    tab={'fixed':dict(Counter(outcomes[r] for r in sorted(fixed))),
         'displaced':dict(Counter(outcomes[r] for r in packet if r not in fixed))}
    s=dict(planned=n,passes=len(passed),packet_order_equals_zip_order=packet==zip_order,
        submission_order_equals_packet_order=submission==packet,
        submission_order_equals_zip_order=submission==zip_order,
        fixed_points=len(fixed),displaced_positions=n-len(fixed),
        fixed_point_and_pass=len(fixed&passed),fixed_point_and_not_pass=len(fixed-passed),
        displaced_and_pass=len(passed-fixed),displaced_and_not_pass=n-len(fixed|passed),
        reviewed_fixed_points=len(fixed&reviewed),pass_set_equals_fixed_point_set=passed==fixed,
        reviewed_pass_set_equals_reviewed_fixed_point_set=passed==fixed&reviewed,
        outcome_by_hypothesized_alignment=tab)
    return s,pairs


def audit(root,pin):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    need(pin==AUDIT_PIN,'Exact attrition audit manifest required')
    prev=load(root);d=prev.dependency(root);a,rules=d.deps(root)
    ad=a.read_stage(root/prev.OUT,pin);ar=a.strict_json(ad['summary.json'])
    need(ar['status']=='step45d_attrition_audit_complete_primary_gate_failed' and ar['source_decision_manifest_sha256']==prev.DECISION_PIN
         and ar['original_packet_and_decision_byte_replay'] is True and ar['complete_pairs']==77
         and ar['primary_sample_count_gate_met'] is False,'Audit identity or gate differs')
    author_data,refs=a.open_author(root,d.AUTHOR_PIN)
    authored=a.read_stage(root/a.SUBMITTED,d.SUBMISSION_PIN)
    # Only structural order, ID and outcome metadata. Existing authored values
    # are decoded by strict JSON but not inspected/used as semantic evidence.
    decision=a.read_stage(root/d.DECISION,prev.DECISION_PIN)
    pairs=a.strict_json(decision['pairs_private.json'])
    outcomes={b:{} for b in a.BATCHES}
    for ep,p in pairs.items():
        for role,item in p['items'].items():
            batch=item['author_batch'];rid=item['author_id'];b=refs[batch]['bindings'][rid]
            need(b['episode']==ep and b['role']==role and b['M_sha256']==item['M_sha256'] and rid not in outcomes[batch],'Decision/author identity')
            outcomes[batch][rid]=item['review']['outcome']
    result={};private={}
    for batch in a.BATCHES:
        raw=authored[a.submission_name(batch)]
        need(sha(raw)==d.AUTHOR_SHA[batch],'Pinned author submission')
        submitted=a.strict_json(raw);a.validate(submitted,refs[batch])
        po,zo,so=get_orders(a,author_data[a.archive_name(batch)],submitted,refs[batch])
        s,mapping=compare(po,zo,so,outcomes[batch])
        need(s['passes']==EXPECTED_PASS[batch] and dict(Counter(outcomes[batch].values()))==ar['by_author_batch'][batch], 'Outcome disagreement')
        result[batch]=s
        private[batch]={'packet_order':po,'zip_image_member_order':zo,'submission_order':so,
            'hypothesized_image_id_by_authored_question_id':mapping}
    report=dict(status='step45d_author_order_diagnostic_complete',
        source_attrition_manifest_sha256=pin,source_decision_manifest_sha256=prev.DECISION_PIN,
        source_author_manifest_sha256=d.AUTHOR_PIN,source_author_submission_manifest_sha256=d.SUBMISSION_PIN,
        script_sha256=own(),hypothesis='At position i, model may have inspected the i-th ZIP image but assigned question to the i-th declared packet ID. Only this direction is tested.',
        batches=result,primary_minimum_complete_pairs=135,primary_sample_count_gate_met=False,
        prospective_primary_blocked=True,primary_evaluated=False,primary_positive_evidence=False,
        alternative_mapping_exploratory_only=True,semantic_misbinding_certified=False,
        exact_original_image_hashes_verified=300,author_items_metadata_decoded=300,
        model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,source_qa_values_read=0,
        test_qa_read=0,sketch_values_decoded=0,endpoint_outcomes_read=0,labels_changed=False,
        questions_reassigned=0,original_results_changed=False,inference_authorized=False,
        evaluation_authorized=False,independent_human_gold=False,
        limitations=['Hypothesis selected after attrition was observed; no confirmatory p-value.',
          'Exact binding of files does not prove external image consumption order.',
          'Fixed-point overlap is not semantic verification. No prospective label correction or sample gate override.',
          'All batches included. Submission order reported for transparency, not used to search alternative permutations.'])
    outpin=a.seal(root/OUT,{'summary.json':a.enc(report),'order_hypothesis_private.json':a.enc(private)})
    return dict(report,audit_manifest_sha256=outpin)


def self_test():
    p=['d','b','a','c'];z=sorted(p)
    outcomes={'d':'unverifiable','b':'pass','a':'neither','c':'unverifiable'}
    s,m=compare(p,z,p,outcomes)
    need(m=={'d':'a','b':'b','a':'c','c':'d'} and s['fixed_points']==1 and s['pass_set_equals_fixed_point_set'] and s['displaced_and_not_pass']==3,'Exact order-shift fixture')
    t,_=compare(p,z,z,{x:'pass' for x in p})
    need(t['passes']==4 and t['displaced_and_pass']==3 and t['submission_order_equals_zip_order'] and not t['pass_set_equals_fixed_point_set'],'Correctly bound author fixture')
    u,_=compare(p,z,p,{**outcomes,'b':'author_abstain'})
    need(u['reviewed_pass_set_equals_reviewed_fixed_point_set'] and not u['pass_set_equals_fixed_point_set'],'Preserve abstention')
    try:compare(p,['a','b','c','c'],p,outcomes)
    except ValueError:pass
    else:raise AssertionError('Duplicate identity accepted')
    # Validate real ZIP member and packet order extraction with synthetic images.
    def sj(x):return json.loads(x)
    a=SimpleNamespace(strict_json=sj)
    images={f'images/{x}.jpg':f'fake-{x}'.encode() for x in p}
    raw=json.dumps({'items':[{'id':x,'image':f'images/{x}.jpg'} for x in p]}).encode()
    template=json.dumps({'items':[{'id':x} for x in p]}).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as f:
        for name,data in sorted({**images,'review_packet.json':raw,'submission_template.json':template}.items()):f.writestr(name,data)
    ref={'packet_sha256':sha(raw),'bindings':{x:{'M_sha256':sha(images[f'images/{x}.jpg'])} for x in p}}
    need(get_orders(a,buf.getvalue(),{'items':[{'id':x} for x in p]},ref)==(p,z,p),'ZIP order extraction fixture')
    return dict(status='step45d_author_order_self_test_passed',synthetic_items=4,exact_fixed_point_test=True,
        valid_author_control=True,abstention_preserved=True,duplicate_identity_rejected=True,zip_order_replay=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('self-test','audit'));p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--attrition-manifest');x=p.parse_args()
    print(json.dumps(self_test() if x.action=='self-test' else audit(x.root.resolve(),x.attrition_manifest),indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
