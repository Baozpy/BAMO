#!/usr/bin/env python3
"""H8e.1c: locked post-hoc failure attribution. No inference or target access."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import lock_h8_semantic_review as lock
import export_h8_semantic_review as ex
import run_h8_probe_generation as gen

LOCK_SHA='bac403b3bbd8c432406d6746eddbdd5a388b83a5e33bbcc7ea0418e709cf7631'
LOCK_MANIFEST='4cbf5c193785f921f122ba349f1b54231ea919d452ea8081be484a46ad23ebc0'
LOCK_SCRIPT='4c716a9d8f9da41483b8a24abf958f7fe39f51a7bf4bb10043ad143a9f9ff1f5'
GEN_SHA='f8033f9701d40e96cc34c87d948ef113446e49efbe0f13c3c01a3c07f3e90245'
PROTOCOL='bamo-h8-posthoc-probe-failure-diagnosis-v1'
require,digest,load,dump=gen.require,gen.digest,gen.load,gen.dump

def union(masks):
    out=set()
    for m in masks: out.update(m)
    return out

def mass(mask,weights): return sum((weights[i] for i in mask), Fraction())

def lost_share(before,after,failed,weights):
    """Exact additive attribution of missing pair mass among failed slots.
    Each lost pair is divided among its failed covering slots. This equals
    the Shapley allocation of the coverage game conditioned on surviving slots.
    Not a causal attribution of generation failures.
    """
    require(after <= before, 'Non-nested coverage stages')
    shares={k:Fraction() for k in failed}
    for i in before-after:
        ks=[k for k,m in failed.items() if i in m]
        require(bool(ks), 'Unattributed lost pair')
        for k in ks: shares[k]+=weights[i]/len(ks)
    require(sum(shares.values(),Fraction())==mass(before-after,weights),'Loss accounting error')
    return shares

def jf(v): return {'numerator':v.numerator,'denominator':v.denominator,'float':float(v)}

def analyze(pool,items,slots,audit):
    ss={r['probe_id']:r for r in slots}; aa={r['probe_id']:r for r in audit}
    require(len(ss)==len(slots)==120 and len(aa)==len(audit)==94,'Wrong slot/review inventory')
    require(set(aa)=={k for k,r in ss.items() if r['status']=='structural_accept'},'Review mapping mismatch')
    rows=[]; groups=[]
    for item in items:
        r=item['record']; ep,m=r['episode'],r['method']; key=r['request_id']
        arms=load(pool/ep/'allocations.json'); pairs=load(pool/ep/'pair_weights.json'); ix={a['arm_id']:i for i,a in enumerate(arms)}
        weights=[ex.f(w['weight']) for w in pairs]; require(sum(weights,Fraction())==1,'Weights mismatch')
        C=item['candidates']; masks={k:{j for j,w in enumerate(pairs) if c['availability'][ix[w['a']]]!=c['availability'][ix[w['b']]]} for k,c in C.items()}
        rs=[]; planned={}; accepted={}; passed={}
        fixed=m!='direct_generation'
        prev=set()
        for slot,kind in zip(gen.SLOTS,gen.KINDS):
            k=key+'__'+slot; s=ss[k]; a=aa.get(k); anchor=item['schedule'][slot]['anchor']; status=s['status']
            require(s['episode']==ep and s['method']==m and s['slot']==slot and s['kind']==kind,'Slot identity mismatch')
            cid=s.get('candidate_id') if status=='structural_accept' else None
            if fixed:
                require(anchor in masks,'Unknown planned anchor'); planned[slot]=masks[anchor]
                require(cid is None or cid==anchor,'Fixed anchor changed')
            if cid is not None:
                require(cid in masks and a is not None and a['candidate_id']==cid and a['episode']==ep and a['method']==m and a['slot']==slot,'Accepted mapping mismatch')
                accepted[slot]=masks[cid]
                if a['semantic_pass']: passed[slot]=masks[cid]
            actual=s.get('proposal'); proposal_id=actual.get('candidate_id') if isinstance(actual,dict) else None
            q=dict(episode=ep,method=m,slot=slot,kind=kind,anchor=anchor,proposed_candidate=proposal_id,structural_status=status,structural_reason=s['reason'],semantic_pass=a['semantic_pass'] if a else None,review_id=a['review_id'] if a else None,semantic_judgments=a['judgments'] if a else None,semantic_notes=a['notes'] if a else None,proposal=actual)
            if fixed:
                mm=masks[anchor]; q.update(planned_standalone=jf(mass(mm,weights)),planned_ordered_marginal=jf(mass(mm-prev,weights)),planned_unique=jf(mass(mm-union(v for t,v in planned.items() if t!=slot),weights)))
                prev|=mm
            rs.append(q)
        P=union(planned.values()); A=union(accepted.values()); V=union(passed.values())
        if fixed:
            loss1=lost_share(P,A,{k:v for k,v in planned.items() if k not in accepted},weights)
        else: loss1={}
        loss2=lost_share(A,V,{k:v for k,v in accepted.items() if k not in passed},weights)
        for q in rs:
            k=q['slot']
            if fixed:
                q['planned_unique']=jf(mass(planned[k]-union(v for t,v in planned.items() if t!=k),weights))
                q['structural_loss_share']=jf(loss1.get(k,Fraction()))
            else: q['structural_loss_share']=None
            q['semantic_loss_share']=jf(loss2.get(k,Fraction()))
            rows.append(q)
        groups.append(dict(episode=ep,method=m,planned=jf(mass(P,weights)) if fixed else None,accepted=jf(mass(A,weights)),validated=jf(mass(V,weights)),structural_loss=jf(mass(P-A,weights)) if fixed else None,semantic_loss=jf(mass(A-V,weights)),accepted_count=len(accepted),valid_count=len(passed)))
    return rows,groups

def aggregate(rows,groups):
    result={}
    for m in gen.METHODS:
        rs=[r for r in rows if r['method']==m]; gs=[r for r in groups if r['method']==m]
        require(len(rs)==30 and len(gs)==5,'Method inventory mismatch')
        reasons=defaultdict(lambda:dict(count=0,loss=Fraction()))
        for r in rs:
            if r['structural_status']!='structural_accept':
                x=reasons[r['structural_reason']];x['count']+=1
                if r['structural_loss_share'] is not None: x['loss']+=ex.f(r['structural_loss_share'])/5
        result[m]=dict(by_kind={k:dict(requested=sum(r['kind']==k for r in rs),structural_status=dict(Counter(r['structural_status'] for r in rs if r['kind']==k)),semantic_pass=sum(r['kind']==k and r['semantic_pass'] is True for r in rs)) for k in sorted(set(gen.KINDS))},reasons={k:dict(count=v['count'],macro_structural_loss_share=float(v['loss']) if m!='direct_generation' else None) for k,v in sorted(reasons.items())},**{k:(sum(g[k]['float'] for g in gs)/5 if gs[0][k] is not None else None) for k in ('planned','accepted','validated','structural_loss','semantic_loss')})
    anchors=defaultdict(list)
    for r in rows:
        if r['anchor']!='FREE_WITHIN_KIND': anchors[(r['episode'],r['anchor'])].append(r)
    comparisons=[]
    for (ep,a),rs in sorted(anchors.items()):
        if len(rs)>1:
            comparisons.append(dict(episode=ep,anchor=a,observations=[{k:r[k] for k in ('method','slot','structural_status','structural_reason','semantic_pass','review_id')} for r in rs]))
    return result,comparisons

def run(a):
    require(digest(Path(lock.__file__))==LOCK_SCRIPT and digest(Path(gen.__file__))==GEN_SHA and digest(Path(ex.__file__))==lock.EXPORT_SHA,'Dependency changed')
    summary,_=gen.locked_tree(a.lock,LOCK_SHA,LOCK_MANIFEST,6)
    require(summary['status']=='semantic_review_locked_reward_plan_pending','Wrong stage')
    items=gen.validate(a.pool,a.selection)
    gs,slots,probes,context=ex.audit(a.pool,a.selection,a.generation,items,ex.SUMMARY_SHA)
    p,d=lock.review_inputs(a.archive,a.decisions);by,rr,rubrics,clusters=lock.verify_decisions(p,d)
    rebuilt,mapping,_=ex.public_packet(a.pool,probes);require(rebuilt==p,'Rebuilt blind packet mismatch')
    audit=load(a.lock/'semantic_audit.json'); locked=load(a.lock/'locked_probes.json')
    expected=[];expected_locked=[]
    for m in sorted(mapping,key=lambda r:r['review_id']):
        i=m['review_id'];r=rr[i];entry={**by[i],**m,'semantic_pass':i in rubrics,'judgments':r['judgments'],'notes':r['notes']};expected.append(entry)
        if i in rubrics:expected_locked.append({**entry,**rubrics[i],'semantic_cluster':clusters[i]})
    require(audit==expected and locked==expected_locked,'Locked semantic records mismatch')
    rows,groups=analyze(a.pool,items,slots,audit);macro,comparisons=aggregate(rows,groups)
    for m,g in macro.items():
        x=summary['method_macro'][m]
        require(abs(g['accepted']-x['accepted_coverage'])<1e-12 and abs(g['validated']-x['validated_coverage'])<1e-12,'Coverage parity mismatch')
    exact=lock.exact_groups(locked);require(exact==load(a.lock/'exact_query_groups.json'),'Exact query groups mismatch')
    lookup={r['review_id']:r for r in locked}; sizing=[]
    for ep in lock.EPISODES:
        arms=len(load(a.pool/ep/'allocations.json')); q=[g for g in exact if lookup[g['review_ids'][0]]['episode_alias']==ep]
        sizing.append(dict(episode=ep,arms=arms,exact_query_groups=len(q),prospective_calls=arms*len(q),valid_by_method={m:sum(r['episode']==ep and r['method']==m for r in locked) for m in gen.METHODS}))
    require(sum(x['prospective_calls'] for x in sizing)==898,'Prospective call count changed')
    top=sorted([r for r in rows if r['method']=='allocation_discriminative' and r['structural_status']!='structural_accept'],key=lambda r:(-r['structural_loss_share']['float'],r['episode'],r['slot']))
    require(not a.output.exists(),'Output exists; preserve prior report')
    a.output.mkdir(parents=True)
    dump(a.output/'slot_diagnostics.json',rows);dump(a.output/'episode_method.json',groups);dump(a.output/'shared_anchor_comparisons.json',comparisons)
    out=dict(protocol=PROTOCOL,scope='posthoc structural attribution only; no observed reward discrimination; no causal or independent generalization claim',status='h8_failure_diagnosis_complete_reward_decision_pending',source_summary_sha256=LOCK_SHA,script_sha256=digest(Path(__file__)),slots=len(rows),method_macro=macro,shared_anchor_groups=len(comparisons),shared_anchor_disagreements=sum(len({r['structural_status'] for r in c['observations']})>1 for c in comparisons),adhp_failed_slots=top,reward_sizing=sizing,model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0)
    dump(a.output/'summary.json',out);print(gen.canonical(out).decode())

def self_test(a):
    p,d=lock.review_inputs(a.archive,a.decisions);by,rr,ru,g=lock.verify_decisions(p,d)
    qs=lock.exact_groups([{**by[i],**ru[i]} for i in ru]);require(len(qs)==62,'Exact group mismatch')
    w=[Fraction(1,2),Fraction(1,3),Fraction(1,6)]
    z=lost_share({0,1,2},{2},{'p01':{0,1},'p02':{1}},w)
    require(z=={'p01':Fraction(2,3),'p02':Fraction(1,6)},'Shared loss test')
    require(lost_share({0},{0},{},w)=={},'No loss test')
    try:lost_share({0},{1},{'p01':{0}},w)
    except ValueError:pass
    else:raise AssertionError('Non-nested stages accepted')
    print('H8 failure diagnosis self-test passed: actual blind packet and decisions; exact overlapping loss attribution; no inference. Private local provenance not tested.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--decisions',type=Path,default=Path.home()/'Downloads/h8_semantic_review_decisions_v1.json')
    for key,folder in [('pool','h8_allocation_evidence_v1'),('selection','h8_evidence_selection_v1'),('generation','h8_probe_generation_v1'),('lock','h8_semantic_lock_v1'),('output','h8_probe_failure_diagnosis_v1')]:p.add_argument('--'+key,type=Path,default=Path('results/memgallery')/folder)
    a=p.parse_args();self_test(a) if a.self_test else run(a)
if __name__=='__main__':main()
