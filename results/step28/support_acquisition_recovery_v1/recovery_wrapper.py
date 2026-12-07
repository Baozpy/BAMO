#!/usr/bin/env python3
"""Step28C.1 audited recovery branch. Never modifies original execution data.
Run from BAMO root. The original, hash-pinned executor remains unmodified.
Recovery happens before official QA; the same support model and policies remain locked.
"""
from __future__ import annotations
import argparse, collections, copy, importlib.util, json, os, shutil, sys, tempfile
from pathlib import Path

RUNNER_SHA='881f49cb2828d01a7daf7ce2fc59fc3703bfe45c8523b7cad5fce3587ae8a715'
ORIG_STATE_SHA='1ea78915df7f7ea141f0779ed85e6c5b2cbd55dd6b77ff6ddbeebc93103e6693'
ORIG_PLAN_FILE_SHA='2e72f2d0a75405973ea35f442c84f410dbad9e26b7d2db37413961ba84c9f27e'
REVIEW_SHA='cfc1d23852f683ec4801739de3a46a5195068b3b30d8725844463a29328af70b'
REPLAY_AUDIT_SHA='7e814ca4f25421c95a4ade1aa854be33d11d3e065bac2b7e8e0c8c6b7a41a9f6'
ORIG_ZIP_SHA='f0a814a084b8099ee71ec885403bde098b41edbb76dc847c313d480eae5cab2c'
ORIG=Path('results/step28/support_acquisition_v1')
DEST=Path('results/step28/support_acquisition_recovery_v1')
REVIEW_NAME='step28_semantic_review_v1.json'
AUDIT_NAME='step28_recovery_replay_audit_v1.json'


def require(ok,msg):
    if not ok:raise ValueError(msg)

def load_runner(root):
    import hashlib
    p=root/'experiments/step28/run_step28_support_acquisition.py'
    require(hashlib.sha256(p.read_bytes()).hexdigest()==RUNNER_SHA,'Original executor hash mismatch; do not edit it')
    spec=importlib.util.spec_from_file_location('step28_recovery_original',p)
    r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
    return r

def review_inputs(r, folder):
    rp=folder/REVIEW_NAME;ap=folder/AUDIT_NAME
    require(r.digest(rp)==REVIEW_SHA and r.digest(ap)==REPLAY_AUDIT_SHA,'Recovery audit input hash mismatch')
    rev,rep=r.read(rp),r.read(ap)
    require(rev['original_state_sha256']==rep['original_state_sha256']==ORIG_STATE_SHA and rev['original_plan_file_sha256']==ORIG_PLAN_FILE_SHA and rev['original_checkpoint_zip_sha256']==rep['original_checkpoint_zip_sha256']==ORIG_ZIP_SHA and rep['semantic_review_sha256']==REVIEW_SHA,'Audit provenance mismatch')
    require(rev['independent_review'] is False and rep['independent_review'] is False and rep['official_qa_fields_used']==rep['model_calls']==0,'Review scope mismatch')
    return rev,rep

def selection_map(s):
    return {(x['episode'],x['method']):x['cell'] for x in s['stages'][1]['requests']}

def selection_hash(r,s):
    return r.sha(r.canon(sorted((a,m,k) for (a,m),k in selection_map(s).items())))

def verify_body(r,key,obs,episodes,mods,plan):
    require(r.sha(r.canon(r.prepare_body(key,episodes,mods,plan)))==obs['request_sha256'],'Original request body mismatch: '+key)

def source_cache(r,root,episodes,mods,plan,rev,*,verify_all_bodies=False):
    """Read-only original cache. Only hydration receives it; selection sees its own state."""
    orig=root/ORIG
    require(not (orig/'execution.lock').exists(),'Original executor active; stop it before recovery')
    require(r.digest(orig/'state.json')==ORIG_STATE_SHA and r.digest(orig/'plan.json')==ORIG_PLAN_FILE_SHA,'Original state changed since checkpoint; do not continue either branch')
    s=r.read(orig/'state.json');require(r.read(orig/'plan.json')==plan,'Original plan differs from pinned local inputs')
    r.validate_state(s,plan,orig)
    require(len(s['stages'])==2 and len(s['batches'])==14 and s['active_batch'] is None and not s['complete'] and r.summary(s)['physical_attempts']==336 and r.summary(s)['current_stage_queued']==25,'Unexpected original snapshot')
    require(not (orig/'decision_lock').exists(),'Original decisions already locked')
    reviews={x['item_id']:x for x in rev['reviewed_rows']};require(len(reviews)==len(rev['reviewed_rows'])==335,'Full review coverage mismatch')
    expected_patches={x['item_id']:x for x in rev['patches']};require(len(expected_patches)==len(rev['patches'])==17,'Patch coverage mismatch')
    labels={};items={};batches=[];seen=set();changed=set();prior={}
    for b in s['batches']:
        i=b['batch'];p=r.read(orig/'packets'/f'packet_{i:03d}.json');sc=r.read(orig/'scores'/f'scores_{i:03d}.json')
        km={r.sha((s['plan_sha256']+'|'+k).encode()):k for k in b['keys']};rows={x['item_id']:x for x in sc['rows']}
        for x in p['items']:
            iid=x['item_id'];k=km[iid];q=episodes[k.split('|')[0]]['q'][int(k.split('|')[2])];require(all(x[f]==q[f] for f in ('question','reference_answer','scoring_key')),'Locked support fact mismatch '+iid)
            old=rows[iid];rv=reviews[iid];require(rv['batch']==i and rv['answer_sha256']==old['answer_sha256']==r.sha(x['answer'].encode()) and rv['old_verdict']==old['verdict'] and rv['old_reason']==old['reason'],'Reviewed row binding mismatch')
            new=dict(item_id=iid,answer_sha256=rv['answer_sha256'],verdict=rv['reviewed_verdict'],reason=rv['reviewed_reason'])
            require(new['verdict'] in plan['score_labels'] and bool(new['reason'].strip()),'Invalid reviewed row')
            if new!=old:
                changed.add(iid);p0=expected_patches[iid];require(all(p0[t]==new[t] for t in new) and p0['batch']==i and p0['old_verdict']==old['verdict'] and p0['old_reason']==old['reason'],'Patch mismatch')
            a,_,j=k.split('|');tag=(a,j,x['answer_sha256']);require(prior.get(tag,new['verdict'])==new['verdict'],'Corrected duplicate-label conflict');prior[tag]=new['verdict']
            seen.add(iid);labels[k]=new;items[k]=x
        batches.append((b,p,sc))
    require(seen==set(reviews) and changed==set(expected_patches),'Review not exhaustive')
    attempted={k for k,x in s['cells'].items() if x['status'] in r.FINAL};require(len(attempted)==336,'Unexpected original physical attempts')
    require(set(labels)=={k for k in attempted if s['cells'][k]['status'] in ('scored','uncertain')},'Original raw/score coverage mismatch')
    # This snapshot has only scored, uncertain and a single context_flagged response.
    for k in attempted:
        obs=s['cells'][k];raw=r.read(orig/obs['raw_file']);require(r.digest(orig/obs['raw_file'])==obs['raw_sha256'],'Original raw digest mismatch')
        c=r.classify(raw);require(c['status']==('context_flagged' if obs['status']=='context_flagged' else 'awaiting_score'),'Original response classification mismatch')
        require(all(c[f]==obs[f] for f in ('answer_sha256','prompt_tokens','generated_tokens','done_reason')),'Original response metadata mismatch')
        if k in items:require(raw['message']['content']==items[k]['answer'],'Raw answer differs from reviewed answer')
        else:require(obs['status']=='context_flagged' and obs['interval']==[0,1],'Unreviewed original response')
        if verify_all_bodies:verify_body(r,k,obs,episodes,mods,plan)
    require(r.digest(orig/'state.json')==ORIG_STATE_SHA,'Original state changed during validation')
    return dict(path=orig,state=s,attempted=attempted,labels=labels,items=items,batches=batches)

def hydrate(r,out,s,cache,episodes,mods,plan):
    """Reveal only previously attempted exact cells after they were reserved in this branch.
    Subsets are rebound to new packet/batch hashes, using the original import validator.
    A context-flagged source response remains [0,1], never retried.
    """
    require(s['active_batch'] is None,'Close active batch before importing recovery cache')
    eligible=set(r.active_queued(s)) & cache['attempted'];done=[]
    for oldb,oldp,oldsc in cache['batches']:
        keys=[k for k in oldb['keys'] if k in eligible]
        if not keys:continue
        bn=len(s['batches']);stage=len(s['stages'])-1
        pp=out/'packets'/f'packet_{bn:03d}.json';sp=out/'scores'/f'scores_{bn:03d}.json'
        require(not pp.exists() and not sp.exists(),'Recovery batch already exists; do not overwrite')
        for k in keys:
            x=copy.deepcopy(cache['state']['cells'][k]);verify_body(r,k,x,episodes,mods,plan)
            raw=cache['path']/x['raw_file'];dst=out/x['raw_file'];dst.parent.mkdir(parents=True,exist_ok=True)
            require(not dst.exists() and r.digest(raw)==x['raw_sha256'],'Raw copy collision or mismatch')
            shutil.copyfile(raw,dst);require(r.digest(dst)==x['raw_sha256'],'Raw copy mismatch')
            x['first_stage']=s['cells'][k]['first_stage'];x['batch']=bn
            if k in cache['labels']:
                for f in ('verdict','score_reason','interval'):x.pop(f,None)
                x['status']='awaiting_score'
            else:require(x['status']=='context_flagged' and x['interval']==[0,1],'Missing reviewed label')
            s['cells'][k]=x
        packet=dict(oldp,batch=bn,items=sorted([cache['items'][k] for k in keys if k in cache['items']],key=lambda x:x['item_id']))
        r.save(pp,packet);s['active_batch']=dict(batch=bn,stage=stage,keys=keys);r.save(out/'state.json',s)
        lab=dict(protocol=r.P,batch=bn,packet_sha256=r.digest(pp),reviewer='ChatGPT semantic review, audited recovery of original response; same model-assisted workflow',independent_review=False,rows=sorted([cache['labels'][k] for k in keys if k in cache['labels']],key=lambda x:x['item_id']))
        r.close_batch(out,s,lab);done.extend(keys)
    require(set(done)==eligible and not(set(r.active_queued(s)) & cache['attempted']),'Incomplete recovery-cache import')
    r.validate_state(s,plan,out)
    return sorted(done)

def costs(r,s,cache):
    attempted={k for k,x in s['cells'].items() if x['status']!='queued'};reused=attempted & cache['attempted'];new=attempted-cache['attempted']
    return dict(original_physical_attempts=len(cache['attempted']),reused_in_corrected_trajectory=len(reused),original_attempts_not_selected_yet=len(cache['attempted']-reused),new_physical_attempts_after_recovery=len(new),actual_total_physical_attempts_including_quarantined=len(cache['attempted'])+len(new),corrected_trajectory_physical_attempts=len(attempted),actual_total_inference_seconds_known=sum(x.get('seconds',0) for k,x in cache['state']['cells'].items() if k in cache['attempted'])+sum(s['cells'][k].get('seconds',0) for k in new),actual_total_prompt_tokens_known=sum(x.get('prompt_tokens',0) for k,x in cache['state']['cells'].items() if k in cache['attempted'])+sum(s['cells'][k].get('prompt_tokens',0) for k in new),actual_total_generated_tokens_known=sum(x.get('generated_tokens',0) for k,x in cache['state']['cells'].items() if k in cache['attempted'])+sum(s['cells'][k].get('generated_tokens',0) for k in new))

def build_recovery(r,out,episodes,mods,plan,cache,rep):
    old=cache['state'];base=copy.deepcopy(old);base['stages']=base['stages'][:1];base['batches']=base['batches'][:11];base['checkpoints']=[];base['cells']={k:v for k,v in base['cells'].items() if v['first_stage']==0}
    r.queue_stage(episodes,mods,base);require(selection_map(base)==selection_map(old),'Original selections no longer reproduce')
    # Fresh trajectory with corrected labels, not an in-place edit or replay of old decisions.
    s=r.fresh(plan);r.save(out/'plan.json',plan);r.queue_stage(episodes,mods,s);r.save(out/'state.json',s)
    require({x['cell'] for x in s['stages'][0]['requests']}=={x['cell'] for x in old['stages'][0]['requests']},'Anchor set mismatch')
    anchors=hydrate(r,out,s,cache,episodes,mods,plan);require(len(anchors)==264 and not r.active_queued(s),'Anchor recovery mismatch')
    r.queue_stage(episodes,mods,s);r.save(out/'state.json',s)
    require(selection_hash(r,s)==rep['corrected_selection_digest'] and len(s['stages'][1]['requests'])==145,'Corrected selection mismatch against audited replay')
    require(set(r.active_queued(s))==set(rep['corrected_round1_cells']),'Corrected unique reservation set mismatch')
    reused=hydrate(r,out,s,cache,episodes,mods,plan);require(reused==rep['reuse_candidate_cells'] and len(reused)==71,'Recovery reuse set mismatch')
    require(len(r.active_queued(s))==26 and len(s['batches'])==14 and r.summary(s)['physical_attempts']==335,'Corrected checkpoint mismatch')
    prov=dict(protocol='bamo-step28-recovery-branch-v1',original_path=ORIG.as_posix(),original_state_sha256=ORIG_STATE_SHA,original_plan_file_sha256=ORIG_PLAN_FILE_SHA,original_checkpoint_zip_sha256=ORIG_ZIP_SHA,review_sha256=REVIEW_SHA,replay_audit_sha256=REPLAY_AUDIT_SHA,runner_sha256=RUNNER_SHA,recovery_wrapper_sha256=r.digest(Path(__file__)),initial_corrected_selection_sha256=selection_hash(r,s),initial_reused_original_cells=anchors+reused,initial_quarantined_attempted_cells=sorted(cache['attempted']-set(anchors+reused)),request_body_hashes_verified=336,original_round1_logical_selections_reproduced=145,round1_logical_changes=6,model_calls_during_recovery=0,official_qa_fields_used=0,independent_review=False,protocol_deviation='Post-calibration semantic label correction and deterministic re-reservation; original raw evidence retained. Exact old cell cache may be revealed only after independent reservation in corrected trajectory. Original off-trajectory calls included in actual cost reporting. Not an untouched prospective run.')
    r.save(out/'recovery_provenance.json',prov);r.save(out/'recovery_costs.json',costs(r,s,cache));r.validate_state(s,plan,out)
    return s

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','status','infer','import-scores','advance','finalize']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--limit',type=int,default=24);ap.add_argument('--scores',type=Path);a=ap.parse_args();root=a.root.resolve();r=load_runner(root);out=root/DEST
    episodes,mods,plan=r.setup(root)
    if a.action=='prepare':
        require(not out.exists(),'Recovered branch already exists; use status, not prepare')
        folder=Path(__file__).resolve().parent;rev,rep=review_inputs(r,folder)
        cache=source_cache(r,root,episodes,mods,plan,rev,verify_all_bodies=True)
        # A staging directory is not the original or the recovered canonical output.
        # Failure leaves neither an altered original nor a partially published branch.
        with tempfile.TemporaryDirectory(prefix='step28_recovery_prepare_',dir=out.parent) as t:
            d=Path(t)/'branch';d.mkdir();s=build_recovery(r,d,episodes,mods,plan,cache,rep)
            for name in (REVIEW_NAME,AUDIT_NAME):shutil.copyfile(folder/name,d/name)
            shutil.copyfile(Path(__file__),d/'recovery_wrapper.py')
            require(r.digest(root/ORIG/'state.json')==ORIG_STATE_SHA and not (root/ORIG/'execution.lock').exists(),'Original state changed during recovery')
            require(not out.exists(),'Recovered branch appeared during prepare');d.rename(out)
        print(json.dumps(dict(recovery_status='recovery_branch_prepared',output=str(out),**r.summary(s),recovery_costs=costs(r,s,cache)),indent=2));return
    require(out.exists(),'Run prepare first');rev,rep=review_inputs(r,out)
    require(r.read(out/'plan.json')==plan,'Recovered plan mismatch')
    prov=r.read(out/'recovery_provenance.json');require(prov['original_state_sha256']==ORIG_STATE_SHA and prov['review_sha256']==REVIEW_SHA and prov['replay_audit_sha256']==REPLAY_AUDIT_SHA and prov['recovery_wrapper_sha256']==r.digest(Path(__file__))==r.digest(out/'recovery_wrapper.py') and prov['initial_corrected_selection_sha256']==rep['corrected_selection_digest'],'Recovery provenance mismatch')
    cache=source_cache(r,root,episodes,mods,plan,rev)
    with r.exclusive(out):
        s=r.read(out/'state.json');r.validate_state(s,plan,out);require(selection_hash(r,s)==rep['corrected_selection_digest'],'Corrected Round 1 selection changed')
        if a.action=='advance':
            require(not s['complete'],'Already complete');r.queue_stage(episodes,mods,s);r.save(out/'state.json',s)
            if not s['complete']:hydrate(r,out,s,cache,episodes,mods,plan)
        elif a.action=='infer':
            require(1<=a.limit<=48,'Batch size must be 1..48')
            if s['active_batch'] is None and not s['complete']:hydrate(r,out,s,cache,episodes,mods,plan)
            require(not(set(r.active_queued(s)) & cache['attempted']),'Cached original request still queued; refusing duplicate inference')
            if s['active_batch'] is not None or r.active_queued(s):r.run_batch(out,s,episodes,mods,plan,a.limit,mods['pre'].api)
            else:print('No queued cells. Use advance after scores, or finalize when complete.')
        elif a.action=='import-scores':
            require(a.scores is not None,'Supply --scores JSON');r.close_batch(out,s,r.read(a.scores))
        elif a.action=='finalize':
            r.finish(out,s,plan,episodes,mods)
        # Do not call validate_state while an original infer has an open batch; its validator
        # allows open cells, but the next command always checks the ledger first.
        r.validate_state(s,plan,out)
        c=costs(r,s,cache)
        if a.action!='status':r.save(out/'recovery_costs.json',c)
        require(r.digest(root/ORIG/'state.json')==ORIG_STATE_SHA,'Original state changed; stop recovery')
        print(json.dumps(dict(recovery_status='corrected_trajectory',output=str(out),**r.summary(s),recovery_costs=c),indent=2))

if __name__=='__main__':main()
