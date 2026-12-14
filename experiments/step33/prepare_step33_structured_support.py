#!/usr/bin/env python3
"""Step33B: dependency-aware support-panel core and metadata-only fresh cohort scout.
No inference, QA text, source history reads, downloading, calibration or cohort lock.
Candidate rules are new post-Step31 design choices, not the original protocol.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib, itertools, json, os, sys, tempfile
from pathlib import Path
import numpy as np

BASE=Path('results/step31')
PINS={
 'worldmemarena_inventory_v2':'e0f7c802f5ba6f112a76aee5e6a182864955e49c512b3e9a18e2fac8d00398e9',
 'worldmemarena_media_audit_v1':'9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0',
 'worldmemarena_prior_coverage_v1':'667e4372e738eb2518afef5934ff923b7ef46cc4a137474cf878329d0fddd370',
 'worldmemarena_eligibility_lock_v1':'2dcbcb3d7d619e1374c1f04d8adfe8af64f273e5701b549af65ce096f708c29c',
 'worldmemarena_cohort_lock_v1':'428e079450dcef40ed9614f6652b055d4b658aaae6f93e5b71ad8c92c3328781',
}
CORE={
 'reference_certificate':'f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4',
 'counterfactual_acquisition':'252e19b3faf7ed21af354e14aff8ce35ab3e201ff6f15f6a7619786ca30b99bb',
 'utility_proposal':'c3a3ed6a63cfcff9242468778cf3481ff36ae4cce3130de86acb2bc2f0166871',
}
OUT=Path('results/step33/worldmemarena_fresh_component_scout_v1')
EXTRA_TYPES=('detail','relational','temporal','cross_modal')
TIE=1e-10; MARGIN=1e-8

def require(c,m):
    if not c: raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def verify(d,pin):
    require(d.is_dir() and not d.is_symlink() and digest(d/'manifest.json')==pin,'Manifest pin mismatch '+str(d))
    m=read(d/'manifest.json'); require(isinstance(m,dict) and bool(m),'Invalid manifest')
    require(not any(p.is_symlink() for p in d.rglob('*')),'Symlinked receipt')
    require(set(m)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}-{'manifest.json'},'Manifest coverage mismatch '+str(d))
    for k,h in m.items():
        p=d/k;require(not Path(k).is_absolute() and '..' not in Path(k).parts and p.is_file() and digest(p)==h,'Member mismatch '+str(p))

def load_core(root):
    for name,pin in CORE.items():require(digest(root/'bamo/policies'/f'{name}.py')==pin,'Pinned core changed: '+name)
    sys.path.insert(0,str(root.resolve()))
    mods={name:importlib.import_module('bamo.policies.'+name) for name in CORE}
    for name,m in mods.items():require(Path(m.__file__).resolve()==(root/'bamo/policies'/f'{name}.py').resolve() and digest(m.__file__)==CORE[name],'Wrong imported module')
    return mods

def panel(q,kind,probes):
    """Validate already reviewed, query-blind dependency metadata, NOT semantic correctness.
    Each row {id,kind,images:[0-based indices],text_turns:[historical turn IDs]}.
    First q rows are exactly one shared atomic slot per image. Additional four
    slots are structured, or four distinct atomic slots for matched-call control.
    """
    require(type(q) is int and 2<=q<=8 and kind in ('structured','atomic_control'),'Invalid panel shape')
    require(len(probes)==q+4,'Panel must have q+4 slots')
    require(len({p['id'] for p in probes})==len(probes),'Duplicate probe ID')
    for j,p in enumerate(probes):
        require(set(p)=={'id','kind','images','text_turns'} and isinstance(p['id'],str) and p['id'],'Invalid dependency record')
        im=p['images'];tx=p['text_turns'];k=p['kind']
        require(isinstance(im,list) and im and all(type(i) is int and 0<=i<q for i in im) and im==sorted(set(im)),'Invalid image dependencies')
        require(isinstance(tx,list) and all(isinstance(t,str) and t for t in tx) and len(tx)==len(set(tx)),'Invalid text dependencies')
        if j<q:require(k=='atomic' and im==[j] and not tx,'Shared atomic anchor mismatch')
        elif kind=='atomic_control':require(k=='atomic' and len(im)==1 and not tx,'Atomic control mismatch')
        else:
            require(k==EXTRA_TYPES[j-q],'Structured task order mismatch')
            if k=='detail':require(len(im)==1 and not tx,'Detail requires one image')
            if k in ('relational','temporal'):require(len(im)==2 and not tx,'Pair probe requires two images')
            if k=='cross_modal':require(len(im)==1 and bool(tx),'Cross-modal requires image and history text')
    return tuple(tuple(p['images']) for p in probes)

def matched_panels(q,structured,control):
    a=panel(q,'structured',structured);b=panel(q,'atomic_control',control)
    require(structured[:q]==control[:q],'Shared atomic records differ')
    require(not ({r['id'] for r in structured[q:]} & {r['id'] for r in control[q:]}),'Extra slot IDs must be disjoint')
    return a,b

def anchor_arm(q,deps,quality):
    return ''.join(quality if i in deps else 'D' for i in range(q))

class StructuredTrace:
    """In-memory support-only core. Production runner must journal before inference.
    Pair anchors are new paid observations, never copied from singleton bounds.
    Same full allocation+probe may share physical results externally; traces keep
    independent logical reservations. No inference client or QA arguments.
    """
    def __init__(self,q,kind,probes,history_bytes,payload_bytes,budgets,mods,adaptive=8):
        self.deps=panel(q,kind,probes);self.probes=probes;self.mods=mods
        require(type(history_bytes) is int and history_bytes>=0 and len(payload_bytes)==q,'Invalid costs')
        require(all(len(x)==2 and all(type(v) is int for v in x) and 0<x[0]<x[1] for x in payload_bytes),'L/M costs must be strict')
        require(len(budgets)==3 and list(budgets)==sorted(set(budgets)) and all(type(x) is int and x>=history_bytes for x in budgets),'Invalid budgets')
        require(type(adaptive) is int and 0<=adaptive<=8,'Invalid adaptive cap')
        cost=lambda a:history_bytes+sum(0 if s=='D' else payload_bytes[i]['LM'.index(s)] for i,s in enumerate(a))
        self.arms=tuple(sorted(map(''.join,itertools.product('DLM',repeat=q)),key=lambda a:(cost(a),a)))
        self.costs=np.array([cost(a) for a in self.arms]);self.budgets=tuple(budgets);self.ix={a:i for i,a in enumerate(self.arms)}
        self.f=tuple(tuple(map(int,np.flatnonzero(self.costs<=b))) for b in budgets)
        self.ref=tuple(mods['utility_proposal'].coverage_reference(self.arms,self.costs,b) for b in budgets)
        self.anchors=tuple((self.ix[anchor_arm(q,d,k)],j) for j,d in enumerate(self.deps) for k in 'DLM')
        self.p=np.full(len(self.deps),1/len(self.deps));self.L=np.zeros((len(self.arms),len(self.deps)));self.U=np.ones_like(self.L)
        self.attempted=np.zeros_like(self.L,dtype=bool);self.pending=None;self.ledger=[];self.cap=len(self.anchors)+adaptive
    def prior(self):
        require(self.pending is None and all(self.attempted[i,j] for i,j in self.anchors),'Complete anchor observations first')
        P=np.full_like(self.L,.5)
        for j,d in enumerate(self.deps):
            for k in 'DLM':
                i=self.ix[anchor_arm(len(self.arms[0]),d,k)];v=(self.L[i,j]+self.U[i,j])/2
                # Equal dependency-quality pattern may be used as a POINT heuristic.
                # Other images can change the answer: never tighten any evidence.
                P[[all(a[t]==k for t in d) for a in self.arms],j]=v
        return np.clip(P,self.L,self.U)
    def decisions(self):
        P=self.prior();out=[];pairs=[];u=self.mods['utility_proposal'];c=self.mods['reference_certificate'];ac=self.mods['counterfactual_acquisition']
        for budget,f,b in zip(self.budgets,self.f,self.ref):
            r=u.predicted_robust_regret(P[list(f)],self.p,.5);bi=f.index(b);ties=np.flatnonzero(r<=r.min()+TIE)
            ai=bi if bi in ties else min(ties,key=lambda i:(self.costs[f[i]],self.arms[f[i]]))
            d=c.reference_relative_certificate(self.L[list(f)],self.U[list(f)],self.p,.5,bi)
            cert=np.flatnonzero(d<=-MARGIN);si=bi
            if len(cert):
                tied=cert[r[cert]<=r[cert].min()+TIE];si=min(tied,key=lambda i:(d[i],self.costs[f[i]],self.arms[f[i]]))
            a,s=f[ai],f[si]
            out.append(dict(budget=budget,reference=self.arms[b],proposal=self.arms[a],selected=self.arms[s],signed_regret_bound=float(d[si]),support_mean_lower=float((self.L[s]-self.U[b])@self.p) if s!=b else 0.,certified_count=len(cert)))
            pairs.append(ac.BudgetPair(f,a,b,1/3))
        return out,pairs,P
    def reserve(self):
        require(self.pending is None,'Settle pending request')
        if len(self.ledger)>=self.cap:return None
        cell=next((x for x in self.anchors if not self.attempted[x]),None);phase='anchor'
        if cell is None:
            phase='adaptive';mask=(~self.attempted)&(self.costs[:,None]<=max(self.budgets))
            if not mask.any():return None
            _,pairs,P=self.decisions();pick=self.mods['counterfactual_acquisition'].reference_directed_acquisition(self.L,self.U,self.p,.5,pairs,mask,P)
            cell=pick.cell
            if cell is None:
                exposure=sum((self.costs<=b).astype(float)/3 for b in self.budgets)
                score=exposure[:,None]*self.p[None,:];best=score[mask].max();rr=self.attempted.sum(axis=1);cc=self.attempted.sum(axis=0)
                cell=tuple(map(int,min(np.argwhere(mask&(score>=best-TIE)),key=lambda x:(rr[x[0]],cc[x[1]],x[0],x[1]))))
        i,j=map(int,cell);require(not self.attempted[i,j],'Repeated cell');self.attempted[i,j]=True
        self.pending=dict(sequence=len(self.ledger)+1,row=i,task=j,allocation=self.arms[i],probe_id=self.probes[j]['id'],phase=phase)
        return dict(self.pending)
    def settle(self,request,interval,status):
        require(self.pending is not None and request==self.pending,'Wrong pending request')
        require(len(interval)==2 and all(np.isfinite(v) for v in interval) and 0<=interval[0]<=interval[1]<=1,'Invalid reward interval')
        require(status in ('scored','uncertain','failed','interrupted','context_flagged') and (status=='scored' or tuple(interval)==(0,1)),'Invalid status or unknown interval')
        i,j=request['row'],request['task'];self.L[i,j],self.U[i,j]=interval;self.ledger.append(dict(request=dict(request),interval=list(interval),status=status));self.pending=None

def inventory(rows,components,media,old_eligible,old_selected):
    # All parent components already include exact text/path/raw/RGB bridges.
    ids=[c['component_id'] for c in components];require(len(ids)==len(set(ids)),'Duplicate component')
    by={};blocked=set()
    for c in components:
        require(bool(c['known_overlap_parent_ids'])==c['excluded_by_known_overlap'],'Prior overlap classification mismatch')
        if c['excluded_by_known_overlap']:blocked.add(c['component_id'])
        for p in c['member_ids']:
            require(p not in by,'Duplicate parent membership');by[p]=c['component_id']
    require(old_selected<=old_eligible<=set(ids),'Old cohort mismatch')
    counts=collections.Counter();candidates=[];groups=collections.defaultdict(set);seen=set()
    for r in rows:
        key=(r['sample_id'],r['checkpoint_id']);require(key not in seen and key[0] in by,'Duplicate/missing checkpoint');seen.add(key)
        c=by[key[0]]
        if not r['source_path'].startswith('agent/gui/'):counts['not_gui']+=1;continue
        if not r['exact_prefix']:counts['not_prefix']+=1;continue
        q=r['unique_images'];occ=r['image_occurrences']
        if not (2<=q<=8 and q<=occ<=12 and r['sessions']>=2 and r['turns']>=12):counts['outside_resource_envelope']+=1;continue
        if not r['visual_question_indices']:counts['no_visual_task']+=1;continue
        if c in blocked:counts['prior_overlap']+=1;continue
        paths=r['image_paths'];require(len(paths)==len(set(paths))==q,'Image path count mismatch')
        if len({media[x]['rgb_sha256'] for x in paths})!=q:counts['rgb_alias_mismatch']+=1;continue
        bucket='2-5' if q<=5 else '6-8'
        if c in old_selected:counts['old_selected_component']+=1;continue
        if c in old_eligible:counts['old_diagnostic_component']+=1;groups['old_diagnostic_only'].add(c);continue
        counts['fresh_eligible_checkpoints']+=1;groups[bucket].add(c);groups['union'].add(c)
        candidates.append(dict(component_id=c,sample_id=key[0],checkpoint_id=key[1],source_path=r['source_path'],unique_images=q,image_occurrences=occ,sessions=r['sessions'],turns=r['turns'],visual_question_indices=r['visual_question_indices'],arm_count=3**q))
    return candidates,dict(counts),{k:len(v) for k,v in sorted(groups.items())}

def scout(root):
    require(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for d,h in PINS.items():verify(root/BASE/d,h)
    get=lambda d,f:read(root/BASE/d/f)
    rows=get('worldmemarena_inventory_v2','checkpoints_private.json'); comps=get('worldmemarena_prior_coverage_v1','components_private.json');media=get('worldmemarena_media_audit_v1','media_hashes_private.json')
    old=get('worldmemarena_eligibility_lock_v1','candidate_checkpoints_private.json');selected=get('worldmemarena_cohort_lock_v1','selected_cohort_private.json')
    old_ids={r['component_id'] for r in old};sel_ids={r['component_id'] for r in selected};require(len(rows)==2285 and len(comps)==232 and len(media)==15595 and len(old_ids)==52 and len(sel_ids)==48,'Pinned inventory counts differ')
    cand,counts,groups=inventory(rows,comps,media,old_ids,sel_ids);n=groups.get('union',0)
    summary=dict(status='step33_fresh_component_scout_complete',fresh_components=n,counts=counts,component_counts=groups,checkpoints=len(cand),max_arms=max((r['arm_count'] for r in cand),default=0),target_planning_only=dict(development=20,calibration=40,test=40,total=100),target_inventory_met=n>=100,cohort_selected=0,model_calls=0,qa_text_fields_accessed=0,source_history_files_read=0,network_downloads=0,context_fit_audited=False,complete_prior_exposure_certified=False,scope='New GUI resource envelope: exact official prefixes, 2–8 images, <=12 occurrences, >=2 sessions, >=12 turns; all 52 original diagnostic components and known prior overlaps excluded. No new split or reward access. Same source, not a new independent dataset. Counts are metadata feasibility only.',panel='q shared atomic + four additional structured probes versus q shared atomic + four additional atomic probes; 3 paid dependency anchors per probe plus <=8 adaptive calls per trace.',input_manifest_pins=PINS,script_sha256=digest(__file__))
    out=root/OUT;require(not out.exists(),'Preserve existing scout result');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir();(d/'summary.json').write_bytes(canonical(summary));(d/'candidates_private.json').write_bytes(canonical(cand));(d/'manifest.json').write_bytes(canonical({p.name:digest(p) for p in sorted(d.iterdir())}));d.rename(out)
    return dict(summary,scout_manifest_sha256=digest(out/'manifest.json'))

def self_test(mods):
    q=2;mk=lambda id,k,im,tx=[]:dict(id=id,kind=k,images=im,text_turns=tx)
    shared=[mk('a0','atomic',[0]),mk('a1','atomic',[1])]
    st=shared+[mk('d','detail',[0]),mk('r','relational',[0,1]),mk('t','temporal',[0,1]),mk('x','cross_modal',[1],['T01'])]
    ct=shared+[mk('c'+str(i),'atomic',[i%2]) for i in range(4)]
    matched_panels(q,st,ct); traces=[]
    for name,rows in [('structured',st),('atomic_control',ct)]:
        t=StructuredTrace(q,name,rows,100,[(10,30),(12,32)],[111,122,142],mods)
        require(len(t.anchors)==18,'Wrong paid anchors');unknown=None
        while (r:=t.reserve()) is not None:
            if r['sequence']==1:unknown=(r['row'],r['task']);t.settle(r,[0,1],'failed')
            else:
                y=int(all(r['allocation'][i]!='D' for i in t.deps[r['task']]));t.settle(r,[y,y],'scored')
        require(len(t.ledger)==26 and len({(x['request']['row'],x['request']['task']) for x in t.ledger})==26,'Acquisition cap or duplicate')
        before=(t.L.copy(),t.U.copy());dec,_,_=t.decisions();require(np.array_equal(before[0],t.L) and np.array_equal(before[1],t.U) and (t.L[unknown],t.U[unknown])==(0,1),'Heuristic modified evidence')
        require(all(t.costs[t.ix[d['selected']]]<=d['budget'] for d in dec),'Budget violation');traces.append(t)
    require([traces[0].arms[i] for i,j in traces[0].anchors if j==3]==['DD','LL','MM'],'Pair anchor mismatch')
    bad=[dict(x) for x in st];bad[3]['images']=[0]
    try:panel(2,'structured',bad)
    except ValueError:pass
    else:raise AssertionError('Invalid pair accepted')
    # Metadata scout excludes entire old/overlap components, not just selected parent.
    cps=[dict(component_id=x,member_ids=[x,x+'2'],known_overlap_parent_ids=[x] if x=='P' else [],excluded_by_known_overlap=x=='P') for x in ('S','D','P','F')]
    base=dict(source_path='agent/gui/a.json',exact_prefix=True,unique_images=2,image_occurrences=2,sessions=2,turns=12,visual_question_indices=[dict(question_index=0,task='VFR')],image_paths=['a','b'])
    rr=[dict(base,sample_id=x+'2',checkpoint_id='c') for x in ('S','D','P','F')]
    cand,counts,groups=inventory(rr,cps,{'a':{'rgb_sha256':'1'},'b':{'rgb_sha256':'2'}},{'S','D'},{'S'})
    require(len(cand)==1 and cand[0]['component_id']=='F' and groups['union']==1 and counts['old_selected_component']==counts['old_diagnostic_component']==counts['prior_overlap']==1,'Whole component exclusion failed')
    # Eight-image finite pool smoke, without expensive lookahead or oracle.
    q=8;pr=[mk('a'+str(i),'atomic',[i]) for i in range(q)]+[mk('d','detail',[0]),mk('r','relational',[0,1]),mk('t','temporal',[1,2]),mk('x','cross_modal',[2],['T01'])]
    large=StructuredTrace(q,'structured',pr,100,[(10,30)]*q,[140,180,220],mods,adaptive=0)
    require(len(large.arms)==6561 and len(large.anchors)==36,'Large pool shape mismatch')
    return dict(status='step33_structured_support_self_test_passed',synthetic_panels=2,paid_calls_per_panel=26,synthetic_decisions=6,pair_anchor_verified=True,trace_unknown_preserved=True,matched_call_budget=True,whole_component_exclusion=True,large_pool_arms=6561,model_calls=0,real_calibration_components=0,real_test_components=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','scout']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();root=a.root.resolve()
    result=self_test(load_core(root)) if a.action=='self-test' else scout(root)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
