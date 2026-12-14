#!/usr/bin/env python3
"""Merge a sealed development-only blind review. Never mutate old outcomes or call models."""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, os, tempfile, zipfile
from pathlib import Path
BASE=Path('results/step33')
PACK=BASE/'yanami_development_ceiling_review_v1'
OUT=BASE/'yanami_development_ceiling_review_analysis_v1'
PREP_SHA='d7795c504927bb294585bec4ec34f66d211b9bad038b71b670fe99b05fd6299c'
PACK_SHA='73a057194d60c0a73cf0fa03b8ac7244c9f3fdc8a3726cff35428b5e46e65061'
ARCHIVE_SHA='3753626a7b046a2dd1e5f85bcd4008ee91ed15468e987a5acdd9af865df7ac5a'
SUB_SHA='1cdaa82492c49d6d725a371b42770174e339dbf84d987bec62cf669c4ff8352b'
IV={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}
ZERO=dict(model_calls=0,network_downloads=0,calibration_qa_values_read=0,test_qa_values_read=0,calibration_authorized=False,predictor_frozen_for_calibration=False)
def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def write(p,x):p.write_bytes(canon(x))
def eq(a,b,m):req(canon(a)==canon(b),m)
def count(values):return dict(collections.Counter(values))
def load(root):
    p=root/'experiments/step33/prepare_step33_ceiling_review.py';req(digest(p)==PREP_SHA,'Preparation script mismatch')
    s=importlib.util.spec_from_file_location('ceiling_prep',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def validate(public,sub):
    req(set(sub)=={'packet_sha256','reviewer','provenance','references','responses'},'Submission fields')
    req(sub['packet_sha256']==sha(canon(public)) and isinstance(sub['reviewer'],str) and sub['reviewer'].strip() and sub['provenance']=='model_assisted','Submission identity/provenance')
    qs={q['question_id']:q for e in public['episodes'] for q in e['questions']};rs={a['review_id']:q['question_id'] for q in qs.values() for a in q['candidate_responses']}
    req(len(qs)==sum(len(e['questions']) for e in public['episodes']) and len(rs)==sum(len(q['candidate_responses']) for q in qs.values()),'Duplicate packet ID')
    qr={r['question_id']:r for r in sub['references']};rr={r['review_id']:r for r in sub['responses']}
    req(len(qr)==len(sub['references']) and set(qr)==set(qs) and len(rr)==len(sub['responses']) and set(rr)==set(rs),'Missing/duplicate review ID')
    for r in qr.values():req(set(r)=={'question_id','status','reason'} and r['status'] in {'supported','ambiguous','unsupported','not_verifiable'} and isinstance(r['reason'],str) and r['reason'].strip(),'Invalid reference review')
    for r in rr.values():req(set(r)=={'review_id','verdict','reason','image_evidence'} and r['verdict'] in IV and all(isinstance(r[k],str) and r[k].strip() for k in ('reason','image_evidence')),'Invalid response review')
    return qr,rr,rs

def bounds(terms,res,den):
    c=collections.Counter();req(den>0,'Zero denominator')
    for k,v in terms:c[k]+=v
    l=u=0
    for k,v in c.items():
        a,b=res[k];req([a,b] in ([0,0],[1,1],[0,1]),'Invalid interval');l+=min(v*a,v*b);u+=max(v*a,v*b)
    return [l/den,u/den]
def sign(v):return 'positive' if v[0]>0 else 'negative' if v[1]<0 else 'tie' if v==[0,0] else 'ambiguous'
def label(v):return 'yes' if v==[1,1] else 'no' if v==[0,0] else 'uncertain'

def merge(bind,unknown,qr,rr,rs,orig):
    req(set(bind)==set(rr),'Response binding mismatch');rev={};guard={};qmap={}
    for rid,b in bind.items():
        q=b['question_id'];req(q==rs[rid] and len(b['groups'])>0,'Question/group binding mismatch')
        for g in b['groups']:
            req(g not in rev and g in orig,'Duplicate/missing group');rev[g]=IV[rr[rid]['verdict']];guard[g]=rev[g] if qr[q]['status']=='supported' else [0,1];qmap[g]=q
    for g in unknown:
        req(g not in rev and orig[g]==[0,1],'Unknown group mismatch');rev[g]=guard[g]=[0,1]
    req(set(orig)==set(rev),'Selected group coverage mismatch')
    return rev,guard,qmap

def summaries(diag,critical,groups,maps):
    lookup={(g['episode'],g['allocation'],g['qa_index']):g['group'] for g in groups};req(len(lookup)==len(groups),'Duplicate groups')
    out={};pairs=[]
    for name,res in maps.items():
        bycap={}
        for cap in ['all']+sorted({r['capability'] for r in diag}):
            rows=[r for r in diag if cap=='all' or r['capability']==cap];d=[(r['all_D_group'],1) for r in rows];m=[(r['all_M_group'],1) for r in rows];n=len(rows)
            bycap[cap]=dict(questions=n,all_D=bounds(d,res,n),all_M=bounds(m,res,n),M_minus_D=bounds(m+[(k,-v) for k,v in d],res,n),pair_sign_counts=count(sign(bounds([(r['all_M_group'],1),(r['all_D_group'],-1)],res,1)) for r in rows))
        out[name]=dict(all_D_M=bycap,critical_pair_sign_counts={})
    for (e,a,b),original in sorted(critical.items()):
        terms=[(lookup[e,x,i],s) for i in range(4) for x,s in ((a,1),(b,-1))];r={name:bounds(terms,res,4) for name,res in maps.items()};eq(r['original'],list(original),'Original critical pair mismatch');pairs.append(dict(component=e,allocation=a,reference=b,intervals=r))
    for name in maps:out[name]['critical_pair_sign_counts']=count(sign(r['intervals'][name]) for r in pairs)
    return out,pairs

def prepare(root,submission):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');req(not (root/OUT).exists(),'Preserve existing analysis');req(digest(submission)==SUB_SHA,'Submission bytes differ from sealed blind review')
    m=load(root);d=root/PACK;pin=digest(d/'manifest.json');m.verify(d,pin)
    req(digest(d/'reviewer_only.zip')==ARCHIVE_SHA and digest(d/'review_packet.json')==PACK_SHA,'Reviewer packet differs from audited upload')
    public=read(d/'review_packet.json');sub=read(submission);qr,rr,rs=validate(public,sub)
    req(len(qr)==80 and len(rr)==208 and count(r['status'] for r in qr.values())=={'supported':78,'ambiguous':2} and count(r['verdict'] for r in rr.values())=={'yes':199,'no':7,'uncertain':2},'Unexpected review coverage')
    for k,v in m.PINS.items():m.verify(root/k,v)
    groups=read(root/m.LOCK/'generation_plan_private.json');results=read(root/m.RUN/'group_results_private.json');diag=read(root/m.DIAG/'all_D_M_groups_private.json');loco=read(root/m.DIAG/'LOCO_predictions_private.json');rows=read(root/m.QA/'development_qa_private.json')
    req(len(groups)==len(results)==752 and len(rows)==20,'Source scope mismatch');dset,extra,critical=m.select(groups,diag,loco);sel=dset|extra;gb={g['group']:g for g in groups};gen={}
    for k in sel:
        g=gb[k];rdir=root/m.RUN/'generation';i=read(rdir/'intents'/f'{k}.json');r=read(rdir/'receipts'/f'{k}.json');req(i==r['intent'] and i['cell']==k and i['request_sha256']==g['request_sha256'],'Generation receipt linkage mismatch');gen[k]=r['result']
    pack,bind,unknown=m.build(rows,groups,sel,results,gen);eq(public,dict(version='step33_development_blinded_review_v1',rules=m.RULES,episodes=pack),'Public packet reconstruction mismatch');orig={k:results[k]['interval'] for k in sorted(sel)}
    expected=dict(packet_sha256=PACK_SHA,bindings=bind,unscoreable_groups=unknown,all_D_M_groups=sorted(dset),critical_groups=sorted(extra),critical_pairs=[dict(component=k[0],allocation=k[1],reference=k[2],interval=list(v)) for k,v in sorted(critical.items())],original_intervals=orig)
    eq(expected,read(d/'private_binding.json'),'Private binding reconstruction mismatch')
    for r in diag:
        req(orig[r['all_D_group']]==r['all_D_interval'] and orig[r['all_M_group']]==r['all_M_interval'],'Diagnostic interval mismatch')
    rev,guard,qmap=merge(bind,unknown,qr,rr,rs,orig);maps={'original':orig,'blind_review':rev,'ambiguity_guard':guard};stats,pairs=summaries(diag,critical,groups,maps)
    # Agreement is descriptive for selected groups only, separately for the full D/M panel.
    agreement={}
    for scope,keys in [('all_selected',sel),('all_D_M',dset),('critical_groups',extra)]:
        reviewed=[k for k in keys if k not in unknown];agreement[scope]=dict(selected=len(keys),reviewed=len(reviewed),unscoreable=len(keys)-len(reviewed),exact_interval_agreement=sum(orig[k]==rev[k] for k in reviewed),transition_counts=count(label(orig[k])+'->'+label(rev[k]) for k in reviewed))
    s=dict(status='step33_development_ceiling_review_analysis_complete_method_decision_pending',packet_manifest_sha256=pin,packet_sha256=PACK_SHA,submission_sha256=SUB_SHA,reviewer=sub['reviewer'],provenance=sub['provenance'],reference_status_counts=count(r['status'] for r in qr.values()),response_verdict_counts=count(r['verdict'] for r in rr.values()),selected_generation_groups=len(sel),unique_review_responses=len(rr),unscoreable_groups_preserved=len(unknown),critical_pairs=len(critical),agreement=agreement,diagnostics=stats,limitations=['Same assistant model-assisted review, not independent gold.','Complete D/M diagnostic covers only 20 development components.','Critical pairs selected using original outcomes; no unbiased overall reliability estimate.','Ambiguity guard sets all selected answers on non-supported reference questions to unknown, as sensitivity only.','Unreviewed groups unchanged and not used to claim revised full-policy accuracy.','No calibration or predictor lock authorized.'],source_manifests={str(k):v for k,v in m.PINS.items()},script_sha256=digest(Path(__file__)),**ZERO)
    dest=root/OUT;dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        o=Path(tmp)/'out';o.mkdir();write(o/'summary.json',s);write(o/'critical_pairs_private.json',pairs);write(o/'selected_groups_private.json',{k:dict(original=orig[k],blind_review=rev[k],ambiguity_guard=guard[k],question_id=qmap.get(k)) for k in sorted(sel)});write(o/'submission.json',sub);write(o/'manifest.json',{p.name:digest(p) for p in sorted(o.iterdir())});h=digest(o/'manifest.json');o.rename(dest)
    print(json.dumps(s|{'analysis_manifest_sha256':h},ensure_ascii=False,indent=2))

def self_test():
    p={'episodes':[{'questions':[{'question_id':'q','candidate_responses':[{'review_id':'r','candidate_answer':'x'}]}]}]};sub=dict(packet_sha256=sha(canon(p)),reviewer='test',provenance='model_assisted',references=[dict(question_id='q',status='ambiguous',reason='two views')],responses=[dict(review_id='r',verdict='yes',reason='correct',image_evidence='view')]);qr,rr,rs=validate(p,sub);orig={'d':[0,0],'m':[1,1],'u':[0,1]};r,g,_=merge({'r':dict(question_id='q',groups=['d','m'])},['u'],qr,rr,rs,orig);req(r=={'d':[1,1],'m':[1,1],'u':[0,1]} and g=={k:[0,1] for k in orig},'Review binding or guard')
    req(bounds([('u',1),('u',-1)],g,1)==[0,0] and bounds([('d',1),('m',-1)],g,1)==[-1,1],'Unknown cancellation guard')
    diag=[dict(capability='rr',all_D_group='d',all_M_group='m')];s,_=summaries(diag,{},[],{'original':orig,'blind_review':r,'ambiguity_guard':g});req(s['original']['all_D_M']['all']['M_minus_D']==[1,1] and s['blind_review']['all_D_M']['all']['M_minus_D']==[0,0],'Paired analysis test')
    bad=dict(sub,responses=[])
    try:validate(p,bad)
    except ValueError:pass
    else:raise AssertionError('Missing response accepted')
    print(json.dumps(dict(status='step33_ceiling_review_collect_self_test_passed',duplicate_response_binding=True,ambiguity_guard=True,unknown_cancellation=True,paired_D_M_analysis=True,missing_response_rejected=True,**ZERO),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','collect']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--submission',type=Path);a=p.parse_args()
    if a.action=='self-test':self_test()
    else:req(a.submission is not None,'--submission required');prepare(a.root.resolve(),a.submission.resolve())
