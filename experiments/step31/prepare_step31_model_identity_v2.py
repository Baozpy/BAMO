#!/usr/bin/env python3
"""Step31B.1: verify prospective eligibility and local model metadata only.
No generation, QA, image access, context diagnostic or cohort selection.
"""
from __future__ import annotations
import argparse, hashlib, json, re, tempfile, urllib.request
from pathlib import Path

DESIGN=Path('results/step30/prospective_protocol_v1')
DESIGN_MAN='1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'
PROTOCOL_SHA='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
ELIG=Path('results/step31/worldmemarena_eligibility_lock_v1')
ELIG_MAN='2dcbcb3d7d619e1374c1f04d8adfe8af64f273e5701b549af65ce096f708c29c'
OUT=Path('results/step31/worldmemarena_model_identity_v2')
PRIMARY='qwen3.5:27b'
PRIMARY_DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
SECONDARY='gemma4:12b'
SECONDARY_PREFIX='c7597fc90b86'
ORIGINAL_CANDIDATE='different model family, e.g. Gemma 3 12B, actual installed tag/digest and native-image/context feasibility to be pinned before execution'
CTX=32768
ZERO=dict(model_calls=0,context_diagnostic_calls_authorized=0,reward_calls_authorized=0,qa_text_fields_accessed=0,cohort_selected=0,context_fit_audited=False)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def read(p): return json.loads(Path(p).read_bytes())
def dump(p,v): p.write_text(json.dumps(v,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def verify(d,pin):
    req(d.is_dir() and not d.is_symlink(),'Missing or symlinked receipt directory: '+str(d))
    p=d/'manifest.json';req(p.is_file() and not p.is_symlink() and digest(p)==pin,'Manifest mismatch: '+str(d))
    m=read(p);req(isinstance(m,dict) and set(m)=={f.name for f in d.iterdir() if f.name!='manifest.json'},'Unexpected receipt members')
    for k,h in m.items():
        req(Path(k).name==k and k not in ('','.','..') and re.fullmatch('[a-f0-9]{64}',h),'Invalid manifest member')
        f=d/k;req(f.is_file() and not f.is_symlink() and digest(f)==h,'Member mismatch: '+k)
    return m

def api(path,body=None):
    req((path in ('/api/tags','/api/version') and body is None) or (path=='/api/show' and isinstance(body,dict) and set(body)=={'model'} and body['model'] in (PRIMARY,SECONDARY)),'Only model metadata endpoints allowed')
    data=None if body is None else json.dumps(body).encode()
    r=urllib.request.Request('http://127.0.0.1:11434'+path,data=data,headers={'Content-Type':'application/json'})
    # Never use an environment proxy or redirect for the local metadata request.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs): return None
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(r,timeout=60) as f: return json.load(f)

def classify(tag,row,show):
    h=row.get('digest','');req(isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h),'Missing complete digest: '+tag)
    if tag==PRIMARY: req(h==PRIMARY_DIGEST,'Primary digest changed; do not update or substitute the model')
    if tag==SECONDARY: req(h.startswith(SECONDARY_PREFIX),'Secondary digest does not match installed ID prefix; inspect without updating')
    info=show.get('model_info',{});details=show.get('details',{});arch=info.get('general.architecture');fam=details.get('family');caps=show.get('capabilities',[])
    req(isinstance(arch,str) and arch and isinstance(fam,str) and fam,'Architecture/family metadata unavailable: '+tag)
    req(isinstance(caps,list) and 'vision' in caps,'Native vision capability not reported: '+tag)
    ctx_key=arch+'.context_length'
    if ctx_key not in info and 'general.context_length' in info: ctx_key='general.context_length'
    ctx=info.get(ctx_key)
    req(type(ctx) is int and ctx>=CTX,'Declared language context missing or below 32768: '+tag+'; inspected key '+ctx_key)
    if tag==PRIMARY: req('qwen' in arch.lower() and 'qwen' in fam.lower(),'Unexpected primary architecture/family')
    if tag==SECONDARY: req(re.fullmatch(r'gemma4(?:[_.-][a-z0-9]+)*',arch.lower()) and re.fullmatch(r'gemma4(?:[_.-][a-z0-9]+)*',fam.lower()),'Unexpected secondary architecture/family: '+repr((arch,fam)))
    return dict(tag=tag,digest=h,architecture=arch,family=fam,capabilities=caps,declared_context_length=ctx,context_metadata_key=ctx_key,model_format=details.get('format'),renderer=show.get('renderer'),parser=show.get('parser'),template_source=show.get('template_source'),parameter_size=details.get('parameter_size'),quantization_level=details.get('quantization_level'),size_bytes=row.get('size'),template_sha256=sha(show['template'].encode()) if isinstance(show.get('template'),str) else None,parameters_sha256=sha(show['parameters'].encode()) if isinstance(show.get('parameters'),str) else None,metadata_response_sha256=sha(json.dumps(show,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()))

def get_models(fetch):
    tags=fetch('/api/tags')['models'];out=[]
    for tag in (PRIMARY,SECONDARY):
        rows=[r for r in tags if r.get('name')==tag or r.get('model')==tag]
        req(len(rows)==1,'Required local model missing or ambiguous: '+tag)
        out.append(classify(tag,rows[0],fetch('/api/show',{'model':tag})))
    req(out[0]['architecture']!=out[1]['architecture'] and out[0]['family']!=out[1]['family'],'Model families not distinct')
    # Check tag identity again after reading show metadata.
    after=fetch('/api/tags')['models']
    for x in out:
        rows=[r for r in after if r.get('name')==x['tag'] or r.get('model')==x['tag']]
        req(len(rows)==1 and rows[0].get('digest')==x['digest'],'Tag changed during metadata inspection')
    return out

def self_test():
    rows=[dict(name=PRIMARY,digest=PRIMARY_DIGEST),dict(name=SECONDARY,digest=SECONDARY_PREFIX+'b'*(64-len(SECONDARY_PREFIX)))]
    def show(arch):return dict(model_info={'general.architecture':arch,arch+'.context_length':131072},details={'family':arch},capabilities=['completion','vision'])
    def fetch(path,body=None):return {'models':rows} if path=='/api/tags' else show('qwen35' if body['model']==PRIMARY else 'gemma4')
    req(len(get_models(fetch))==2,'Valid metadata rejected')
    def rejects(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Invalid metadata accepted')
    rejects(lambda:classify(PRIMARY,dict(digest='a'*64),show('qwen35')))
    rejects(lambda:classify(SECONDARY,rows[1],show('qwen35')))
    rejects(lambda:classify(SECONDARY,rows[1],show('gemma3')))
    rejects(lambda:classify(SECONDARY,dict(digest='b'*64),show('gemma4')))
    req(classify(SECONDARY,rows[1],show('gemma4'))['digest']==rows[1]['digest'],'Full secondary digest not retained')
    alt=show('gemma4_unified');alt['model_info']['general.context_length']=alt['model_info'].pop('gemma4_unified.context_length')
    req(classify(SECONDARY,rows[1],alt)['context_metadata_key']=='general.context_length','Explicit general context metadata rejected')
    rejects(lambda:classify(SECONDARY,rows[1],dict(show('gemma4'),capabilities=['completion'])))
    bad=show('gemma4');bad['model_info']['gemma4.context_length']=8192
    rejects(lambda:classify(SECONDARY,rows[1],bad))
    rejects(lambda:api('/api/chat',{'model':PRIMARY}))
    return dict(status='worldmemarena_model_identity_self_test_passed',primary_digest_guard=True,secondary_digest_prefix_guard=True,full_secondary_digest_retained=True,explicit_general_context_metadata=True,distinct_family_guard=True,vision_guard=True,context_metadata_guard=True,inference_endpoint_blocked=True,**ZERO)

def inspect(root):
    verify(root/DESIGN,DESIGN_MAN);verify(root/ELIG,ELIG_MAN)
    req(digest(root/DESIGN/'protocol.json')==PROTOCOL_SHA,'Protocol hash mismatch')
    p=read(root/DESIGN/'protocol.json');s=read(root/ELIG/'summary.json');m=p['models']
    req(m['secondary_candidate']==ORIGINAL_CANDIDATE,'Original secondary candidate policy changed')
    req(m['primary']==PRIMARY and m['primary_digest']==PRIMARY_DIGEST and m['num_ctx_initial']==CTX and m['num_predict']==512 and m['seed']==2026 and m['temperature']==0,'Locked model config mismatch')
    req(s['status']=='worldmemarena_bounded_eligibility_locked_context_preflight_pending' and s['candidate_components']==52 and s['candidate_checkpoints']==82 and s['candidate_visual_question_indices']==320 and s['gate_locked'] and all(s[k]==v for k,v in ZERO.items()),'Eligibility receipt mismatch')
    out=root/OUT;req(not out.exists(),'Preserve existing model identity receipt: '+str(out))
    models=get_models(api);version=api('/api/version').get('version');req(isinstance(version,str) and version,'Ollama version missing')
    summary=dict(status='worldmemarena_model_identity_locked_context_diagnostics_pending',eligibility_manifest_sha256=ELIG_MAN,design_manifest_sha256=DESIGN_MAN,protocol_sha256=PROTOCOL_SHA,script_sha256=digest(__file__),ollama_version=version,models=models,num_ctx_requested=CTX,num_predict_scored=512,seed=2026,temperature=0,candidate_checkpoints=82,candidate_components=52,secondary_selection='Gemma 4 12B selected under original different-family candidate rule before diagnostic or reward inference; family and vision metadata checked locally; actual rendering and context fit not established.',scope='Local Ollama metadata only. No actual image input or inference. Separate diagnostic authorization required.',**ZERO)
    selection=dict(protocol='bamo-step31-secondary-model-selection-v2',design_manifest_sha256=DESIGN_MAN,protocol_sha256=PROTOCOL_SHA,eligibility_manifest_sha256=ELIG_MAN,original_candidate_policy=ORIGINAL_CANDIDATE,previous_proposed_tag='gemma3:12b',selected_tag=SECONDARY,selected_digest=models[1]['digest'],observed_local_id_prefix=SECONDARY_PREFIX,reason='User selected locally installed Gemma 4 12B as distinct-family candidate before diagnostic or reward inference; no model outcome used.',unchanged='Primary model and full digest, context and decoding settings, eligibility, cohort selection, algorithms, endpoints, resource ceilings and scoring remain unchanged.',scope='Selection record only; no original design modification or context authorization.',**ZERO)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        stage=Path(td)/'receipt';stage.mkdir();dump(stage/'summary.json',summary);dump(stage/'self_test.json',self_test());dump(stage/'secondary_selection.json',selection);dump(stage/'manifest.json',{f.name:digest(f) for f in sorted(stage.iterdir())});req(not out.exists(),'Output appeared during write');stage.rename(out)
    return dict(summary,model_identity_manifest_sha256=digest(out/'manifest.json'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','inspect']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();print(json.dumps(self_test() if a.action=='self-test' else inspect(a.root.resolve()),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
