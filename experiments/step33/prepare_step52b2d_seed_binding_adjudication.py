#!/usr/bin/env python3
"""Step52B.2D: exact native QA and image-page binding check plus 27-question
outcome-conditioned, blinded local human diagnostic. No new source selection,
no model inference, no label rewriting or population validity estimate.
"""
import argparse,base64,collections,hashlib,io,itertools,json,os,struct,sys,tempfile,unicodedata,zipfile
from pathlib import Path

BASE=Path("results/step33")
SOURCE=BASE/"seed_bench2plus_step52b0d_metadata_source_v1"
OLD=BASE/"bamo_step52b2b_seed_human_quality_lock_v1"
AMEND=BASE/"bamo_step52b2c_mixed_quality_amendment_v1"
MIXED=BASE/"bamo_step52b2c_mixed_quality_collect_v1"
OUT=BASE/"bamo_step52b2d_seed_binding_adjudication_lock_v1"
RESULT=BASE/"bamo_step52b2d_seed_binding_adjudication_collect_v1"
PINS={SOURCE:"e20dcae2461d845b319f7d7116dc4fef3431655de726c25ac2f117535ef181f7",
      OLD:"10ec0ba9d89e68dc1c6e1e2217df6f83763ab0ca7273116a587eee96078cfde1",
      AMEND:"70a495666d9f363ab8803f3e950c6c1693bbe1fcd1534e3a8bb18b1294c50c82",
      MIXED:"28cf066dc53717f0eadac4171cecd1cbfb7c59cb2eafa7d641cb23840b932432"}
REV="e8d1c82117180837f921604d827ad148efa63999"
PACKET={"R1":"2a0a95202ae067665c883864750a815e81d8b6a62044557aa1eb456ac0ea05d3",
        "R2":"3ac871ad4cfdf4dd5bdc2a7b0fe9be303dff1ee2427ba3e97aab4a68c6fd164c"}
REVIEWS={"R1":"10eff8d22149547c69a91d562b69855d21c62dd5883ded53b9742404083c6dc8",
         "R2":"27517b8042dc4a3b51b5e7ac8f2cd1da7277b4aac66d356ed995b283cc459a54"}
DOMAINS=("chart","map","web");LABELS=("A","B","C","D");DECISIONS=LABELS+("ambiguous","neither","unverifiable")
GROUPS=("common_alternative","human_nonletter","native_agreement_control")
N=27;PER=3;SALT="BAMO-Step52B.2D-binding-adjudication-2026-12-21-v1"
START=b'<script id="payload" type="application/json">'
END=b'</script>'
FLAGS=dict(new_model_calls=0,new_judge_calls=0,new_endpoint_model_calls=0,new_network_requests=0,new_network_downloads=0,
    prior_endpoint_values_read=0,original_labels_changed=False,original_results_changed=False,source_dataset_modified=False,
    new_source_episodes_selected=0,new_calibration_episodes=0,new_test_episodes=0,all_prior_60_episodes_still_quarantined=True,
    source_license_certified=False,complete_prior_exposure_certified=False,historical_independence_certified=False,
    pretraining_exposure_certified=False,prior_model_visual_access_certified=False,original_double_human_protocol_satisfied=False,
    independent_human_gold_certified=False,source_label_validity_certified=False,source_quality_gate_passed=False,
    large_sample_collection_authorized=False,endpoint_inference_authorized=False,calibration_authorized=False,
    evaluation_authorized=False,primary_evaluated=False,primary_positive_evidence=False,prospective_evidence=False,
    risk_guarantee_claimed=False,raw_or_derived_QA_exported=False,raw_or_rendered_images_exported=False,
    individual_review_rows_exported=False)
def need(v,s):
    if not v:raise ValueError(s)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def dec(x):return json.loads(x)
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing/linked file: "+p.name)
    return p.read_bytes()
def file_sha(p):
    need(p.is_file() and not p.is_symlink(),"Missing/linked member: "+p.name)
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(1024**2),b""):h.update(x)
    return h.hexdigest()
def put(p,b):
    with p.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
def seal(d,files):
    d.parent.mkdir(parents=True,exist_ok=True);d.mkdir(mode=0o700)
    for k,v in files.items():put(d/k,v)
    m=enc({k:sha(v) for k,v in files.items()});put(d/"manifest.json",m);return sha(m)
def manifest(d,pin):
    need(d.is_dir() and not d.is_symlink(),"Missing directory: "+d.name)
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest mismatch: "+d.name)
    m=dec(b);need(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir()}-{"manifest.json"},"Coverage mismatch")
    for k,h in m.items():need(Path(k).name==k and k not in (".","..") and file_sha(d/k)==h,"Member mismatch: "+str(k))
    return m
def member(d,m,k):
    b=read(d/k);need(sha(b)==m[k],"Member drift: "+k);return b
def pr(x):print(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
def norm(x):return " ".join(unicodedata.normalize("NFKC",x).casefold().split())
def rank(*x):return sha(enc([SALT,*x]))
def protocol():
    return dict(stage="Step52B.2D",scope="Post-development outcome-conditioned diagnostic, no new method trial or validity estimate",
        upstream_manifest_sha256={str(k):v for k,v in PINS.items()},source_revision=REV,
        binding_rule="Check exact native question ID, data_id, original question, four choices in original order, native letter, both sealed HTML payload hashes and per-image RGBv1 hash. A mismatch stops; do not repair or rerun selected sample. Native keys are decoded locally for the diagnostic.",
        permutation_rule="Tabulate human choice versus native key. Enumerate all 24 global mappings only as a diagnostic of possible systematic label-map inconsistency. Never apply best permutation or treat post-hoc fit as evidence of corrected keys.",
        selection_rule="Within each of three existing domains, 3 questions from common_alternative (R1=R2 in A-D, not native), 3 from human_nonletter (R1 outside A-D), 3 from native_agreement_control (R1=R2=native). Fixed hash order, no replacement or expansion, no new source images. These outcome-conditioned cells cannot estimate population label error.",
        review_rule="A new self-attested human, not R1, sees only the selected original-resolution image/question/choices in hashed order. No prior reviewer choices, source keys, group assignments, or dataset filenames in the page. All 27 choices with brief evidence. No external model. Local-only, no upload/redistribution.",
        reporting_rule="Describe counts of third review agreeing with native, R1 and R2 by selected cell, with no extrapolation, no correction, no source-quality pass. R2 supplied HTML; actual visual access remains unverified.",
        selection_salt=SALT,diagnostic_questions=N,questions_per_domain_group=PER,**FLAGS)
def parse_html(raw,role,pins):
    need(raw.count(START)==1,"Unexpected payload element")
    pre,rest=raw.split(START,1);payload,post=rest.split(END,1)
    x=dec(payload);pin=x.pop("packet_sha256")
    need(x["role"]==role and pin==pins[role] and sha(enc(x))==pin,"Review packet fingerprint mismatch")
    return x["episodes"],pre,post
def native_rows(raw):
    x=dec(raw);rows=x["questions"] if isinstance(x,dict) else x
    need(isinstance(rows,list) and len(rows)==2277,"Native source annotation shape")
    by=collections.defaultdict(list)
    for r in rows:
        qid=r.get("question_id")
        if isinstance(qid,str) and qid.strip():by[qid].append(r)
        elif type(qid) is int and qid>=0:by[str(qid)].append(r)
    return by
def options(row):
    lo=["choice_"+x for x in "abcd"];up=["choice_"+x for x in "ABCD"]
    if all(k in row for k in lo) and not any(k in row for k in up):return [row[k] for k in lo]
    if all(k in row for k in up) and not any(k in row for k in lo):return [row[k] for k in up]
    raise ValueError("Native choice schema mismatch")
def decode_png(e,f):
    from PIL import Image
    png=base64.b64decode(e["png"],validate=True)
    with Image.open(io.BytesIO(png)) as im:
        need(im.format=="PNG" and getattr(im,"n_frames",1)==1 and im.mode=="RGB","Review image encoding mismatch")
        w,h=im.size;need((w,h)==(e["width"],e["height"])==(f["width"],f["height"]) and w*h<=20_000_000,"Review image dimension mismatch")
        hsh=sha(b"RGBv1\0"+struct.pack(">QQ",w,h)+im.tobytes())
        need(hsh==f["rgb_sha256"],"Review pixel fingerprint mismatch")
    return sha(png)
def bind(eps,sel,keys,by,check_pixels=True):
    seen={};images={};bound={};png_hashes={}
    for e in eps:
        eid=e["episode_id"]
        need(eid in sel and eid not in images,"Unexpected/duplicate review episode")
        row=sel[eid];images[eid]=e
        need(len(e["questions"])==4 and {q["id"] for q in e["questions"]}==set(row["question_ids"]),"Question selection mismatch")
        if check_pixels:png_hashes[eid]=decode_png(e,row["fingerprints"])
        for q in e["questions"]:
            qid=q["id"]
            need(set(q)=={"id","question","choices"} and qid not in seen and qid in keys,"Question fields/ID mismatch")
            k=keys[qid];native=by[k["native_question_id"]]
            need(len(native)==1,"Native question identity nonunique")
            r=native[0]
            need(k["episode_id"]==eid and k["domain"]==row["domain"] and r["data_id"]==row["source_image_id"] and
                 r["question"]==q["question"] and options(r)==q["choices"] and r["answer"]==k["native_key"] and
                 k["native_key"] in LABELS,"Exact native question/choice/key binding mismatch")
            seen[qid]=q;bound[qid]=(eid,k["domain"],k["native_key"])
    need(set(images)==set(sel) and set(seen)==set(keys),"Incomplete binding")
    return seen,images,bound,png_hashes
def load():
    sm=manifest(SOURCE,PINS[SOURCE]);om=manifest(OLD,PINS[OLD]);am=manifest(AMEND,PINS[AMEND]);mm=manifest(MIXED,PINS[MIXED])
    ss=dec(member(SOURCE,sm,"summary.json"));need(ss["source_revision"]==REV,"Source rev drift")
    ms=dec(member(MIXED,mm,"summary.json"));need(ms["status"]=="step52b2c_mixed_quality_descriptive_complete_not_dual_human" and
        ms["original_lock_manifest_sha256"]==PINS[OLD] and ms["amendment_manifest_sha256"]==PINS[AMEND] and
        ms["all_selected_episodes_quarantined"]==60,"Mixed source manifest mismatch")
    s=dec(member(OLD,om,"summary.json"));need(s["selected_episodes"]==60 and s["selected_questions"]==240 and s["packet_sha256_by_role"]==PACKET,"Old lock drift")
    sl=dec(member(OLD,om,"selection_private.json"));sel={e["episode_id"]:e for e in sl}
    keys=dec(member(OLD,om,"native_keys_private.json"));need(len(sl)==len(sel)==60 and len(keys)==240,"Cohort mismatch")
    by=native_rows(member(SOURCE,sm,"annotations_private.json"))
    raw1=member(OLD,om,"review_R1_LOCAL_ONLY.html")
    e1,pre,post=parse_html(raw1,"R1",PACKET);del raw1
    q1,im1,b1,h1=bind(e1,sel,keys,by)
    raw2=member(OLD,om,"review_R2_LOCAL_ONLY.html")
    e2,_,_=parse_html(raw2,"R2",PACKET);del raw2
    q2,im2,b2,h2=bind(e2,sel,keys,by)
    need(q1==q2 and b1==b2 and h1==h2,"Review roles differ in native questions/evidence")
    del e2,im2,q2
    reviews={}
    for role in ("R1","R2"):
        raw=member(AMEND,am,role+"_original_private.json");need(sha(raw)==REVIEWS[role],"Review drift")
        r=dec(raw);need(set(r["responses"])==set(keys) and r["packet_sha256"]==PACKET[role],"Review ID mismatch")
        need(all(v["decision"] in DECISIONS for v in r["responses"].values()),"Invalid historical choice")
        reviews[role]=r
    need(reviews["R1"]["independent_human_attestation"] is True and reviews["R2"]["provenance"]=="model_assisted" and
         reviews["R2"]["independent_human_attestation"] is False,"Reviewer provenance changed")
    return q1,im1,b1,reviews,pre,post,ms
def choose(bound,a,b):
    pools={d:{g:[] for g in GROUPS} for d in DOMAINS}
    for q,(eid,d,k) in bound.items():
        x=a[q]["decision"];y=b[q]["decision"]
        if x in LABELS and x==y and x!=k:pools[d]["common_alternative"].append(q)
        elif x not in LABELS:pools[d]["human_nonletter"].append(q)
        elif x==y==k:pools[d]["native_agreement_control"].append(q)
    result={}
    for d in DOMAINS:
        for g in GROUPS:
            pool=pools[d][g];need(len(pool)>=PER,"Predeclared cell too small")
            for q in sorted(pool,key=lambda q:rank("pick",d,g,q))[:PER]:
                need(q not in result,"Duplicate selected question")
                result[q]=dict(group=g,domain=d)
    return result,{d:{g:len(pools[d][g]) for g in GROUPS} for d in DOMAINS}
def crosstab(bound,res):
    labels=LABELS+("nonletter",)
    tabs={d:{k:{x:0 for x in labels} for k in LABELS} for d in ("all",)+DOMAINS}
    for q,(_,d,k) in bound.items():
        v=res[q]["decision"];v=v if v in LABELS else "nonletter"
        for dom in ("all",d):tabs[dom][k][v]+=1
    tab=tabs["all"];orig=sum(tab[k][k] for k in LABELS)
    fits=[(sum(tab[k][v] for k,v in zip(LABELS,perm)),dict(zip(LABELS,perm))) for perm in itertools.permutations(LABELS)]
    best=max(n for n,_ in fits)
    return dict(native_to_human_choice_counts=tabs,identity_matching_questions=orig,
        best_posthoc_global_permutation_matches=best,number_of_tied_best_permutations=sum(n==best for n,_ in fits),
        posthoc_extra_matches=best-orig,permutation_applied=False)
def make_page(qs,imgs,bound,selected,pre,post):
    eps=[]
    for q in sorted(selected,key=lambda x:rank("display",x)):
        eid,_,_=bound[q];e=imgs[eid]
        eps.append(dict(episode_id=rank("single",q)[:24],width=e["width"],height=e["height"],png=e["png"],questions=[qs[q]]))
    payload=dict(role="R3",episodes=eps);pin=sha(enc(payload));payload["packet_sha256"]=pin
    j=enc(payload).decode().replace("<","\\u003c").replace("\u2028","\\u2028").replace("\u2029","\\u2029").encode()
    # Reuse the original sealed local review UI, changing only filename, schema,
    # and page title. One original question per displayed item.
    pre=pre.replace(b"BAMO blind source-quality review",b"BAMO blind diagnostic review")
    post=post.replace(b"step52b2b-human-review-v1",b"step52b2d-human-review-v1").replace(b"step52b2b_",b"step52b2d_")
    html=pre+START+j+END+post
    need(len(html)<=512*1024**2,"Review page exceeds byte cap")
    return html,pin
def prepare(auth):
    need(auth==N and not OUT.exists(),"Exact 27-question authorization required; no overwrite")
    qs,imgs,bound,reviews,pre,post,ms=load()
    a=reviews["R1"]["responses"];b=reviews["R2"]["responses"]
    tab=crosstab(bound,a)
    need(tab["identity_matching_questions"]==169,"Mixed audit native-agreement replay mismatch")
    selection,pools=choose(bound,a,b)
    actual={d:collections.Counter(v["group"] for v in selection.values() if v["domain"]==d) for d in DOMAINS}
    need(len(selection)==N and all(actual[d]=={g:PER for g in GROUPS} for d in DOMAINS),"Fixed diagnostic cells")
    html,pin=make_page(qs,imgs,bound,selection,pre,post)
    p=protocol()
    # Store original question IDs, group and old decisions locally only.
    priv={q:dict(**v,episode_id=bound[q][0],native_key=bound[q][2],R1_decision=a[q]["decision"],R2_decision=b[q]["decision"]) for q,v in selection.items()}
    s=dict(status="step52b2d_binding_passed_diagnostic_review_locked",script_sha256=own(),protocol_sha256=sha(enc(p)),
         exact_native_questions_verified=240,review_role_question_bindings_verified=480,review_role_image_rgb_bindings_verified=120,
         answer_keys_verified=240,both_role_payload_hashes_verified=True,binding_errors=0,
         diagnostic_selected_questions=N,diagnostic_distinct_existing_images=len({bound[q][0] for q in selection}),
         selection_by_domain_group=actual,eligible_cells=pools,label_mapping_diagnostic=tab,
         review_packet_sha256=pin,local_review_page_bytes=len(html),native_truth_certified=False,
         diagnostic_selection_population_inference_authorized=False,**FLAGS)
    mp=seal(OUT,{"summary.json":enc(s),"protocol.json":enc(p),"selection_private.json":enc(priv),"review_R3_LOCAL_ONLY.html":html})
    pr({**s,"diagnostic_lock_manifest_sha256":mp})
def lock_read(pin):
    m=manifest(OUT,pin);s=dec(member(OUT,m,"summary.json"));p=member(OUT,m,"protocol.json")
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(p) and dec(p)==protocol() and s["binding_errors"]==0,
         "Diagnostic lock identity mismatch")
    sel=dec(member(OUT,m,"selection_private.json"));need(len(sel)==N,"Diagnostic cohort drift")
    return s,sel
def diag_stats(sel,ans):
    def scope(ids):
        c=collections.Counter({k:0 for k in ("R3_matches_native","R3_matches_R1","R3_matches_R2","R3_nonletter","R3_letter_different_from_native","R3_distinct_from_all")})
        for q in ids:
            v=ans[q]["decision"];r=sel[q];k=r["native_key"];x=r["R1_decision"];y=r["R2_decision"]
            c["R3_matches_native"]+=v==k;c["R3_matches_R1"]+=v==x;c["R3_matches_R2"]+=v==y
            c["R3_nonletter"]+=v not in LABELS;c["R3_letter_different_from_native"]+=v in LABELS and v!=k
            c["R3_distinct_from_all"]+=v not in (k,x,y)
        return dict(questions=len(ids),**c)
    return dict(overall_outcome_conditioned=scope(list(sel)),
        by_group={g:scope([q for q,r in sel.items() if r["group"]==g]) for g in GROUPS},
        by_domain_group={d:{g:scope([q for q,r in sel.items() if r["domain"]==d and r["group"]==g]) for g in GROUPS} for d in DOMAINS})
def collect(pin,file):
    need(not RESULT.exists(),"Diagnostic already collected")
    s,sel=lock_read(pin);b=read(file);need(len(b)<=1024**2,"Review file exceeds byte cap")
    r=dec(b)
    need(r["schema"]=="step52b2d-human-review-v1" and r["role"]=="R3" and r["packet_sha256"]==s["review_packet_sha256"] and
         r["independent_human_attestation"] is True and r["complete"] is True,"Wrong/incomplete human review")
    name=r["reviewer_pseudonym"];need(isinstance(name,str) and 0<len(name.strip())<=80,"Reviewer pseudonym missing")
    am=manifest(AMEND,PINS[AMEND]);r1=dec(member(AMEND,am,"R1_original_private.json"))
    need(norm(name)!=norm(r1["reviewer_pseudonym"]),"New reviewer must differ from R1")
    ans=r["responses"];need(set(ans)==set(sel),"Incomplete question coverage")
    for v in ans.values():
        need(set(v)=={"decision","evidence"} and v["decision"] in DECISIONS and isinstance(v["evidence"],str) and
             0<len(v["evidence"].strip())<=2000 and len(v["evidence"])<=2000,"All 27 require a choice and brief evidence")
    p=protocol()
    summary=dict(status="step52b2d_targeted_adjudication_complete_diagnostic_only",script_sha256=own(),protocol_sha256=sha(enc(p)),
         diagnostic_lock_manifest_sha256=pin,human_review_sha256=sha(b),new_self_attested_human_reviewers=1,
         independent_reviewer_identity_authenticated=False,reviewed_questions=N,nonblank_evidence=N,
         exact_binding_check_passed=True,results=diag_stats(sel,ans),source_relabeling_performed=False,
         population_label_quality_estimated=False,**FLAGS)
    cp=seal(RESULT,{"summary.json":enc(summary),"protocol.json":enc(p),"review_R3_private.json":b})
    pr({**summary,"diagnostic_collect_manifest_sha256":cp})
def export(folder,pin):
    m=manifest(folder,pin);s=dec(member(folder,m,"summary.json"));p=member(folder,m,"protocol.json")
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(p) and all(s[k]==v for k,v in FLAGS.items()),"Export scope drift")
    fs={"summary.json":enc({**s,"exported_source_manifest_sha256":pin}),"protocol.json":p}
    fs["manifest.json"]=enc({k:sha(v) for k,v in fs.items()})
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in fs.items():z.writestr(k,v)
    data=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:need(z.testzip() is None and set(z.namelist())==set(fs),"ZIP guard")
    path=Path(str(folder)+"_aggregate.zip");put(path,data)
    pr(dict(status="step52b2d_aggregate_export_complete",path=str(path),archive_sha256=sha(data),aggregate_manifest_sha256=sha(fs["manifest.json"]),new_model_calls=0))
def self_test():
    # Verify all 9 outcome-conditioned cells and exact native binding failure.
    bound={};a={};b={};qs={};imgs={}
    for d in DOMAINS:
        for g in GROUPS:
            for i in range(PER):
                q=rank("synthetic",d,g,i)[:24];eid=q
                vals={"common_alternative":("B","B"),"human_nonletter":("ambiguous","A"),"native_agreement_control":("A","A")}
                x,y=vals[g];bound[q]=(eid,d,"A");a[q]={"decision":x};b[q]={"decision":y}
                qs[q]=dict(id=q,question="synthetic </script>",choices=["a","b","c","d"]);imgs[eid]=dict(width=1,height=1,png="AA==")
    sels,pool=choose(bound,a,b);need(len(sels)==27 and all(pool[d][g]==3 for d in DOMAINS for g in GROUPS),"Selection fixture")
    raw,pin=make_page(qs,imgs,bound,sels,b"<html>",b"step52b2b-human-review-v1 step52b2b_</html>")
    e,_,_=parse_html(raw,"R3",{"R3":pin});need(len(e)==27 and b"\\u003c/script>" in raw and all(g.encode() not in raw for g in GROUPS),"Packet blinding fixture")
    priv={q:{**v,"native_key":"A","R1_decision":a[q]["decision"],"R2_decision":b[q]["decision"]} for q,v in sels.items()}
    r={q:{"decision":"A"} for q in sels}
    need(diag_stats(priv,r)["by_group"]["common_alternative"]["R3_matches_native"]==9,"Diagnostic stats")
    need(crosstab(bound,a)["identity_matching_questions"]==9,"Permutation fixture")
    epi={"episode_id":"one","questions":[dict(id=str(i),question="q"+str(i),choices=["a","b","c","d"]) for i in range(4)]}
    sel={"one":dict(domain="map",source_image_id="image",question_ids=[str(i) for i in range(4)])}
    key={str(i):dict(episode_id="one",domain="map",native_key="C",native_question_id=str(i)) for i in range(4)}
    by={str(i):[dict(question="q"+str(i),data_id="image",choice_a="a",choice_b="b",choice_c="c",choice_d="d",answer="C")] for i in range(4)}
    need(len(bind([epi],sel,key,by,False)[0])==4,"Binding fixture")
    by["0"][0]["choice_a"]="changed"
    try:bind([epi],sel,key,by,False)
    except ValueError:pass
    else:raise ValueError("Native choice permutation guard failed")
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)/"s";p=seal(d,{"a":b"safe"});need(manifest(d,p)["a"]==sha(b"safe"),"Seal fixture")
        (d/"a").write_bytes(b"changed")
        try:manifest(d,p)
        except ValueError:pass
        else:raise ValueError("Tamper guard")
    pr(dict(status="step52b2d_binding_adjudication_self_test_passed",script_sha256=own(),synthetic_questions=27,exact_choice_binding_guard=True,
        stratified_diagnostic_sampling_guard=True,packet_binding_guard=True,permutation_diagnostic_only=True,seal_tamper_guard=True,**FLAGS))
def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest="cmd",required=True);s.add_parser("self-test")
    for name in ("prepare","collect","export-lock","export"):
        p=s.add_parser(name);p.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if name=="prepare":
            p.add_argument("--authorize-diagnostic-questions",required=True,type=int);p.add_argument("--confirm-local-human-review-only",action="store_true")
        elif name=="collect":
            p.add_argument("--lock-manifest",required=True);p.add_argument("--review-file",required=True,type=Path)
        else:p.add_argument("--manifest",required=True)
    x=a.parse_args()
    if x.cmd=="self-test":self_test();return
    need(x.confirm_local_noncommercial_research and os.environ.get("HF_HUB_OFFLINE")=="1","Require offline noncommercial confirmation")
    if x.cmd=="prepare":
        need(x.confirm_local_human_review_only,"Require local human-only review")
        prepare(x.authorize_diagnostic_questions)
    elif x.cmd=="collect":collect(x.lock_manifest,x.review_file)
    elif x.cmd=="export-lock":export(OUT,x.manifest)
    else:export(RESULT,x.manifest)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile) as e:sys.exit("STEP52B2D STOPPED: "+(str(e) if isinstance(e,ValueError) and not isinstance(e,json.JSONDecodeError) else type(e).__name__))
