#!/usr/bin/env python3
"""BAMO Step53A: create a frozen procedural, development-only H=4 panel.
No network, endpoint requests, source QA reads, calibration/test creation.
Run from the BAMO root with its existing Pillow environment.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import hashlib, importlib.util, io, json, platform, random, re, struct, sys, tempfile, zipfile, os
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW

BASE = Path("results/step33")
PARENT = BASE / "bamo_step52b2d_seed_binding_adjudication_collect_v1"
PARENT_SHA = "6da830a90013478adc4289ee5cd13fe5fcd3487592ba5c7e1c820d5b54cbcab8"
PARENT_PROTOCOL = "a1f7655a9cc48f7bdfccd3e3910b2429c07b8e2fb937d35bcb5283432d702a2a"
RENDERER = Path("experiments/step31/prepare_step31_context_plan_v3.py")
RENDERER_SHA = "00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594"
OUT = BASE / "bamo_step53a_programmatic_gold_development_lock_v1"
SALT = "BAMO-Step53A-procedural-development-2026-12-22-v1"
DOMAINS = ("table", "chart", "spatial_grid")
N = 20
ROWS = "ABCD"
COLS = "WXYZ"
BARS = "PQRSTU"
SHAPES = ("circle", "square", "triangle", "diamond")
COLORS = {"blue":"#2458ba", "orange":"#ee841e", "purple":"#9544ad", "green":"#258044"}
SIDE = 1024
LABELS = "ABCD"
ZERO = dict(model_calls=0, endpoint_model_calls=0, judge_calls=0, network_requests=0,
            network_downloads=0, prior_endpoint_values_read=0, source_qa_values_decoded=0,
            new_sketch_writes=0, new_calibration_episodes=0, new_test_episodes=0,
            raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
            original_results_changed=False, original_labels_changed=False, source_dataset_modified=False,
            complete_prior_exposure_certified=False, historical_independence_certified=False,
            pretraining_exposure_certified=False, historical_overlap_checked=False,
            independent_human_gold=False, real_data_qualification=False,
            large_sample_collection_authorized=False, endpoint_inference_authorized=False,
            evaluation_authorized=False, calibration_authorized=False, prospective_evidence=False,
            independent_replication=False, primary_evaluated=False, primary_positive_evidence=False,
            risk_guarantee_claimed=False, method_frozen_for_new_test=False)
PROTOCOL = dict(stage="Step53A", scope="Post-development pivot; original procedural mechanistic pilot only",
    salt=SALT, domains=list(DOMAINS), episodes_per_domain=N, H=4,
    future_endpoint_slots_ceiling=480, future_slots_authorized=0,
    parent_manifest_sha256=PARENT_SHA, predecessor_source_quality_gate_passed=False,
    prior_60_seed_episodes_remain_quarantined=True,
    scene_generation="Separate SHA256-seeded PRNG stream per episode, no source media or questions. No rejection/repair or outcome-based selection. The image renderer never receives questions.",
    query_generation="After all images have been materialized, a distinct PRNG stream creates one query of each of four fixed families per domain. Uniformly shuffle four unique options; fixed randomized within-episode order. Exact text and keys locked separately. No future query in any image.",
    table_families=["cell_value","row_max_column","column_min_row","column_membership"],
    chart_families=["bar_value","subset_max_label","subset_min_label","absolute_difference"],
    spatial_families=["cell_color","cell_shape","neighbor_shape","matching_position"],
    image_contract="Original 1024x1024 RGB PNG; pinned Step31 encode() to JPEG L=128 and M=512, quality 90. No alternate resolution in this lock.",
    truth_rule="Programmatic ground truth from stored scene values, with a second reference implementation and exact option-to-letter check. Render QA checks are still required; this is not independent human gold.",
    prompt_contract="Future endpoint input may use only the single current question, four choices and its corresponding L or M JPEG. No scene, program, key, other queries, source metadata or gold. Independent stateless requests; no prior answers.",
    pilot_rule="Diagnostic only. Keep all 60 episodes; no replacement, no expansion within this version, no calibration/test or performance claim.",
    future_cost_rule="Use actual per-slot receipt wall seconds with paid L probe, M fallback, score/selection and shared rendering costs. Serialized bytes/tokens only secondary. Invalid answers conservative; episode harm is any M-correct L-wrong routed question. No oracle as deployable policy.",
    future_signal_rule="Evaluate answer-only and available-before-M confidence signals with episode-disjoint analysis. Charge every probe and extra sample. Report direct M/L and same-cost comparators; distinguish pre-inference routing from paid cascade. Signal/cost and repeatability gates must be locked separately before any inference.",
    research_target_unchanged="At least 10% complete cost saving at episode harm risk budget 5–10% for future qualified study; 60 synthetic episodes cannot certify this, no population guarantee. No synthetic substitution for real held-out tests.",
    real_track="Visual7W candidate pending original annotation and image permission, media overlap screening, and label quality checks; not used here.",
    limitation="Procedural grammar, layout and answer priors may be exploitable. Exact scene labels do not establish model reliability or real-data generalization.",
    **ZERO)

def req(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(p):
    return sha(p.read_bytes())

def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode("utf-8")

def dump(p, obj):
    p.write_bytes(canon(obj)+b"\n")

def read(p):
    return json.loads(p.read_bytes())

def rng(salt, eid, stream):
    return random.Random(int(sha(canon([salt,eid,stream])),16))

def ids(n=N):
    return [(f"p53-{d}-{i:02d}", d) for d in DOMAINS for i in range(1,n+1)]

def scene_for(eid, domain, salt):
    r=rng(salt,eid,"scene")
    size=r.choice([30,34,38,42])
    s=dict(episode_id=eid, domain=domain, text_size=size)
    if domain=="table":
        values=r.sample(range(10,100),16)
        s["values"]=[values[i:i+4] for i in range(0,16,4)]
    elif domain=="chart":
        s["values"]=r.sample(range(10,91),6)
    elif domain=="spatial_grid":
        s["cells"]=[[dict(color=r.choice(tuple(COLORS)),shape=r.choice(SHAPES))
                     for _ in range(4)] for _ in range(4)]
    else:
        raise ValueError("Unknown task family")
    return s

def font(size):
    return ImageFont.load_default(size=size)

def center(draw, xy, value, f, fill="#182333", box=None):
    value=str(value)
    b=draw.textbbox(xy,value,font=f,anchor="mm")
    if box:
        req(box[0]<=b[0] and box[1]<=b[1] and b[2]<=box[2] and b[3]<=box[3],"Text outside its assigned cell")
    draw.text(xy,value,font=f,fill=fill,anchor="mm")

def render_scene(s):
    im=Image.new("RGB",(SIDE,SIDE),"#ffffff"); d=ImageDraw.Draw(im)
    f=font(s["text_size"]); heading=font(48)
    if s["domain"]=="table":
        center(d,(512,94),"Recorded values",heading,box=(40,30,984,155))
        left,top,step=62,182,180
        for y in range(5):
            for x in range(5):
                a,b=left+x*step,top+y*150
                rect=(a,b,a+step,b+150)
                d.rectangle(rect,fill="#e9edf4" if y==0 or x==0 else "#ffffff",outline="#596778",width=3)
                v=COLS[x-1] if y==0 and x else ROWS[y-1] if x==0 and y else s["values"][y-1][x-1] if x and y else ""
                center(d,(a+step//2,b+75),v,f,box=(a+8,b+8,a+step-8,b+142))
    elif s["domain"]=="chart":
        center(d,(512,72),"Measured values",heading,box=(25,20,999,126))
        left,right,top,bottom=112,962,140,866
        scale=(bottom-top)/100
        for tick in range(0,101,20):
            y=round(bottom-tick*scale)
            d.line((left,y,right,y),fill="#d8dfe5",width=2)
            center(d,(65,y),tick,font(28),box=(15,100,110,900))
        d.line((left,top,left,bottom,right,bottom),fill="#182333",width=4)
        for i,v in enumerate(s["values"]):
            x=left+round((i+.5)*(right-left)/6)
            y=round(bottom-v*scale)
            d.rectangle((x-40,y,x+40,bottom-2),fill="#316aa4",outline="#1e4d76",width=2)
            center(d,(x,y-28),v,f,box=(x-68,max(94,y-60),x+68,y-4))
            center(d,(x,bottom+48),BARS[i],f,box=(x-68,bottom+5,x+68,970))
    else:
        center(d,(512,77),"Shape grid",heading,box=(30,20,994,130))
        left,top,step=140,172,190
        for c in range(4):
            center(d,(left+c*step+step//2,top-35),c+1,f,box=(left+c*step,top-65,left+(c+1)*step,top-6))
        for row in range(4):
            center(d,(left-50,top+row*step+step//2),ROWS[row],f,box=(20,top+row*step,130,top+(row+1)*step))
            for c in range(4):
                a,b=left+c*step,top+row*step
                d.rectangle((a,b,a+step,b+step),outline="#697586",width=3)
                x,y=a+step//2,b+step//2
                cell=s["cells"][row][c]; color=COLORS[cell["color"]]
                z=57; kind=cell["shape"]
                if kind=="circle": d.ellipse((x-z,y-z,x+z,y+z),fill=color)
                elif kind=="square": d.rectangle((x-z,y-z,x+z,y+z),fill=color)
                elif kind=="triangle": d.polygon([(x,y-z),(x-z,y+z),(x+z,y+z)],fill=color)
                elif kind=="diamond": d.polygon([(x,y-z),(x-z,y),(x,y+z),(x+z,y)],fill=color)
                else: raise ValueError("Unknown shape")
    buf=io.BytesIO(); im.save(buf,format="PNG",compress_level=6)
    return buf.getvalue()

def load_renderer():
    req(PILLOW=="13.0.0", "Pillow 13.0.0 required for fixed rendering (actual "+PILLOW+"); do not auto-install or change renderer")
    req(RENDERER.is_file() and digest(RENDERER)==RENDERER_SHA,"Pinned Step31 renderer missing or changed")
    spec=importlib.util.spec_from_file_location("step53a_pinned_render",RENDERER)
    req(spec is not None and spec.loader is not None,"Could not load renderer")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod.encode

def media(s, encode):
    raw=render_scene(s)
    with Image.open(io.BytesIO(raw)) as im:
        req(im.size==(SIDE,SIDE) and im.mode=="RGB","Unexpected original format")
        fp=sha(b"RGBv1\0"+struct.pack(">QQ",SIDE,SIDE)+im.tobytes())
    exp=dict(bytes=len(raw),raw_sha256=sha(raw),rgb_sha256=fp,width=SIDE,height=SIDE)
    lev=encode(raw,exp)
    req(set(lev)=={"L","M"} and lev["L"]!=lev["M"],"Invalid or aliased representations")
    for k,size in (("L",128),("M",512)):
        with Image.open(io.BytesIO(lev[k])) as im:
            req(im.format=="JPEG" and im.size==(size,size),"Incorrect pinned representation")
            im.load()
    return raw,lev,exp

def cell(s, i):
    return s["cells"][i//4][i%4]

def position(i):
    return ROWS[i//4]+str(i%4+1)

def truth(s,p):
    op=p["op"]
    if op=="cell_value": return str(s["values"][p["r"]][p["c"]])
    if op=="row_max_column": return COLS[max(range(4),key=lambda i:s["values"][p["r"]][i])]
    if op=="column_min_row": return ROWS[min(range(4),key=lambda i:s["values"][i][p["c"]])]
    if op=="column_membership":
        members={str(row[p["c"]]) for row in s["values"]}
        hits=members.intersection(p["candidate_values"]);req(len(hits)==1,"Column membership not unique")
        return next(iter(hits))
    if op=="bar_value": return str(s["values"][p["i"]])
    if op in ("subset_max_label","subset_min_label"):
        f=max if op=="subset_max_label" else min
        return BARS[f(p["indices"],key=lambda i:s["values"][i])]
    if op=="absolute_difference":return str(abs(s["values"][p["a"]]-s["values"][p["b"]]))
    if op=="cell_color":return cell(s,p["i"])["color"]
    if op=="cell_shape":return cell(s,p["i"])["shape"]
    if op=="neighbor_shape":
        i=p["i"]; j=i+{"left":-1,"right":1,"above":-4,"below":4}[p["direction"]]
        req(0<=j<16 and (abs(j%4-i%4)==1 and j//4==i//4 if p["direction"] in ("left","right") else j%4==i%4),"Invalid neighbor")
        return cell(s,j)["shape"]
    if op=="matching_position":
        matches=[position(i) for i in p["indices"] if cell(s,i)==p["target"]]
        req(len(matches)==1,"Ambiguous matching position")
        return matches[0]
    raise ValueError("Unknown query op")

def reference(s,p):
    """Independent direct enumeration, not the primary argmin/argmax code."""
    op=p["op"]; v=s.get("values")
    if op=="cell_value": return str(dict(zip((a+b for a in ROWS for b in COLS),sum(v,[])))[ROWS[p["r"]]+COLS[p["c"]]])
    if op=="row_max_column": return sorted(zip(v[p["r"]],COLS))[-1][1]
    if op=="column_min_row":return sorted((row[p["c"]],ROWS[i]) for i,row in enumerate(v))[0][1]
    if op=="column_membership":
        col=list(zip(*v))[p["c"]]
        return next(x for x in p["candidate_values"] if int(x) in col)
    if op=="bar_value":return str(dict(zip(BARS,v))[BARS[p["i"]]])
    if op in ("subset_max_label","subset_min_label"):
        vals=sorted((v[i],BARS[i]) for i in p["indices"])
        return vals[-1 if op=="subset_max_label" else 0][1]
    if op=="absolute_difference":
        a,b=sorted((v[p["a"]],v[p["b"]]))
        return str(b-a)
    g={position(4*r+c):x for r,row in enumerate(s.get("cells",[])) for c,x in enumerate(row)}
    if op in ("cell_shape","cell_color"):return g[position(p["i"])][op.split("_")[1]]
    if op=="neighbor_shape":
        dr,dc={"left":(0,-1),"right":(0,1),"above":(-1,0),"below":(1,0)}[p["direction"]]
        rr,cc=divmod(p["i"],4);return g[ROWS[rr+dr]+str(cc+dc+1)]["shape"]
    if op=="matching_position":
        return next(k for k,x in g.items() if k in [position(i) for i in p["indices"]] and x==p["target"])
    raise ValueError("Unknown reference query")

def queries(s,salt):
    r=rng(salt,s["episode_id"],"queries")
    entries=[]
    def add(q, p, candidates):
        correct=truth(s,p)
        req(correct==reference(s,p),"Independent reference mismatch")
        candidates=list(map(str,candidates))
        req(len(candidates)==len(set(candidates))==4 and candidates.count(correct)==1,"Choice uniqueness or key mismatch")
        r.shuffle(candidates)
        entries.append((q,p,candidates,LABELS[candidates.index(correct)]))
    v=s.get("values")
    if s["domain"]=="table":
        row,col=r.randrange(4),r.randrange(4); target=v[row][col]
        add(f"What value is in row {ROWS[row]}, column {COLS[col]}?",dict(op="cell_value",r=row,c=col),
            [target]+r.sample([x for rr in v for x in rr if x!=target],3))
        row=r.randrange(4)
        add(f"Which column has the largest value in row {ROWS[row]}?",dict(op="row_max_column",r=row),COLS)
        col=r.randrange(4)
        add(f"Which row has the smallest value in column {COLS[col]}?",dict(op="column_min_row",c=col),ROWS)
        col=r.randrange(4)
        cand=[str(r.choice([rr[col] for rr in v]))]+[str(x) for x in r.sample([rr[c] for rr in v for c in range(4) if c!=col],3)]
        add(f"Which of these numbers appears in column {COLS[col]}?",dict(op="column_membership",c=col,candidate_values=cand.copy()),cand)
    elif s["domain"]=="chart":
        i=r.randrange(6)
        add(f"What is the value of bar {BARS[i]}?",dict(op="bar_value",i=i),[v[i]]+r.sample([x for x in v if x!=v[i]],3))
        for op,word in [("subset_max_label","largest"),("subset_min_label","smallest")]:
            ix=sorted(r.sample(range(6),4))
            add(f"Among bars {', '.join(BARS[i] for i in ix)}, which has the {word} value?",dict(op=op,indices=ix),[BARS[i] for i in ix])
        a,b=sorted(r.sample(range(6),2)); val=abs(v[a]-v[b])
        # Same observable numeric scale; no forced symmetric/middle answer.
        pool=sorted({abs(x-y) for x in v for y in v if x!=y}-{val})
        req(len(pool)>=3,"Insufficient distinct difference distractors")
        add(f"What is the absolute difference between the values of bars {BARS[a]} and {BARS[b]}?",dict(op="absolute_difference",a=a,b=b),[val]+r.sample(pool,3))
    else:
        i=r.randrange(16)
        add(f"What color is the shape at cell {position(i)}?",dict(op="cell_color",i=i),COLORS)
        i=r.randrange(16)
        add(f"What shape is at cell {position(i)}?",dict(op="cell_shape",i=i),SHAPES)
        neighbors=[(i,d) for i in range(16) for d,ok in (
            ("left",i%4>0),("right",i%4<3),("above",i//4>0),("below",i//4<3)) if ok]
        i,direction=r.choice(neighbors)
        relation=direction+" of" if direction in ("left","right") else direction
        add(f"What is the shape in the cell immediately {relation} cell {position(i)}?",dict(op="neighbor_shape",i=i,direction=direction),SHAPES)
        i=r.randrange(16); target=cell(s,i)
        other=[j for j in range(16) if cell(s,j)!=target]
        req(len(other)>=3,"Insufficient unambiguous spatial choices")
        ix=sorted([i]+r.sample(other,3))
        add(f"Which of these cells contains a {target['color']} {target['shape']}?",dict(op="matching_position",target=dict(target),indices=ix),[position(j) for j in ix])
    r.shuffle(entries)
    items=[];keys=[]
    for j,(q,p,opts,key) in enumerate(entries,1):
        qid=f"{s['episode_id']}-q{j}"
        items.append(dict(question_id=qid,episode_id=s["episode_id"],position=j,question=q,choices=dict(zip(LABELS,opts))))
        keys.append(dict(question_id=qid,episode_id=s["episode_id"],program=p,answer=key,answer_text=opts[LABELS.index(key)]))
    req(len(items)==4 and len({x["question"] for x in items})==4,"Duplicate query or incorrect H")
    return items,keys

def manifest_write(d):
    m={p.name:digest(p) for p in sorted(d.iterdir()) if p.name!="manifest.json"}
    dump(d/"manifest.json",m)
    return digest(d/"manifest.json")

def verify(d,pin,byte_only=False):
    req(re.fullmatch(r"[0-9a-f]{64}",pin) is not None,"Manifest SHA256 required")
    req(d.is_dir() and not d.is_symlink(),"Missing or symlink output directory")
    mp=d/"manifest.json"
    req(mp.is_file() and not mp.is_symlink() and digest(mp)==pin,"Manifest pin mismatch")
    m=read(mp)
    req(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir() if p.name!="manifest.json"},"Manifest coverage mismatch")
    for name,h in m.items():
        req(Path(name).name==name and name not in (".","..","manifest.json"),"Unsafe member")
        f=d/name
        req(f.is_file() and not f.is_symlink() and digest(f)==h,"Member mismatch: "+name)
    if not byte_only:
        req(read(d/"summary.json")["protocol_sha256"]==digest(d/"protocol.json"),"Summary-protocol mismatch")
    return m

def check_parent(pin):
    req(pin==PARENT_SHA,"Unexpected predecessor manifest pin")
    mp=PARENT/"manifest.json"
    req(mp.is_file() and not mp.is_symlink() and digest(mp)==pin,"Predecessor manifest mismatch")
    m=read(mp)
    # Only summary and protocol are read. No per-item reviewer rows or endpoint values.
    for n in ("summary.json","protocol.json"):
        p=PARENT/n;req(p.is_file() and not p.is_symlink() and m.get(n)==digest(p),"Predecessor member mismatch: "+n)
    s=read(PARENT/"summary.json")
    req(digest(PARENT/"protocol.json")==PARENT_PROTOCOL and s["protocol_sha256"]==PARENT_PROTOCOL,"Predecessor protocol mismatch")
    req(s["status"]=="step52b2d_targeted_adjudication_complete_diagnostic_only" and s["reviewed_questions"]==27 and s["exact_binding_check_passed"] is True,"Predecessor diagnostic incomplete")
    req(s["all_prior_60_episodes_still_quarantined"] is True and s["source_quality_gate_passed"] is False and s["original_labels_changed"] is False,"Predecessor quarantine or failure not preserved")
    return pin

def make_panel(d,n,salt,encode,*,fixture=False):
    req(not d.exists(),"Output exists; no overwrite")
    d.mkdir(mode=0o700,parents=False)
    scenes=[];index=[];seen={k:set() for k in ("raw","rgb","L","M")}
    counts=Counter()
    # Render every scene before deriving the first query.
    for eid,domain in ids(n):
        s=scene_for(eid,domain,salt);scenes.append(s)
        raw,lev,exp=media(s,encode)
        hashes=dict(raw=exp["raw_sha256"],rgb=exp["rgb_sha256"],L=sha(lev["L"]),M=sha(lev["M"]))
        for k,h in hashes.items():
            req(h not in seen[k],"Duplicate generated representation; stop, do not replace")
            seen[k].add(h)
        names=dict(raw=eid+".png",L=eid+"_L.jpg",M=eid+"_M.jpg")
        for k,data in (("raw",raw),("L",lev["L"]),("M",lev["M"])):
            (d/names[k]).write_bytes(data);counts[k]+=len(data)
        index.append(dict(episode_id=eid,domain=domain,files=names,sha256=hashes,
                          bytes=dict(raw=len(raw),L=len(lev["L"]),M=len(lev["M"]))))
    items=[];keys=[];families=Counter()
    for s in scenes:
        q,k=queries(s,salt);items.extend(q);keys.extend(k)
        families.update(x["program"]["op"] for x in k)
    req(len(items)==len(keys)==len(scenes)*4 and len({q["question_id"] for q in items})==len(items),"Invalid question count")
    # Independently shuffle endpoint question order without exposing key or scenes.
    rng(salt,"panel","question_order").shuffle(items)
    dump(d/"media_index.json",index);dump(d/"questions.json",items)
    dump(d/"private_scenes.json",scenes);dump(d/"private_gold.json",keys)
    p=dict(PROTOCOL,salt=salt,episodes_per_domain=n,fixture=fixture)
    dump(d/"protocol.json",p)
    # Fixed contact sheet (first two per domain, native downscaled preview, exact M and L).
    # Local visual inspection only; never included in aggregate export.
    panels=[x for x in index if int(x["episode_id"].rsplit("-",1)[1])<=2]
    thumb=256; cellw=290; rowh=344
    sheet=Image.new("RGB",(cellw*3,rowh*len(panels)),"white");draw=ImageDraw.Draw(sheet)
    for ri,x in enumerate(panels):
        for ci,k in enumerate(("raw","M","L")):
            with Image.open(d/x["files"][k]) as im:
                im=im.convert("RGB")
                if k=="L": im=im.resize((thumb,thumb),Image.Resampling.NEAREST)
                else: im.thumbnail((thumb,thumb),Image.Resampling.LANCZOS)
                sheet.paste(im,(ci*cellw+16,ri*rowh+48))
            draw.text((ci*cellw+12,ri*rowh+12),x["episode_id"]+" "+k,font=font(16),fill="black")
    sheet.save(d/"private_render_preview.png")
    summary=dict(status="step53a_programmatic_gold_development_locked_visual_review_pending",
        script_sha256=digest(Path(__file__)),protocol_sha256=digest(d/"protocol.json"),
        predecessor_manifest_sha256=PARENT_SHA,predecessor_source_quality_gate_passed=False,
        prior_60_seed_episodes_remain_quarantined=True,development_only=True,
        fixture=fixture,pillow_version=PILLOW,python_version=platform.python_version(),
        renderer_sha256=RENDERER_SHA,episodes=len(scenes),by_domain=dict(Counter(s["domain"] for s in scenes)),
        questions=len(items),H=4,future_endpoint_slots_ceiling=len(items)*2,future_endpoint_slots_authorized=0,
        exact_program_reference_agreement=len(keys),unique_image_fingerprints={k:len(v) for k,v in seen.items()},
        option_label_counts=dict(Counter(x["answer"] for x in keys)),
        question_families=dict(families),payload_bytes=dict(counts),L_to_M_payload_ratio=counts["L"]/counts["M"],
        rendered_before_questions=True,question_order_sha256=digest(d/"questions.json"),
        private_gold_sha256=digest(d/"private_gold.json"),private_scene_sha256=digest(d/"private_scenes.json"),
        constructed_labels_not_human_gold=True,visual_render_review_completed=False,
        predeclared_preview_episodes=len(panels),no_replacement=True,no_further_expansion=True,**ZERO)
    dump(d/"summary.json",summary)
    pin=manifest_write(d)
    return summary,pin

def replay(d,pin,encode):
    verify(d,pin)
    s=read(d/"summary.json");p=read(d/"protocol.json")
    req(s["script_sha256"]==digest(Path(__file__)) and s["pillow_version"]==PILLOW and s["renderer_sha256"]==RENDERER_SHA,"Script or environment changed")
    req(p==dict(PROTOCOL,salt=p["salt"],episodes_per_domain=p["episodes_per_domain"],fixture=p["fixture"]),"Protocol changed")
    n=p["episodes_per_domain"];salt=p["salt"]
    scenes=read(d/"private_scenes.json"); index=read(d/"media_index.json")
    req(scenes==[scene_for(e,dom,salt) for e,dom in ids(n)],"Scene replay mismatch")
    items=[];keys=[]
    for scene,x in zip(scenes,index,strict=True):
        req(scene["episode_id"]==x["episode_id"] and scene["domain"]==x["domain"],"Scene-media join mismatch")
        raw,lev,exp=media(scene,encode)
        req(raw==(d/x["files"]["raw"]).read_bytes() and all(lev[k]==(d/x["files"][k]).read_bytes() for k in ("L","M")),"Render replay mismatch")
        req(x["sha256"]==dict(raw=exp["raw_sha256"],rgb=exp["rgb_sha256"],L=sha(lev["L"]),M=sha(lev["M"])),"Fingerprint replay mismatch")
        q,k=queries(scene,salt);items.extend(q);keys.extend(k)
    rng(salt,"panel","question_order").shuffle(items)
    req(items==read(d/"questions.json") and keys==read(d/"private_gold.json"),"Question or gold replay mismatch")
    req(s["questions"]==len(items) and s["episodes"]==len(scenes),"Panel summary mismatch")
    return s

def expect_stop(f):
    try: f()
    except ValueError: return
    raise AssertionError("Expected guard rejection")

def self_test():
    encode=load_renderer()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/"fixture"
        s,pin=make_panel(d,2,SALT+"-SELFTEST-NOT-REAL-PANEL",encode,fixture=True)
        req(s["episodes"]==6 and s["questions"]==24 and s["exact_program_reference_agreement"]==24,"Synthetic fixture count mismatch")
        replay(d,pin,encode)
        expect_stop(lambda:make_panel(d,2,SALT+"-fixture",encode,fixture=True))
        expect_stop(lambda:verify(d,"0"*64))
        g=d/"private_gold.json"; original=g.read_bytes();g.write_bytes(original+b" ")
        expect_stop(lambda:verify(d,pin));g.write_bytes(original)
        verify(d,pin)
    print(json.dumps(dict(status="step53a_programmatic_gold_self_test_passed",
       script_sha256=digest(Path(__file__)),renderer_sha256=RENDERER_SHA,fixture_episodes=6,
       fixture_questions=24,exact_reference_agreement=24,separate_scene_query_rng=True,
       pinned_resolution_render_verified=True,deterministic_replay=True,tamper_guard=True,
       no_overwrite_guard=True,real_pilot_opened=False,**ZERO),indent=2))

def build(args):
    req(args.confirm_original_procedural_development_only and args.confirm_local_noncommercial_research,
        "Explicit procedural development and local research confirmation required")
    req(args.authorize_development_episodes==60,"Exactly 60 development episodes required; no expansion")
    check_parent(args.diagnostic_collect_manifest)
    req(not OUT.exists(),"Output already exists; verify sealed output instead of overwriting")
    encode=load_renderer()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    # Generate in a temporary sibling; a failure cannot masquerade as a valid lock.
    with tempfile.TemporaryDirectory(prefix=".step53a-stage-",dir=OUT.parent) as td:
        d=Path(td)/"panel";s,pin=make_panel(d,N,SALT,encode)
        replay(d,pin,encode)
        req(not OUT.exists(),"Output appeared during generation; stop")
        d.rename(OUT)
    print(json.dumps(dict(s,development_lock_manifest_sha256=pin,output=str(OUT)),indent=2))

def validate_current(args):
    verify(OUT,args.lock_manifest)
    req(read(OUT/"protocol.json")==dict(PROTOCOL,salt=SALT,episodes_per_domain=N,fixture=False),"Production protocol mismatch")
    return replay(OUT,args.lock_manifest,load_renderer())

def export(args):
    req(args.confirm_local_noncommercial_research,"Local research confirmation required")
    s=validate_current(args)
    path=OUT.parent/(OUT.name+"_aggregate.zip")
    req(not path.exists(),"Aggregate already exists; no overwrite")
    # Export protocol and aggregate summary ONLY; no item rows, images, prompts or keys.
    summary=dict(s,exported_source_manifest_sha256=args.lock_manifest)
    data={"summary.json":canon(summary)+b"\n","protocol.json":(OUT/"protocol.json").read_bytes()}
    data["manifest.json"]=canon({k:sha(v) for k,v in data.items()})+b"\n"
    with path.open("xb") as f, zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in data.items(): z.writestr(k,v)
    print(json.dumps(dict(status="step53a_aggregate_export_complete",path=str(path),archive_sha256=digest(path),
        aggregate_manifest_sha256=sha(data["manifest.json"]),development_lock_manifest_sha256=args.lock_manifest,
        **ZERO),indent=2))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    sub=a.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    b=sub.add_parser("build")
    b.add_argument("--diagnostic-collect-manifest",required=True)
    b.add_argument("--authorize-development-episodes",type=int,required=True)
    b.add_argument("--confirm-original-procedural-development-only",action="store_true")
    b.add_argument("--confirm-local-noncommercial-research",action="store_true")
    for cmd in ("verify","export"):
        s=sub.add_parser(cmd);s.add_argument("--lock-manifest",required=True)
        if cmd=="export":s.add_argument("--confirm-local-noncommercial-research",action="store_true")
    args=a.parse_args()
    try:
        if args.cmd=="self-test":self_test()
        elif args.cmd=="build":build(args)
        elif args.cmd=="verify":
            s=validate_current(args);print(json.dumps(dict(status="step53a_development_lock_replay_verified",
                development_lock_manifest_sha256=args.lock_manifest,episodes=s["episodes"],questions=s["questions"],
                exact_program_reference_agreement=s["exact_program_reference_agreement"],**ZERO),indent=2))
        else: export(args)
    except (ValueError,KeyError,TypeError,OSError,AssertionError) as e:
        print("STEP53A STOPPED: "+str(e),file=sys.stderr);return 1
    return 0
if __name__=="__main__": sys.exit(main())
