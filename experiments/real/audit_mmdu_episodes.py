"""Audit MMDU dialogue cutoffs without images, VLM calls, or future-label features."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

INTRO = re.compile(r'\bImage\s*(\d+)\s*:\s*<ImageHere>', re.I)
MARKER = re.compile(r'<\s*ImageHere\s*>|<\s*image(?:[-_ ]?\d+)?\s*>', re.I)
REF = re.compile(r'\bimages?\s*[-_ ]?(\d+)\b', re.I)


def image_refs(text):
    return sorted({int(x) for x in REF.findall(text)})


def parse(row):
    paths = row['image']
    turns = row['conversations']
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        raise ValueError('invalid_image_paths')
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate_image_paths')
    if not isinstance(turns, list) or not turns or len(turns) % 2:
        raise ValueError('invalid_turn_count')
    seen, pairs = 0, []
    for i in range(0, len(turns), 2):
        u, a = turns[i:i+2]
        if u.get('from') != 'user' or a.get('from') != 'assistant':
            raise ValueError('unexpected_roles')
        q, r = u['value'], a['value']
        if not isinstance(q, str) or not isinstance(r, str) or not r.strip():
            raise ValueError('invalid_text')
        intro = [int(x) for x in INTRO.findall(q)]
        if len(MARKER.findall(q)) != len(intro) or MARKER.search(r):
            raise ValueError('unrecognized_image_marker')
        if intro != list(range(seen+1, seen+1+len(intro))):
            raise ValueError('nonsequential_image_introduction')
        seen += len(intro)
        if seen > len(paths):
            raise ValueError('too_many_image_markers')
        q = INTRO.sub(lambda m: f'Image{m.group(1)}:', q).strip()
        if not q:
            raise ValueError('empty_question')
        refs = image_refs(q)
        pairs.append(dict(turn=i//2+1, introduced=intro, seen=seen,
                          question=q, answer=r, explicit_refs=refs))
    if seen != len(paths):
        raise ValueError('image_count_mismatch')
    return paths, pairs


def choose(row, min_images, max_images, min_history, min_future):
    paths, pairs = parse(row)
    for cut in range(min_history, len(pairs)):
        n = pairs[cut-1]['seen']
        if not min_images <= n <= max_images:
            continue
        end = cut
        while end < len(pairs) and not pairs[end]['introduced']:
            end += 1
        if end-cut < min_future:
            continue
        prefix = pairs[:cut]
        future = pairs[cut:end]
        if any(any(j < 1 or j > n for j in p['explicit_refs']) for p in future):
            continue
        if any(any(j < 1 or j > p['seen'] for j in p['explicit_refs']) for p in prefix):
            continue
        ident = str(row['id'])
        memory = [dict(image_id=i+1, path=paths[i], introduced_turn=next(p['turn'] for p in prefix if i+1 in p['introduced'])) for i in range(n)]
        obs = dict(episode_id=ident, cutoff_turn=cut, memories=memory,
                   history=[{k:p[k] for k in ('turn','question','answer','introduced')} for p in prefix])
        targets = dict(episode_id=ident, queries=[{k:p[k] for k in ('turn','question','answer','explicit_refs')} for p in future])
        return obs, targets
    return None


def audit(rows, args):
    ids = set(); observations=[]; targets=[]; skips=Counter()
    for row in rows:
        if not isinstance(row, dict) or 'id' not in row:
            raise ValueError('Missing dialogue id')
        ident = str(row['id'])
        if ident in ids:
            raise ValueError(f'Duplicate dialogue id: {ident}')
        ids.add(ident)
        try:
            result = choose(row,args.min_images,args.max_images,args.min_history,args.min_future)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            skips[str(exc)] += 1
            continue
        if result is None:
            skips['no_eligible_cutoff'] += 1
        else:
            o,t=result; observations.append(o); targets.append(t)
    histogram=Counter(len(o['memories']) for o in observations)
    query_histogram=Counter(len(t['queries']) for t in targets)
    ref_histogram=Counter(len(q['explicit_refs']) for t in targets for q in t['queries'])
    owners={}; shared=set(); parent={o['episode_id']:o['episode_id'] for o in observations}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for o in observations:
        i=o['episode_id']
        for m in o['memories']:
            p=m['path']
            if p in owners:
                shared.add(p); parent[root(i)]=root(owners[p])
            else:
                owners[p]=i
    for o in observations:
        o['path_group']=root(o['episode_id'])
    stats=dict(dialogues=len(rows),eligible=len(observations),skips=dict(skips),
               memory_histogram=dict(sorted(histogram.items())),query_histogram=dict(sorted(query_histogram.items())),
               future_queries=sum(len(t['queries']) for t in targets),explicit_reference_histogram=dict(sorted(ref_histogram.items())),
               shared_image_paths=len(shared),path_groups=len({o['path_group'] for o in observations}))
    return observations,targets,stats


def self_test():
    from types import SimpleNamespace
    def p(q,a='answer'):
        return [dict(**{'from':'user','value':q}),dict(**{'from':'assistant','value':a})]
    row=dict(id=1,image=['a','b','c','d'],conversations=p('Image1: <ImageHere>. Image2: <ImageHere>. First?')+p('Image3: <ImageHere>. Next?')+p('Compare Image1 and Image3','future-only')+p('What color?')+p('Image2?')+p('Image4: <ImageHere>. Last?'))
    args=SimpleNamespace(min_images=3,max_images=8,min_history=2,min_future=3)
    o,t,s=audit([row],args)
    assert s['eligible']==1 and s['future_queries']==3 and len(o[0]['memories'])==3
    assert 'future-only' not in json.dumps(o) and t[0]['queries'][0]['explicit_refs']==[1,3]
    bad=dict(row,id=2, image=['a','b','c'])
    assert audit([bad],args)[2]['eligible']==0
    row2=dict(row,id=3)
    assert audit([row,row2],args)[2]['path_groups']==1
    print('Self-test passed: chronological cutoffs, future isolation, marker validation, shared paths.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/mmdu/benchmark.json'))
    p.add_argument('--output',type=Path,default=Path('data/mmdu/audit'))
    p.add_argument('--min-images',type=int,default=3); p.add_argument('--max-images',type=int,default=8)
    p.add_argument('--min-history',type=int,default=2); p.add_argument('--min-future',type=int,default=3)
    p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not 1<=args.min_images<=args.max_images or min(args.min_history,args.min_future)<1:
        p.error('Invalid cutoff settings')
    raw=args.input.read_bytes(); rows=json.loads(raw)
    if not isinstance(rows,list):
        raise ValueError('Expected a JSON array of dialogues')
    o,t,s=audit(rows,args)
    s.update(input=str(args.input),sha256=hashlib.sha256(raw).hexdigest(),min_images=args.min_images,max_images=args.max_images,min_history=args.min_history,min_future=args.min_future,selection='first eligible chronological cutoff; future window ends before next image introduction; audit only')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,data in [('observations',o),('future_queries',t),('summary',s)]:
        (args.output/f'{name}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print('MMDU EPISODE AUDIT (metadata only; development feasibility)')
    print(json.dumps(s,indent=2)); print(f'Saved: {args.output}')

if __name__=='__main__':
    main()
