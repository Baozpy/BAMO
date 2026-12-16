#!/usr/bin/env python3
"""Step38C. Exploratory randomization diagnostics on the existing Step38B folds.
Python 3.9+ standard library. Run from BAMO with self-test or audit.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
from random import Random
import tempfile
from types import SimpleNamespace

PARENT = '67360f5a740ea6e71ede83c49b99f30a691f246034fed727fb9bd12c6e165596'
SCRIPT = 'd01fa30d6c9ed67cacb5c66691e39bb5cb4e21e00a1890d5ac024502c203b80f'
BASE = Path('results/step33')
SRC = BASE / 'yanami_step38b_prewrite_routing_v1'
DEST = BASE / 'yanami_step38c_routing_null_v1'
SEED, DRAWS = 20261216, 100000
pop = getattr(int, 'bit_count', lambda x: bin(x).count('1'))
PLAN = {
    'scope': 'Post hoc exploration on the 40 previously observed Step35 dialogues. One gain per dialogue, no repeated budgets.',
    'statistic': 'Net correct questions relative to always D. Higher favors S routing. Both inclusive tails reported separately.',
    'fixed_count': 'Uniform subsets with the observed S count, independent of outcomes. Descriptive only. No fixed byte constraint.',
    'permutation': 'Assume gains exchangeable across all feature rows given counts. Uniformly reassign 7 positive and 4 negative gains. Recompute all fold decisions. Monte Carlo tails use add-one correction.',
    'conditional': 'Keep the 11 discordant locations fixed. Assume signs exchangeable there given counts. Exhaust all 330 assignments and recompute all decisions.',
    'routing': 'Original Step38B leave-one-out midranks and tie-inclusive neighbor sets. Only features determine neighbors. Zero net selects D.',
    'limits': 'Reference distributions under assumptions, no causal or prospective claim. Fold-specific S counts vary across draws. No cost matching in either refit. Automatic labels. No tuning or rule reversal.',
    'seed': SEED, 'draws': DRAWS
}

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return sha256(data).hexdigest()

def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()

def read(path, pin):
    check(path.is_file() and not path.is_symlink(), 'Missing or unsafe file ' + str(path))
    data = path.read_bytes()
    check(sha(data) == pin, 'SHA256 mismatch ' + str(path))
    return data

def routing():
    path = Path(__file__).resolve().with_name('audit_step38b_prewrite_routing.py')
    scope = {'__name__': 'pinned38b', '__file__': str(path)}
    exec(compile(read(path, SCRIPT), str(path), 'exec'), scope)
    return SimpleNamespace(route=scope['route'], plan=scope['PLAN'])

def inputs(root, b):
    src = root / SRC
    check(src.is_dir() and not src.is_symlink(), 'Step38B directory required')
    hashes = json.loads(read(src / 'manifest.json', PARENT))
    check(set(hashes) == {'summary.json', 'protocol.json', 'folds_private.json', 'misses_private.json'}, 'Unexpected manifest')
    def load(name):
        return json.loads(read(src / name, hashes[name]))
    check(load('protocol.json') == b.plan, 'Protocol differs')
    s, folds = load('summary.json'), load('folds_private.json')
    check(s['script_sha256'] == SCRIPT and s['status'] == 'step38b_prewrite_routing_exploratory_complete', 'Source mismatch')
    check(len(folds) == len({f['episode'] for f in folds}) == 40, 'Expected 40 components')
    check(all(len(f['features']) == 2 and all(type(x) is int and x >= 0 for x in f['features']) for f in folds), 'Invalid features')
    return s, folds

def graph(b, features):
    # The pinned rule returns the SUM of the neighbor labels. One distinct
    # power of two per training row recovers the exact label-independent set.
    masks = []
    for i, x in enumerate(features):
        train = [(t, 1 << j) for j, t in enumerate(features) if i != j]
        _, k, mask = b.route(x, train)
        check(pop(mask) == k and not mask & (1 << i), 'Neighbor reconstruction failed')
        masks.append(mask)
    return masks

def split(y):
    return tuple(sum(1 << i for i,v in enumerate(y) if v == z) for z in (1, -1))

def refit(masks, pos, neg):
    seen = 0
    for i, m in enumerate(masks):
        if pop(m & pos) > pop(m & neg):
            seen |= 1 << i
    return pop(seen & pos) - pop(seen & neg), pop(seen)

def distribution(p, m, z, k):
    # Signed gain from k locations sampled without replacement.
    hist = Counter()
    for a in range(min(k, p)+1):
        for b in range(min(k-a, m)+1):
            t = k-a-b
            if 0 <= t <= z:
                hist[a-b] += comb(p,a)*comb(m,b)*comb(z,t)
    check(sum(hist.values()) == comb(p+m+z,k), 'Combinatorial normalization')
    return hist

def avg(hist):
    return Fraction(sum(v*c for v,c in hist.items()), sum(hist.values()))

def rnd(x):
    return round(float(x), 9)

def tails(hist, obs, mc=False):
    n = sum(hist.values())
    le = sum(c for v,c in hist.items() if v <= obs)
    ge = sum(c for v,c in hist.items() if v >= obs)
    adj = int(mc)
    return dict(assignments=n, mean_gain=rnd(avg(hist)), count_le=le, count_ge=ge,
                lower_tail=rnd(Fraction(le+adj,n+adj)), upper_tail=rnd(Fraction(ge+adj,n+adj)))

def analytic(masks, p, m):
    n = len(masks)
    z = n-p-m
    e_gain = e_count = Fraction(0)
    detail = {}
    for k, freq in sorted(Counter(map(pop, masks)).items()):
        rates = {}
        for own, num in [(1,p),(-1,m),(0,z)]:
            if num == 0:
                continue
            h = distribution(p-(own==1),m-(own==-1),z-(own==0),k)
            q = Fraction(sum(c for g,c in h.items() if g>0),sum(h.values()))
            rates[str(own)] = rnd(q)
            e_count += freq * q * num / n
            e_gain += freq * q * num * own / n
        detail[str(k)] = dict(folds=freq, probability_S_by_heldout_delta=rates)
    return e_gain, e_count, detail

def sign_null(masks, active, p):
    union = sum(1 << i for i in active)
    result = Counter()
    for ids in combinations(active,p):
        pos = sum(1 << i for i in ids)
        result[refit(masks,pos,union ^ pos)] += 1
    check(sum(result.values()) == comb(len(active),p), 'Sign enumeration')
    return result

def permute(masks, p, m, draws):
    rng = Random(SEED)
    ids = range(len(masks))
    flags = [1 << i for i in ids]
    result = Counter()
    for _ in range(draws):
        sample = rng.sample(ids,p+m)
        pos = sum(flags[i] for i in sample[:p])
        neg = sum(flags[i] for i in sample[p:])
        result[refit(masks,pos,neg)] += 1
    return result

def marginal(joint, col):
    out = Counter()
    for pair, c in joint.items():
        out[pair[col]] += c
    return out

def summarize(joint, obs, mc=False):
    return dict(tails(marginal(joint,0),obs,mc), mean_S_count=rnd(avg(marginal(joint,1))))

def replay(b, s, rows):
    x = [r['features'] for r in rows]
    y = [r['observed_delta'] for r in rows]
    check(Counter(y) == {1:7,-1:4,0:29}, 'Gain counts')
    check(s['episode_delta_S_minus_D'] == {str(k):v for k,v in Counter(y).items()}, 'Histogram')
    masks = graph(b,x)
    pos, neg = split(y)
    observed, chosen = refit(masks,pos,neg)
    matrix = {c:dict(helpful=0, harmful=0, tied=0) for c in ('S','D')}
    for i, (r,mask) in enumerate(zip(rows,masks)):
        score = pop(mask & pos)-pop(mask & neg)
        expect = (int(r['choice']=='S'),r['neighbors'],r['neighbor_net_gain'])
        train = [(f,y[j]) for j,f in enumerate(x) if i!=j]
        check(b.route(x[i],train) == expect == (int(score>0),pop(mask),score), 'Fold replay failed')
        matrix[r['choice']][{1:'helpful',-1:'harmful',0:'tied'}[y[i]]] += 1
    d, a, r = (s[k] for k in ('always_D','always_S','leave_one_component_out'))
    check(sum(f[1] for f in x) == d['total_bytes'] and sum(f[0] for f in x) == a['S_images'], 'Feature totals')
    check(sum(t['features'][0] for t in rows if t['choice']=='S') == r['S_images'], 'Image count')
    check(d['correct']+observed == r['correct'] and a['correct']-d['correct'] == sum(y)
          and chosen == r['S_dialogues'] and matrix['S']['helpful'] == r['vs_D']['fixed_questions']
          and matrix['S']['harmful'] == r['vs_D']['lost_questions'], 'Observed score mismatch')
    return masks, y, observed, chosen, matrix

def analyze(b, s, rows, draws):
    masks, y, obs, k, matrix = replay(b,s,rows)
    n, p, m = len(y), y.count(1), y.count(-1)
    d, a = s['always_D'], s['always_S']
    h = distribution(p,m,n-p-m,k)
    fixed = dict(tails(h,obs), S_count=k, expected_correct=rnd(d['correct']+avg(h)),
                 expected_total_bytes=rnd(d['total_bytes']+Fraction(k,n)*(a['total_bytes']-d['total_bytes'])))
    eg, ec, details = analytic(masks,p,m)
    signs = sign_null(masks,[i for i,v in enumerate(y) if v],p)
    full = permute(masks,p,m,draws)
    report = dict(status='step38c_exploratory_routing_null_complete', source_manifest_sha256=PARENT,
                  script_sha256=sha(Path(__file__).read_bytes()), folds_replayed=n,
                  observed_gain_vs_D=obs, S_effect_by_choice=matrix,
                  fixed_count_descriptive=fixed,
                  full_refit_permutation=dict(summarize(full,obs,True),seed=SEED,
                      exact_mean_gain=rnd(eg),exact_mean_S_count=rnd(ec)),
                  discordant_sign_refit_exact=summarize(signs,obs),
                  scope='Exploratory. No byte matching in refits. Tail fractions depend on exchangeability.',
                  model_calls=0,raw_qa_values_read=0,test_qa_values_read=0,network_downloads=0,
                  original_results_changed=False,calibration_authorized=False,inference_authorized=False)
    encode_joint = lambda j: [[g,c,v] for (g,c),v in sorted(j.items())]
    extra = dict(rates_by_neighborhood_size=details, fixed_count_gain_histogram=sorted(h.items()),
                 columns=['gain','S_count','frequency'], full_refit=encode_joint(full),
                 conditional_refit=encode_joint(signs))
    return report,extra

def seal(root, docs):
    out = root/DEST
    data = {k:encode(v) for k,v in docs.items()}
    data['manifest.json'] = encode({k:sha(v) for k,v in data.items()})
    check(not out.is_symlink(), 'Unsafe destination')
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)/'new'
            stage.mkdir()
            for k,v in data.items():
                (stage/k).write_bytes(v)
            stage.rename(out)
    check(out.is_dir() and {p.name for p in out.iterdir()} == set(data) and
          all((out/k).is_file() and not (out/k).is_symlink() and (out/k).read_bytes() == v
              for k,v in data.items()), 'Different existing result preserved')
    return sha(data['manifest.json'])

def audit(root,b):
    s,rows = inputs(root,b)
    report,extra = analyze(b,s,rows,DRAWS)
    pin = seal(root,{'protocol.json':PLAN,'summary.json':report,'distributions.json':extra})
    return dict(report,audit_manifest_sha256=pin)

def selftest(b):
    h = distribution(7,4,29,16)
    check(avg(h)==Fraction(6,5) and tails(h,-2)['lower_tail']==0.046213277, 'Fixed-count check')
    x = [(2,1200)]*8
    check(all(pop(mask)==7 for mask in graph(b,x)), 'Boundary ties')
    x = [(i%3,1000+i*17) for i in range(9)]
    masks = graph(b,x)
    exhaustive = Counter()
    for active in combinations(range(len(x)),3):
        exhaustive.update(sign_null(masks,active,2))
    eg,ec,_ = analytic(masks,2,1)
    check(eg==avg(marginal(exhaustive,0)) and ec==avg(marginal(exhaustive,1)), 'Null mean check')
    check(permute(masks,2,1,128)==permute(masks,2,1,128),'Seed check')
    x = [(i%5+1, 1500+37*(i%9)) for i in range(40)]
    y = [1]*7+[-1]*4+[0]*29
    rows = []
    for i,f in enumerate(x):
        c,k,v = b.route(f,[(g,y[j]) for j,g in enumerate(x) if i!=j])
        rows.append(dict(episode=str(i),features=f,choice='S' if c else 'D',
                         neighbors=k,neighbor_net_gain=v,observed_delta=y[i]))
    sel = [t for t in rows if t['choice']=='S']
    s = dict(episode_delta_S_minus_D={'1':7,'-1':4,'0':29},
             always_D=dict(correct=151,total_bytes=sum(t[1] for t in x)),
             always_S=dict(correct=154,total_bytes=120000,S_images=sum(t[0] for t in x)),
             leave_one_component_out=dict(S_dialogues=len(sel),S_images=sum(t['features'][0] for t in sel),
                 correct=151+sum(t['observed_delta'] for t in sel),
                 vs_D=dict(fixed_questions=sum(t['observed_delta']==1 for t in sel),
                           lost_questions=sum(t['observed_delta']==-1 for t in sel))))
    report,extra = analyze(b,s,rows,1000)
    check(report['discordant_sign_refit_exact']['assignments']==330,'Sign check')
    check(refit(graph(b,x),0,0)==(0,0),'Zero tie')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/BASE).mkdir(parents=True)
        docs={'a.json':report,'b.json':extra}
        check(seal(root,docs)==seal(root,docs),'Idempotence')
        try:
            seal(root,{'a.json':{}})
        except ValueError:
            pass
        else:
            raise ValueError('Overwrite guard failed')
    return dict(status='step38c_self_test_passed',synthetic_folds=40,
                exhaustive_null_assignments=sum(exhaustive.values()),sign_assignments=330,
                fixed_count_lower_tail=tails(h,-2)['lower_tail'],model_calls=0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['self-test','audit'])
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args = parser.parse_args()
    b = routing()
    result = selftest(b) if args.action=='self-test' else audit(args.root.resolve(),b)
    print(json.dumps(result,indent=2))
