#!/usr/bin/env python3
"""Fail-stop continuation of the original H7 collection; never retry attempted cells."""
import argparse
import tempfile
import time
import urllib.error
from pathlib import Path
import acquire_h7_rewards as base

ORIGINAL_SHA = 'ec442da0ada9fb294ca1c11781626502a18b94327006d3210baf2c92d6cba373'


def verify_runner():
    base.check(base.sha(Path(base.__file__).read_bytes()) == ORIGINAL_SHA,
               'Original acquire_h7_rewards.py differs; do not modify it.')


def health(requester=base.request):
    models = requester('/api/tags', timeout=30)['models']
    matches = [m for m in models if base.MODEL in (m.get('name'), m.get('model'))]
    base.check(len(matches) == 1 and matches[0].get('digest') == base.DIGEST,
               'Installed model digest mismatch')


def run(pool, s, out, cap, batch, timeout, requester=base.request):
    b = base.pending(s)
    if b and b['status'] == 'awaiting_scores':
        print('Score pending batch first.'); base.publish(pool, s, b, out); return
    base.check(18 <= cap <= 760 and 1 <= batch <= 100, 'Invalid cap or batch size')
    base.check(len(s['cells']) <= cap, 'Cap below existing reservations')
    base.check(all(s['cells'].get(k, {}).get('status') == 'scored' for k in pool.pilot),
               'This continuation requires the original completed pilot.')
    if not b and len(s['cells']) == cap:
        print('Cap reached.'); return
    if b:
        base.check(b['status'] == 'running', 'Unexpected batch status')
    # No new reservations or attempted cells when preflight fails.
    if not b or any(s['cells'][k]['status'] == 'queued' for k in b['selected']):
        health(requester)
    if b:
        for k in b['selected']:
            r = s['cells'][k]
            if r['status'] == 'started':
                r.update(status='failed', error='Interrupted request: charged, no retry; actual cost unknown')
    else:
        n = len(s['cells'])
        sel = pool.order[n:min(cap, n + batch)]
        b = dict(number=len(s['batches'])+1, status='running', selected=sel)
        s['batches'].append(b)
        for k in sel:
            s['cells'][k] = dict(status='queued', batch=b['number'])
    base.save(out/'state.json', s)
    bd = out/f"batch_{b['number']:03d}"
    for k in b['selected']:
        r = s['cells'][k]
        if r['status'] != 'queued':
            continue
        body = pool.body(k)
        r.update(status='started', request_sha256=base.sha(base.canon(body)))
        base.save(out/'state.json', s)
        t = time.monotonic()
        try:
            z = requester('/api/chat', body, timeout=timeout)
            path = bd/'raw'/(k.replace('/', '__')+'.json')
            base.save(path, z)
            r.update(raw_sha256=base.sha(path.read_bytes()), prompt_tokens=z.get('prompt_eval_count'),
                     generated_tokens=z.get('eval_count'), done_reason=z.get('done_reason'))
            base.check(z.get('done') is True and z.get('done_reason') == 'stop', 'Incomplete generation')
            ans = z['message']['content']
            base.check(isinstance(ans, str) and ans.strip(), 'Empty answer')
            base.check(all(type(r[f]) is int and r[f] >= 0 for f in ('prompt_tokens','generated_tokens')),
                       'Missing token counts')
            r.update(status='answered', answer=ans)
        except Exception as e:
            r.update(status='failed', error=str(e))
        r['seconds'] = round(time.monotonic()-t, 3)
        base.save(out/'state.json', s)
        print(k, r['status'], r['seconds'], r.get('error',''), flush=True)
        if r['status'] == 'failed':
            left = sum(s['cells'][j]['status'] == 'queued' for j in b['selected'])
            if left:
                print(f'PAUSED: {left} queued cells untouched. Diagnose service, then resume with same command. No automatic retry.', flush=True)
                return
            print('Last cell failed; publishing successful answers only.', flush=True)
            break
    base.publish(pool, s, b, out)
    base.save(out/'state.json', s)


def selftest(pool):
    calls=[]
    def mock(endpoint, body=None, timeout=600):
        if endpoint == '/api/tags':
            return {'models':[dict(name=base.MODEL, digest=base.DIGEST)]}
        calls.append(body)
        if len(calls) == 20:
            raise urllib.error.URLError(ConnectionRefusedError(61, 'Connection refused'))
        return dict(done=True,done_reason='stop',message={'content':'Mock response only.'},prompt_eval_count=123,eval_count=4)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        s = base.state(pool,out)
        base.infer(pool,s,out,18,18,1,requester=mock)
        p,mp = base.packet(pool,s,base.pending(s))
        d = dict(protocol=base.PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp])
        base.save(out/'mock.json',d); base.ingest(pool,s,out,out/'mock.json')
        s=base.state(pool,out)
        before=base.canon(s['cells'])
        run(pool,s,out,23,5,1,requester=mock)
        s=base.state(pool,out); b=base.pending(s)
        assert len(calls)==20 and b['status']=='running'
        assert [s['cells'][k]['status'] for k in b['selected']]==['answered','failed','queued','queued','queued']
        failed=base.canon(s['cells'][b['selected'][1]])
        assert base.canon({k:s['cells'][k] for k in pool.pilot})==before
        def offline(*args,**kwargs): raise urllib.error.URLError(ConnectionRefusedError(61,'Connection refused'))
        state_before=(out/'state.json').read_bytes()
        try: run(pool,s,out,23,5,1,requester=offline)
        except urllib.error.URLError: pass
        else: raise AssertionError('Offline preflight not rejected')
        assert (out/'state.json').read_bytes()==state_before
        run(pool,base.state(pool,out),out,23,5,1,requester=mock)
        s=base.state(pool,out); b=base.pending(s)
        assert len(calls)==23 and b['status']=='awaiting_scores'
        assert base.canon(s['cells'][b['selected'][1]])==failed
        p,mp=base.packet(pool,s,b); assert len(mp)==4
        d=dict(protocol=base.PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp])
        base.save(out/'mock.json',d); base.ingest(pool,s,out,out/'mock.json')
        s=base.state(pool,out); assert not base.pending(s) and len(calls)==23
        assert sum(r['status']=='scored' for r in s['cells'].values())==22
        assert sum(r['status']=='failed' for r in s['cells'].values())==1
    print('Guard self-test passed: original lock, offline preflight, pause after one failure, untouched queue, resume, no retry, original scoring import. No real inference.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','infer','self-test'])
    p.add_argument('--pool',type=Path,default=base.ROOT)
    p.add_argument('--output',type=Path,default=base.OUT)
    p.add_argument('--max-calls',type=int,default=760)
    p.add_argument('--batch-size',type=int,default=100)
    p.add_argument('--timeout',type=int,default=600)
    a=p.parse_args(); verify_runner(); pool=base.Pool(a.pool)
    if a.action=='self-test': selftest(pool); return
    if a.action=='check':
        health(); print('Ollama reachable; locked model digest verified; no inference.'); return
    with base.locked(a.output):
        s=base.state(pool,a.output)
        base.check((a.output/'state.json').exists(),'Existing H7 run required')
        run(pool,s,a.output,a.max_calls,a.batch_size,a.timeout)
        base.report(pool,s,a.output)

if __name__=='__main__': main()
