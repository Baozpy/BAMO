import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import evaluate_memgallery_semantic_utility as sem


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected validation failure')


def main():
    d=sem.load_design(Path(__file__).with_name('history_only_design.json'))
    name='Architecture_Art_Culture_Exhibition_Technology::D8'
    ep=d['episodes'][name]
    raw=sem.mock_response(ep)
    obj=json.loads(raw['message']['content'])
    obj['units'][0]['evidence']=[{'round':'D8:12','role':'user','quote':"It's about how the heritage lives on"}]
    parsed=sem.parse_units(obj,ep)
    assert parsed[0]['evidence'][0]['quote']=='It\u2019s about how the heritage lives on'
    assert parsed[0]['required_blocks']==[2]
    bad=copy.deepcopy(obj); bad['units'][0]['evidence'][0]['role']='assistant'
    rejected(lambda:sem.parse_units(bad,ep))
    bad=copy.deepcopy(obj); bad['units'][0]['evidence'][0]['round']='D8:11'
    rejected(lambda:sem.parse_units(bad,ep))
    bad=copy.deepcopy(obj); bad['units'][0]['evidence'][0]['quote']="It's about how the heritage disappears"
    rejected(lambda:sem.parse_units(bad,ep))
    rejected(lambda:sem.resolve_quote('It\u2019s a long phrase. It\u2019s a long phrase.',"It's a long phrase."))
    print('Reported D8:12 regression passed; exact source quote restored; wrong role, round, invented and ambiguous quotes rejected.')
    original=sem.mock_response
    seen=set()
    def fail_once(ep):
        r=original(ep)
        e=ep['obs']['episode_id']
        if e not in seen:
            seen.add(e)
            b=json.loads(r['message']['content']);b['units'][0]['evidence'][0]['quote']='unverifiable injected quote';r['message']['content']=json.dumps(b)
        return r
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)
        with patch.object(sem,'mock_response',side_effect=fail_once):
            assert sem.extract(d,out,'http://mock',True)==(10,0)
        assert len(list((out/'failed').rglob('*.json')))==10
        for f in (out/'evidence_cache').glob('*.json'):
            c=sem.read_json(f);assert len(c['attempts'])==2 and c['attempts'][0]['error'] and c['attempts'][1]['error'] is None
        assert sem.extract(d,out,'http://mock',True)==(0,10)
        assert len(sem.load_units(d,out,True))==10
        f=next((out/'evidence_cache').glob('*.json')); c=sem.read_json(f);c['attempts'][1]['payload_sha256']='bad';f.write_text(json.dumps(c));rejected(lambda:sem.load_units(d,out,True))
    def always_fail(ep):
        r=original(ep);r['message']['content']='{}';return r
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)
        with patch.object(sem,'mock_response',side_effect=always_fail):
            rejected(lambda:sem.extract(d,out,'http://mock',True))
        assert len(list((out/'failed').rglob('*.json')))==3
        assert not list((out/'evidence_cache').glob('*.json'))
    print('Retry regression passed: 10 failed first attempts, 10 successes, complete reuse, tampered attempt rejected, three-failure stop.')

if __name__=='__main__':
    main()
