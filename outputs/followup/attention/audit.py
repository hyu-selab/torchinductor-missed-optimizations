"""Cross-check raw sample completeness, capture identity, graph counts and shared inputs."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

root=Path(os.environ.get('ATTENTION_RESULT_DIR',Path(__file__).resolve().parent)).resolve()
raw=root/'raw'
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def check(cohort,file_prefix,repetitions):
    arms={'A','AA','P','mul-1','mul-all','A-off','mul-all-off'}
    details=[]
    for rep in repetitions:
        folder=raw/(file_prefix+str(rep))
        assert (folder/'done').is_file(),folder
        records=read(folder/'times.jsonl')
        source_arms=arms-{'AA'}
        assert len(records)==392
        for method in ['ordinary','replay']:
            group=[r for r in records if r['method']==method]
            assert len(group)==196
            assert set(Counter(r['arm'] for r in group).values())=={28}
            assert {r['arm'] for r in group}==arms
            assert set(Counter((r['arm'],r['pos']) for r in group).values())=={4}
            assert all(r['rep']==rep and r['event_us']>0 and r['host_us']>0 for r in group)
            for block in range(28):
                members=[r for r in group if r['block']==block]
                assert {r['arm'] for r in members}==arms and {r['pos'] for r in members}==set(range(7))
        env=json.loads((folder/'environment.json').read_text())
        st=json.loads((folder/'storage.json').read_text())
        assert st['named_parameter_buffer_objects']==285 and st['shared_identical_objects'] is True
        capture=read(folder/'replay-check.jsonl')
        assert {r['arm'] for r in capture}==source_arms
        for r in capture:
            assert r['outside']==r['bits_different']==r['nonfinite_class_mismatch']==0
        compiled={a:json.loads((folder/a/'compile.json').read_text()) for a in source_arms}
        assert all(c['graphs']==1 and c['generated']>0 for c in compiled.values())
        input_digest=hashlib.sha256(json.dumps([env['token_ids'],env['mask']],sort_keys=True).encode()).hexdigest()
        details.append(dict(rep=rep,records=len(records),warm_captures=len(capture),
             compiled_graphs={k:v['graphs'] for k,v in compiled.items()},input_digest=input_digest,
             source_digest=st['upstream_file_sha256'],device=env['device']))
    for key in ('input_digest','source_digest','device'):
        assert len({d[key] for d in details})==1
    return dict(cohort=cohort,processes=len(details),physical_forwards_per_record=6,
                measured_records=sum(d['records'] for d in details),details=details)
if __name__=='__main__':
    data=[check('production-point','final-',range(1,8)),check('consumption-point','consumer-final-',range(8,13))]
    assert data[0]['details'][0]['input_digest']==data[1]['details'][0]['input_digest']
    (root/'audit.json').write_text(json.dumps(data,indent=2))
